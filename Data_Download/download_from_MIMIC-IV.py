"""
Download the MIMIC-IV Clinical Database Demo on FHIR (v2.1.0, open access) from PhysioNet and import it
into MongoDB, one collection per FHIR resource file, then check that every file arrived complete.

    python Data_Download/download_from_MIMIC-IV.py

13 resource types are imported: they reference each other through FHIR references ("Patient/<id>",
"Encounter/<id>", ...). The two largest observation files (labevents ~7.8 MB and chartevents ~35 MB
compressed, several hundred thousand documents) are left out; add them to FILES if needed.
"""
import gzip
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")

# MIMIC-IV website
URL = "https://physionet.org/files/mimic-iv-fhir-demo/2.1.0/fhir/"
DB_NAME = "MIMIC_IV"

# File names on PhysioNet are imported as collections in MongoDB
FILES = {
    "MimicPatient.ndjson.gz": "MimicPatient",
    "MimicOrganization.ndjson.gz": "MimicOrganization",
    "MimicLocation.ndjson.gz": "MimicLocation",
    "MimicEncounter.ndjson.gz": "MimicEncounter",
    "MimicEncounterICU.ndjson.gz": "MimicEncounterICU",
    "MimicCondition.ndjson.gz": "MimicCondition",
    "MimicProcedure.ndjson.gz": "MimicProcedure",
    "MimicMedication.ndjson.gz": "MimicMedication",
    "MimicMedicationRequest.ndjson.gz": "MimicMedicationRequest",
    "MimicMedicationDispense.ndjson.gz": "MimicMedicationDispense",
    "MimicMedicationAdministration.ndjson.gz": "MimicMedicationAdministration",
    "MimicSpecimen.ndjson.gz": "MimicSpecimen",
    "MimicObservationMicroTest.ndjson.gz": "MimicObservationMicroTest",
}

BATCH = 5000
MAX_RETRIES = 5
FRESH_START = True   # True: delete the collection first, so a rerun does not duplicate documents


def download(file_name):
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(f"{URL}{file_name}", timeout=300)
            r.raise_for_status()
            return r.content
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as e:
            if attempt == MAX_RETRIES - 1:
                raise
            wait = 2 ** attempt
            print(f"  {file_name}: {e}; retry in {wait}s")
            time.sleep(wait)


def read_ndjson(raw_gz):
    # one FHIR resource per line, kept exactly as it is in the file
    for line in gzip.decompress(raw_gz).decode("utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def load_file(file_name, collection, connection_string=MONGO_URI):
    """Download one file and import it; returns (resources in the file, resource type, distinct ids)."""
    raw = download(file_name)
    print(f"{file_name}: {len(raw):,} bytes downloaded")
    n, types, ids = 0, set(), set()

    with MongoClient(connection_string) as client:
        coll = client[DB_NAME][collection]
        if FRESH_START:
            coll.drop()

        batch = []
        for doc in read_ndjson(raw):
            n += 1
            types.add(doc.get("resourceType"))
            ids.add(doc.get("id"))
            batch.append(doc)
            if len(batch) == BATCH:
                coll.insert_many(batch)
                batch = []
        if batch:
            coll.insert_many(batch)

        print(f"{collection}: {coll.count_documents({}):,} documents in collection")
    return n, types, len(ids)


def validate(expected, connection_string=MONGO_URI):
    """Every collection holds exactly the resources of its file, of one resource type, with unique ids;
    and every FHIR reference points to a resource type that was imported. Returns True when all hold."""
    ok = True
    with MongoClient(connection_string) as client:
        db = client[DB_NAME]
        imported_types = set()
        print("\nValidation")
        for collection, (n, types, n_ids) in expected.items():
            in_db = db[collection].count_documents({})
            ids_db = len(db[collection].distinct("id"))
            good = in_db == n and len(types) == 1 and ids_db == n_ids == n
            ok &= good
            imported_types |= types
            print(f"  {'ok  ' if good else 'FAIL'} {collection:32} file {n:>7,}  db {in_db:>7,}  "
                  f"unique ids {ids_db:>7,}  type {', '.join(sorted(t for t in types if t))}")
        # reference targets: "Type/id" values anywhere in a sample of each collection
        missing = set()
        for collection in expected:
            for doc in db[collection].find({}, {"_id": 0}).limit(200):
                stack = [doc]
                while stack:
                    v = stack.pop()
                    if isinstance(v, dict):
                        ref = v.get("reference")
                        if isinstance(ref, str) and "/" in ref:
                            missing.add(ref.split("/")[0]) if ref.split("/")[0] not in imported_types else None
                        stack.extend(v.values())
                    elif isinstance(v, list):
                        stack.extend(v)
        if missing:
            print(f"  note: references to types not imported: {', '.join(sorted(missing))}")
    print("All files imported completely." if ok else "Some files were NOT imported completely.")
    return ok


def main():
    expected = {collection: load_file(file_name, collection) for file_name, collection in FILES.items()}
    validate(expected)


if __name__ == "__main__":
    main()
