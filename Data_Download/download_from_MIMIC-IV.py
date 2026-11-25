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

# File name on PhysioNet are imported as collections in MongoDB
FILES = {
    "MimicEncounter.ndjson.gz": "MimicEncounter",
    "MimicPatient.ndjson.gz": "MimicPatient",
    "MimicOrganization.ndjson.gz": "MimicOrganization",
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
    raw = download(file_name)
    print(f"{file_name}: {len(raw):,} bytes downloaded")

    with MongoClient(connection_string) as client:
        coll = client[DB_NAME][collection]
        if FRESH_START:
            coll.drop()

        batch = []
        for doc in read_ndjson(raw):
            batch.append(doc)
            if len(batch) == BATCH:
                coll.insert_many(batch)
                batch = []
        if batch:
            coll.insert_many(batch)

        print(f"{collection}: {coll.count_documents({}):,} documents in collection")


def main():
    for file_name, collection in FILES.items():
        load_file(file_name, collection)


if __name__ == "__main__":
    main()
