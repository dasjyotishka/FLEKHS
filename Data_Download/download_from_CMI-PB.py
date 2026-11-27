import os
import time
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")

URL = "https://www.cmi-pb.org/api/v5_1/"

TABLES = ["subject", "specimen", "plasma_ab_titer",
          "plasma_cytokine_concentration_by_olink",
          "plasma_cytokine_concentration_by_legendplex", "pbmc_cell_frequency",
          "t_cell_polarization", "t_cell_activation"]

SUPPLEMENTARY_TABLES = ["cell_type", "gene"]


# Tables downloaded with limit and offset, all others are fetched in one request
PAGED_TABLES = {
    "pbmc_gene_expression": "specimen_id,versioned_ensembl_gene_id",   #sort order
}

LIMIT = 10000
RESUME = False                   # True: keep existing documents and continue from where it stopped
MAX_RETRIES = 5
DATE_FIELDS = ("year_of_birth", "date_of_boost")




def fetch(table, params):
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(f"{URL}{table}", params=params, timeout=300)
            r.raise_for_status()
            break
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as e:
            if attempt == MAX_RETRIES - 1:
                raise
            wait = 2 ** attempt
            print(f"  {table} {params}: {e}; retry in {wait}s")
            time.sleep(wait)
    docs = r.json()
    if not isinstance(docs, list):
        raise ValueError(f"{table} {params}: {docs}")
    for d in docs:
        for f in DATE_FIELDS:
            if d.get(f):
                d[f] = datetime.strptime(d[f], "%Y-%m-%d")
    return docs


def row_count(table):
    # PostgREST returns 'Content-Range: 0-0/N'; 'estimated' is fast on huge tables
    r = requests.get(f"{URL}{table}", params={"limit": 1},
                     headers={"Prefer": "count=estimated"}, timeout=300)
    r.raise_for_status()
    total = r.headers.get("Content-Range", "*/0").split("/")[-1]
    return int(total) if total.isdigit() else None


def by_page(table, order, start=0, limit=LIMIT):
    offset = start
    while True:
        docs = fetch(table, {"limit": limit, "offset": offset, "order": order})
        if docs:
            yield docs
        if len(docs) < limit:
            return
        offset += limit


def all_at_once(table):
    docs = fetch(table, {})
    if docs:
        yield docs


FRESH_START = False   # True: delete the collection and download everything again


def load_normal_tables(tables=TABLES + SUPPLEMENTARY_TABLES, connection_string=MONGO_URI):
    for table in tables:
        with MongoClient(connection_string) as client:
            coll = client["CMI_PB"][table]
            if FRESH_START:
                coll.drop()
            n = row_count(table)
            print(f"{table}: ~{n} rows, single request")
            for docs in all_at_once(table):
                coll.insert_many(docs)
            print(f"{table}: {coll.count_documents({})} documents in collection")

def load_gene_expression(table, order, connection_string=MONGO_URI):
    keys = order.split(",")

    with MongoClient(connection_string) as client:
        coll = client["CMI_PB"][table]
        if FRESH_START:
            coll.drop()
            offset = 0
        else:
            offset = coll.count_documents({})

        # check that the last saved row matches the API row at the same position
        if offset > 0:
            last_saved = coll.find_one(sort=[("_id", -1)], projection={k: 1 for k in keys})
            api_row = fetch(table, {"limit": 1, "offset": offset - 1, "order": order})
            if not api_row or any(api_row[0][k] != last_saved[k] for k in keys):
                raise RuntimeError(
                    f"Saved data does not line up with API at offset {offset - 1}: "
                    f"saved {[last_saved[k] for k in keys]}, "
                    f"API {[api_row[0][k] for k in keys] if api_row else None}. "
                    f"Set FRESH_START = True to restart."
                )

    n = row_count(table)
    mode = "fresh start" if offset == 0 else "resuming"
    print(f"{table}: ~{n} rows, {mode} at offset {offset:,}, limit {LIMIT}")

    while True:
        docs = fetch(table, {"limit": LIMIT, "offset": offset, "order": order})

        if docs:
            with MongoClient(connection_string) as client:   # open
                result = client["CMI_PB"][table].insert_many(docs)      # save
            # connection closed here
            print(f"  offset {offset:,}: {len(result.inserted_ids)} rows inserted")
        else:
            print(f"  offset {offset:,}: API returned no rows")

        if len(docs) < LIMIT:                                          # last section
            break
        offset += LIMIT                                                # next section

    with MongoClient(connection_string) as client:
        print(f"{table}: {client['CMI_PB'][table].count_documents({}):,} documents in collection")


def main():

    #load_normal_tables()

    for table in PAGED_TABLES:
        order = PAGED_TABLES[table]
        load_gene_expression(table, order)



if __name__ == "__main__":
    main()