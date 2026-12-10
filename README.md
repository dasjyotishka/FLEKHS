<p align="center">
  <img src="Images/flekh_logo.png" alt="FLEKHS logo" width="290" />
</p>

<h3 align="center"><i>From darkness to knowledge</i></h3>

<p align="center">
  <b>Flexible Knowledge Harvesting with Human-in-the-Loop for Clinical Applications</b>
</p>

<p align="center">
  <picture><img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" /></picture>
  <picture><img alt="MongoDB" src="https://img.shields.io/badge/MongoDB-any%20server-47A248?logo=mongodb&logoColor=white" /></picture>
  <picture><img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white" /></picture>
  <picture><img alt="React" src="https://img.shields.io/badge/React-no%20build%20step-61DAFB?logo=react&logoColor=black" /></picture>
  <picture><img alt="No LLM" src="https://img.shields.io/badge/LLM-not%20needed-8e44ad" /></picture>
</p>

---

## What is FLEKHS?

Modern clinical trials produce biological data (biopsies, gene profiling, flow cytometry) alongside
clinical data (case report forms, treatments, progression, survival), and both must be monitored
*while* the trial runs. New instruments, panels and timepoints keep arriving, so a relational schema
fixed in advance is hard to maintain. A flexible document schema handles these changes, but leaves the
relationships between entities partly declared or implicit, and data exploration, survival analyses,
machine learning and AI agents all depend on them. Clinical data also must not leave the
organisation's servers, so an external LLM or agent that reads the records is a regulatory risk.

**FLEKHS harvests a knowledge base (KB) from the data itself, inside your MongoDB database**: which
entities exist, what they contain and how they connect. The KB describes the database, not a copy of
it. A human validates it, and any consumer can use it, from a clinician exploring the trial to an
agent that reasons over a conceptual model instead of patient records.

- 🧩 **Entities only.** Import each entity as a collection: flat tables, FHIR resources or fully nested patient records.
- 🔗 **Relationships are inferred, not imported.**
  - *Containment* comes from nesting (an entity holds its sub-entity).
  - *Associations* are like foreign keys, inferred from three explainable criteria: **Uniqueness**, **Similarity** and **Inclusion**.
- 🔒 **No data leaves the database.** No large language model is used. A small local language model (`all-MiniLM-L6-v2`, ~90 MB, CPU) compares *names*, never record values.
- 🧑‍⚕️ **Human-in-the-loop.** Every step is a draft that you review, edit and validate; the most doubtful proposals come first. Every decision is recorded with its evidence.
- 🕸️ **Pseudo-graph output.** The validated KB is a weighted graph of entities and relationships, stored next to your data as an adjacency list.
- 🔎 **Explore without seeing the data.** Name attributes and conditions in plain words; FLEKHS finds them in the pseudo-graph, joins them through the validated relationships and runs one read-only MongoDB query.

---

## How it works

<p align="center">
  <img src="Images/architecture_vertical.png" alt="Architecture of FLEKHS: the knowledge base and the source database in MongoDB; the Python inference engine with entities, relationships, heuristics, the SLM and Explore; FastAPI, React and the human" width="520" />
</p>
<p align="center"><sub><b>Architecture.</b> The inference engine reads samples of the source database and stores the
validated knowledge base beside it; agents, ML experiments and data analysis query the knowledge base, not the records.</sub></p>

FLEKHS harvests the KB in **four reviewed steps** and then lets you **use** it in a fifth. A step
unlocks only when the previous one is validated, and changing a step resets the later ones.

| Step (as in the app) | What FLEKHS proposes | What you can do |
|:---|---|---|
| **1 · Base Entities** | One base entity per collection | Remove collections, or add one by name |
| **2 · Sub-entities & Containment** | Sub-entities, properties and containment, found by walking the nested documents | Drop or restore sub-entities and properties |
| **3 · Base Associations** | Associations between base entities | Tune the criteria and re-infer; set each to strong / weak / off, or add your own |
| **4 · Sub-entity Associations** | Associations involving sub-entities | Same as step 3; then view and download the final pseudo-graph |
| **5 · Explore** | The entities and properties named in plain words, connected through the validated relationships | Add conditions, preview the rows, download them as JSON |


### What FLEKHS builds

For a database `<db>`, FLEKHS creates a companion database **`KB_<db>`** with two collections:

| Collection | Content |
|---|---|
| `Adjacency_List` | **The pseudo-graph.** One document per entity, with its properties and outgoing relationships (kind, weight, scores, provenance `structural` / `heuristic` / `user_defined`). |
| `Inference_State` | **The audit trail.** What the system proposed at each step, what you validated, and every relationship you added, changed or rejected. |

---

## Repository layout

```
FLEKHS/
├── app.py                    # FastAPI server (API + serves the web app)
├── requirements.txt
├── .env                      # MONGO_URI (you create it, not committed)
├── Build_Knowledge_Harness/  # the inference engine
│   ├── profiler.py           #   sampling; step 2: sub-entities, properties, containment
│   ├── relations.py          #   steps 3-4: uniqueness, similarity, inclusion; review order
│   ├── semantic.py           #   name embeddings (all-MiniLM-L6-v2)
│   ├── pipeline.py           #   the four steps
│   ├── explore.py            #   step 5: term matching, join tree, read-only pipeline
│   ├── export.py             #   adjacency matrix (CSV), adjacency list (JSON), data dictionary (MD)
│   ├── registry.py           #   KB_<db>: Inference_State + Adjacency_List
│   └── mongo.py              #   MongoDB client
├── Frontend/                 # React single-page app (no build step) + vis-network graph
├── Data_Download/            # scripts that load the public demo datasets into MongoDB
├── ICDE_2027/                # the demo paper (main.tex) and its figures
└── Images/                   # logo and favicon
```

---

## Getting started

### Prerequisites

- **Python 3.10+**
- A **MongoDB** server FLEKHS can reach: local ([Community Server](https://www.mongodb.com/try/download/community)), in Docker, or MongoDB Atlas. MongoDB 6.0 or later runs Explore's joins fastest.
- **Internet access on first run.** The embedding model is downloaded from Hugging Face once, and the web page loads React and vis-network from a CDN.

### Install

```bash
git clone https://github.com/dasjyotishka/FLEKHS.git
cd FLEKHS

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Configure

Create a file named **`.env`** at the project root:

```ini
MONGO_URI=mongodb://localhost:27017
```

---

## 1. Download the data

FLEKHS works on **any** database whose entities are stored one per MongoDB collection. To reproduce
the demo, load the two public datasets below. Both scripts read `MONGO_URI` from `.env`.

### CMI-PB (relational)

[CMI-PB](https://www.cmi-pb.org/data) is a multi-omics resource from a pertussis booster vaccination
cohort. It is relational at its source, but its public API serves **each table as separate JSON
entities, without declared keys**, which makes it a good test for relationship discovery.

```bash
python Data_Download/download_from_CMI-PB.py
```

- Creates the database **`CMI_PB`** with one flat collection per table: `subject`, `specimen`, `plasma_ab_titer`, `plasma_cytokine_concentration_by_olink`, `plasma_cytokine_concentration_by_legendplex`, `pbmc_cell_frequency`, `t_cell_polarization`, `t_cell_activation`, `cell_type`, `gene` and `pbmc_gene_expression`.
- `pbmc_gene_expression` has about **41.6 million rows**. It is downloaded page by page and can be **resumed** if interrupted.
- `FRESH_START = True` at the top of the script drops the collections and starts over; otherwise the gene expression download continues from where it stopped.

### MIMIC-IV Clinical Database Demo on FHIR (relational and nested)

The [PhysioNet demo release](https://physionet.org/content/mimic-iv-fhir-demo/2.1.0/) is openly
accessible. FHIR resources nest objects and lists, and refer to each other through compound values
such as `"Patient/123"`.

```bash
python Data_Download/download_from_MIMIC-IV.py
```

- Creates the database **`MIMIC_IV`** with **13 collections** (78,460 documents), one per FHIR resource type, each stored exactly as in the NDJSON files: `MimicPatient` (100), `MimicOrganization` (1), `MimicLocation`, `MimicEncounter` (275), `MimicEncounterICU`, `MimicCondition`, `MimicProcedure`, `MimicMedication`, `MimicMedicationRequest`, `MimicMedicationDispense`, `MimicMedicationAdministration` (36,131), `MimicSpecimen` and `MimicObservationMicroTest`.
- After the import, the script **validates** every collection: document count, a single resource type, unique ids, and any referenced types that were not imported.
- The two largest observation files (lab and chart events) are left out; add them to `FILES` if needed.
- `FRESH_START = True` (the default) drops each collection first, so reruns do not duplicate documents.

### IMpower150 (nested)

The IMpower150 phase III trial data used in the paper (one nested document per patient, with
clinical, aggregated and gene-mutation time series) is **not publicly distributed**, so no download
script is provided.

### Use your own data

Import each entity as its own collection, and do not worry about keys. For example:

```bash
# a CSV table -> one flat document per row
mongoimport --uri "$MONGO_URI" --db MyStudy --collection patients --type csv --headerline --file patients.csv

# a JSON array of (possibly nested) records
mongoimport --uri "$MONGO_URI" --db MyStudy --collection visits --jsonArray --file visits.json
```

---

## 2. Run the app and harvest the knowledge base

```bash
python app.py
```

Then open **http://127.0.0.1:8000**. (Alternatively, run `uvicorn app:app --port 8000`.)


### Read the knowledge base

The pseudo-graph and the inference state are stored in MongoDB in the database `KB_<original database>`,
so an agent, a notebook or `mongosh` can read them directly. Programs can also use the API:

| Endpoint | Use |
|---|---|
| `GET /api/export/<db>?format=csv` (or `json`, `md`) | adjacency matrix, adjacency list, data dictionary |
| `POST /api/explore` with `{"db_name": ..., "terms": [...], "filters": [...]}` | matches, join tree and preview rows |
| `POST /api/explore/download` (same body), then `GET /api/jobs/<id>` and `GET /api/explore/download/<id>` | every row as JSON |




## Tuning

| Parameter | Default | Meaning |
|---|---:|---|
| `MIN_KEY_RATIO` | 0.3 | minimum **Uniqueness** of the referenced property *g* (τ<sub>U</sub>) |
| `NAME_SIM` | 0.75 | minimum **Similarity** of names (τ<sub>S</sub>) |
| `MIN_OVERLAP` | 0.8 | minimum **Inclusion** of values (τ<sub>I</sub>) |
| `MIN_DISTINCT` | 5 | different text values the referencing property needs in its sample for inclusion alone to count (δ) |
| `SAMPLE_SHARE` | 10% | share of every collection that is sampled (*p*) for determining uniqueness and inclusion |
| `SAMPLE_MAX` | 5,000 | limit on the maximum documents that can be sampled (*m*) |
| `MAX_KEYS` | 50 | limit on the number of keys above which an object is considered as a *map* (its keys are data) |

If the embedding model cannot be loaded, FLEKHS falls back to plain string similarity and says so in the interface.

---

## Citation

If you use FLEKHS, or any part of this repository, in your work, please cite the following article:

> Jyotishka Das, Francesca Bugiotti, Paul-Henry Cournède. *FLEKHS: Flexible Knowledge Harvesting with
> Human-in-the-Loop for Clinical Applications*. 2026. [⟨hal-05895166⟩](https://hal.science/hal-05895166)

```bibtex
@misc{das2026flekhs,
  author        = {Das, Jyotishka and Bugiotti, Francesca and Courn{\`e}de, Paul-Henry},
  title         = {{FLEKHS}: Flexible Knowledge Harvesting with Human-in-the-Loop for Clinical Applications},
  year          = {2026},
  eprint        = {hal-05895166},
  archivePrefix = {HAL},
  howpublished  = {HAL preprint},
  url           = {https://hal.science/hal-05895166}
}
```

GitHub's **Cite this repository** button (from [CITATION.cff](CITATION.cff)) gives the same reference.

---

## License

FLEKHS is released under the [Apache License 2.0](LICENSE). Copyright © 2026 Jyotishka Das,
Francesca Bugiotti and Paul-Henry Cournède. Any redistribution of FLEKHS or of work derived from it
must include the [NOTICE](NOTICE) file, which carries the attribution and the citation above.


<p align="center"><sub>FLEKHS · From darkness to knowledge</sub></p>
