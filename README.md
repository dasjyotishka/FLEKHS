<p align="center">
  <img src="Images/flekh_logo.png" alt="FLEKH logo" width="260" />
</p>

<h3 align="center"><i>From darkness to knowledge</i></h3>

<p align="center">
  <b>Flexible Knowledge Harness through Pseudo-Graphs with Human-in-the-Loop for Clinical Trial Applications</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" />
  <img alt="MongoDB" src="https://img.shields.io/badge/MongoDB-any%20server-47A248?logo=mongodb&logoColor=white" />
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white" />
  <img alt="React" src="https://img.shields.io/badge/React-no%20build%20step-61DAFB?logo=react&logoColor=black" />
  <img alt="No LLM" src="https://img.shields.io/badge/LLM-not%20needed-8e44ad" />
</p>

---

## What is FLEKH?

AI agents are only as reliable as the **harness** around them. An agent that works on a database
needs to know *which entities exist and how they connect* before it can query them correctly.

Clinical studies make that hard. While a study runs, new assays, panels and timepoints keep being
added, so the data usually lives in a flexible document database where **no relationship is
declared anywhere**.

**FLEKH builds the knowledge side of an agent harness directly inside your MongoDB database.**

- 🧩 **Entities only.** Import each entity as a collection: flat tables, FHIR resources or fully nested patient records.
- 🔗 **Relationships are inferred, not imported.**
  - *Containment* comes from nesting (an entity holds its sub-entity).
  - *Associations* are like foreign keys, inferred from three criteria: **Uniqueness**, **Similarity** and **Inclusion**.
- 🔒 **No data leaves the database.** No large language model is used. A small local embedding model (`all-MiniLM-L6-v2`, ~90 MB, CPU) compares *names*, never record values.
- 🧑‍⚕️ **Human-in-the-loop.** Every step is a draft that you review, edit and validate. Every decision is recorded with its evidence.
- 🕸️ **Pseudo-graph output.** The validated result is a weighted graph of entities and relationships, stored next to your data, ready for agents, analyses or visualisation.

---

## How it works

FLEKH recovers the conceptual model of a database in **four reviewed steps**. A step unlocks only
when the previous one is validated.

| Step | What FLEKH proposes | What you can do |
|:---:|---|---|
| **1** | **Base entities**: one per collection | Select, add or remove entities |
| **2** | **Sub-entities, properties and containment** found by walking the nested documents | Drop or restore sub-entities and properties |
| **3** | **Associations between base entities** | Set each to strong / weak / off, or add your own |
| **4** | **Associations involving sub-entities** | Same as step 3 |

### The three criteria for an association `A.f → B.g`

| Criterion | Question it answers |
|---|---|
| **Uniqueness** | Does `g` identify the records of `B`, like a key? |
| **Similarity** | Do the names say that `f` points to `B`? (embedding similarity of names) |
| **Inclusion** | Do the values of `f` exist in `g`? (also `Patient/123`-style compound references) |

- An association is **strong** (weight 1) when names and values agree.
- It is **weak** (weight 0.5) when only one of the two holds.
- Uniqueness is always required.
- Everything is estimated from **bounded samples**, so a collection with 40 million documents costs about as much as a small one.

### What FLEKH writes

For a database `<db>`, FLEKH creates a companion database **`Agent_<db>`** with two collections:

| Collection | Content |
|---|---|
| `Adjacency_List` | **The pseudo-graph.** One document per entity, with its properties and outgoing relationships (kind, weight, scores, provenance `structural` / `heuristic` / `user_defined`). |
| `Inference_State` | **The audit trail.** What the system proposed at each step, what you validated, and every relationship you added, changed or rejected. |

---

## Repository layout

```
FLEKH/
├── app.py                  # FastAPI server (API + serves the web app)
├── requirements.txt
├── .env                    # MONGO_URI (you create it, not committed)
├── Infer_Schema/           # the inference engine
│   ├── profiler.py         #   step 2: sub-entities, properties, containment
│   ├── relations.py        #   steps 3-4: uniqueness, similarity, inclusion
│   ├── semantic.py         #   name embeddings (all-MiniLM-L6-v2)
│   ├── pipeline.py         #   the four steps
│   ├── registry.py         #   Agent_<db>: Inference_State + Adjacency_List
│   └── mongo.py            #   MongoDB client
├── Frontend/               # React single-page app (no build step) + vis-network graph
├── Data_Download/          # scripts that load the public demo datasets into MongoDB
└── Images/                 # logo and favicon
```

---

## Getting started

### Prerequisites

- **Python 3.10+**
- A **MongoDB** server FLEKH can reach. This can be local ([Community Server](https://www.mongodb.com/try/download/community)), in Docker, or MongoDB Atlas.
- **Internet access on first run.** The embedding model is downloaded from Hugging Face once, and the web page loads React and vis-network from a CDN.

> 💡 Quick local MongoDB with Docker: `docker run -d -p 27017:27017 --name mongo mongo:7`

### Install

```bash
git clone <your-repo-url> FLEKH
cd FLEKH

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

FLEKH works on **any** MongoDB database with one collection per entity. To reproduce the demo,
load the two public datasets below. Both scripts read `MONGO_URI` from `.env`.

### CMI-PB (purely relational)

[CMI-PB](https://www.cmi-pb.org/data) is a multi-omics resource from a pertussis booster vaccination
cohort. It is relational at its source, but its public API serves **each table as separate JSON
entities, without declared keys**. That makes it a good test for relationship discovery.

```bash
python Data_Download/download_from_CMI-PB.py
```

- Creates the database **`CMI-PB`** with one flat collection per table: `subject`, `specimen`, `plasma_ab_titer`, `plasma_cytokine_concentration_by_olink`, `plasma_cytokine_concentration_by_legendplex`, `pbmc_cell_frequency`, `t_cell_polarization`, `t_cell_activation`, `cell_type`, `gene` and `pbmc_gene_expression`.
- `pbmc_gene_expression` has about **41.6 million rows**. It is downloaded page by page and can be **resumed** if interrupted.
- Options at the top of the script:
  - `FRESH_START = True` drops the collections and starts over.
  - Otherwise the gene expression download continues from where it stopped.

> ⚠️ In the current script, `main()` only runs the gene expression download, because
> `load_normal_tables()` is commented out. Uncomment it to load the ten other tables as well.

### MIMIC-IV Clinical Database Demo on FHIR (relational + nested)

The [PhysioNet demo release](https://physionet.org/content/mimic-iv-fhir-demo/2.1.0/) is openly
accessible. FHIR resources nest objects and lists, and refer to each other through compound values
such as `"Patient/123"`.

```bash
python Data_Download/download_from_MIMIC-IV.py
```

- Creates the database **`MIMIC_IV`** with the collections `MimicPatient` (100), `MimicEncounter` (275) and `MimicOrganization` (1), each FHIR resource stored exactly as in the NDJSON files.
- `FRESH_START = True` (the default) drops each collection first, so reruns do not duplicate documents.

### IMpower150 (purely nested)

The IMpower150 trial data used in the paper (one nested document per patient, with clinical,
aggregated and gene-mutation time series) is **not publicly distributed**, so no download script
is provided.

### Your own data

Import each entity as its own collection, and do not worry about keys. For example:

```bash
# a CSV table -> one flat document per row
mongoimport --uri "$MONGO_URI" --db MyStudy --collection patients --type csv --headerline --file patients.csv

# a JSON array of (possibly nested) records
mongoimport --uri "$MONGO_URI" --db MyStudy --collection visits --jsonArray --file visits.json
```

---

## 2. Run the app and build the knowledge harness

```bash
python app.py
```

Then open **http://127.0.0.1:8000**. (Alternatively, run `uvicorn app:app --port 8000`.)

1. **Choose a database** on the landing page. Every database on the server is listed, except MongoDB's own and the `Agent_*` databases FLEKH writes.
2. **Step 1 · Base entities.** Keep the collections you want to analyse, then **Validate**.
3. **Step 2 · Sub-entities & containment.** Click **Infer**.
   - FLEKH samples each collection and shows a searchable tree of sub-entities and properties.
   - Untick what you do not need, then **Validate**.
4. **Step 3 · Base associations.** Click **Infer**.
   - The adjacency matrix shows strong (filled) and weak (dotted) relationships.
   - Click a cell to see the three scores, change a relationship to strong / weak / off, or **add your own**. Then **Validate**.
5. **Step 4 · Sub-entity associations.** Same as step 3, for relationships that involve nested sub-entities.
6. **Show final Pseudo-Graph** to explore the result full screen.
   - Containment edges are **orange**, associations between base entities **blue**, and associations involving sub-entities **violet**.
   - **Bold** edges are strong, thin edges weak, and **dotted** edges were edited by you.

The **Relationship Pseudo-Graph** stays pinned beside the steps and grows with every validation.
Open *How relationships are found* in steps 3 and 4 to see the rules with the exact thresholds the
server uses.

### Read the harness

The harness is plain MongoDB, so an agent, a notebook or `mongosh` can read it directly. Non-alphanumeric
characters in the database name become `_`, so `CMI-PB` becomes `Agent_CMI_PB`:

```javascript
use Agent_CMI_PB
// every entity with its outgoing relationships
db.Adjacency_List.find({}, { entity: 1, relationships: 1 })
// only the strong associations
db.Adjacency_List.aggregate([
  { $unwind: "$relationships" },
  { $match: { "relationships.relationship_type": "associative", "relationships.strength": "strong" } },
  { $project: { _id: 0, from: "$entity", to: "$relationships.entity",
                via: { $concat: ["$relationships.source_field", " -> ", "$relationships.target_field"] } } }
])
```

---

## Tuning

The thresholds live in [`Infer_Schema/relations.py`](Infer_Schema/relations.py), and the sample sizes in [`Infer_Schema/profiler.py`](Infer_Schema/profiler.py).

| Parameter | Default | Meaning |
|---|---:|---|
| `MIN_KEY_RATIO` | 0.3 | minimum **Uniqueness** of the target property |
| `NAME_SIM` | 0.75 | minimum **Similarity** of names |
| `MIN_OVERLAP` | 0.8 | minimum **Inclusion** of values |
| `MIN_DISTINCT` | 5 | distinct text values needed to trust inclusion alone |
| `SAMPLE_SIZE` | 2,000 | documents sampled per collection (profiling) |
| `TARGET_SAMPLE` | 50,000 | documents sampled to check a target property |
| `MAX_KEYS` | 50 | above this many keys, an object is a *map* (keys are data) |

If the embedding model cannot be loaded, FLEKH falls back to plain string similarity and says so in the interface.

---

<p align="center"><sub>FLEKH · From darkness to knowledge</sub></p>
