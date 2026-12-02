"""
FLEKHS (Flexible Knowledge Harvesting for Security-Critical Clinical Applications), from darkness to
knowledge. FastAPI backend: it harvests the knowledge base (Relationship Pseudo-Graph) of a MongoDB
database in four reviewed steps, and explores the data through it in a fifth.

Run from the project root:   python app.py      ->  http://127.0.0.1:8000
(or: uvicorn app:app --port 8000)
"""
import tempfile
import threading
import uuid
from pathlib import Path
from typing import List, Literal, Optional

ROOT = Path(__file__).resolve().parent

from fastapi import FastAPI, HTTPException
import json

from bson import json_util
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from Build_Knowledge_Harness import export, registry
from Build_Knowledge_Harness.explore import explore
from Build_Knowledge_Harness.mongo import client
from Build_Knowledge_Harness.pipeline import infer_associations, infer_structure
from Build_Knowledge_Harness.relations import rules

HIDDEN_DBS = {"admin", "config", "local"}   # MongoDB's own databases
# databases not to show
HIDDEN_DBS |= {"REMISSION"}
STATIC = ROOT / "Frontend"       # index.html + app.js, served under /static
IMAGES = ROOT / "Images"

app = FastAPI(title="FLEKHS")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/images", StaticFiles(directory=IMAGES), name="images")

jobs = {}   # job_id -> {"status", "step", "log", "error"}


@app.middleware("http")
async def always_fresh_frontend(request, call_next):
    """Make browsers re-check index.html / app.js / images on every load, so an update is never hidden by
    the cache (an unchanged file is still answered with 304 Not Modified)."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith(("/static/", "/images/")):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/databases")
def databases():
    # KB_* databases hold the knowledge bases this app writes, never data to analyse
    return sorted(d for d in client.list_database_names()
                  if d not in HIDDEN_DBS and not d.startswith(registry.HIDDEN_PREFIXES))


@app.get("/api/databases/{db_name}/entities")
def entities(db_name: str):
    db = client[db_name]
    return [{"name": n, "count": db[n].estimated_document_count()}
            for n in sorted(db.list_collection_names()) if not n.startswith("system.")]


# ---- inference jobs (run in a thread, the UI polls them) --------------------

class InferRequest(BaseModel):
    db_name: str
    step: Literal[2, 3, 4]
    # steps 3 and 4: the association criteria chosen by the user (defaults where missing):
    # min_key_ratio (uniqueness), name_sim (similarity), min_overlap (inclusion), min_distinct
    criteria: Optional[dict] = None


@app.get("/api/rules")
def default_rules():
    """The default association criteria and fixed settings, before any run."""
    return rules()


def _run_step(db_name, step, log, criteria=None):
    """Run the agent for one step on what the user validated before it, and store the draft."""
    state = registry.latest(db_name)
    if not registry.validated(state, step - 1):
        raise ValueError(f"Validate step {step - 1} first")
    if step == 2:
        bases = [e["name"] for e in state["step1"]["entities"]]
        return registry.save_structure(db_name, infer_structure(db_name, bases, log=log), "agent")
    result = infer_associations(db_name, state["step2"], step, log=log, criteria=criteria)
    return registry.save_relationships(db_name, step, result, "agent")


@app.post("/api/infer")
def start_inference(req: InferRequest):
    job_id = uuid.uuid4().hex[:8]
    job = jobs[job_id] = {"status": "running", "step": req.step, "log": [], "error": None}

    def work():
        try:
            _run_step(req.db_name, req.step, job["log"].append, criteria=req.criteria)
            job["log"].append(f"Draft saved to {registry.kb_db_name(req.db_name)}.{registry.STATE_COLLECTION}. "
                              f"Validate it to add it to the pseudo-graph ({registry.GRAPH_COLLECTION}).")
            job["status"] = "done"
        except Exception as exc:
            job["error"], job["status"] = str(exc), "failed"

    threading.Thread(target=work, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "unknown job")
    return jobs[job_id]


# ---- working state and the validated pseudo-graph -----------------------------

@app.get("/api/state/{db_name}")
def get_state(db_name: str):
    """Drafts, validated steps and the stored matrix for this database (or null)."""
    return registry.latest(db_name)


@app.get("/api/adjacency/{db_name}")
def get_adjacency_list(db_name: str):
    """The Relationship Pseudo-Graph as stored: one document per entity."""
    return registry.adjacency_list(db_name)


class EntitiesRequest(BaseModel):
    db_name: str
    entities: List[dict]     # [{name, count}]


@app.post("/api/step1")
def save_step1(req: EntitiesRequest):
    """Validate step 1: the base entities."""
    if not req.entities:
        raise HTTPException(400, "Select at least one entity")
    return registry.save_entities(req.db_name, req.entities)


class StructureRequest(BaseModel):
    db_name: str
    entities: List[dict]     # step 2 entities, with the user's "active" flags


@app.post("/api/step2")
def save_step2(req: StructureRequest):
    """Validate step 2: the sub-entities and properties the user kept."""
    if not registry.validated(registry.latest(req.db_name), 1):
        raise HTTPException(400, "Validate step 1 first")
    return registry.save_structure(req.db_name, {"entities": req.entities}, source="human")


class Edge(BaseModel):
    # evidence fields this model does not list (examples, rule, ...) are kept
    model_config = ConfigDict(extra="allow")

    id: str
    source: str
    source_field: str
    target: str
    target_field: str
    active: bool
    strength: Literal["strong", "weak"] = "strong"
    origin: str = "human"
    agent_strength: Optional[str] = None
    overlap: Optional[float] = None
    target_key_ratio: Optional[float] = None


class RelationshipsRequest(BaseModel):
    db_name: str
    edges: List[Edge]


@app.post("/api/relationships/{step}")
def save_relationships(step: int, req: RelationshipsRequest):
    """Validate step 3 or 4: the user's associative relationships replace the draft."""
    if step not in (3, 4):
        raise HTTPException(404, "Relationships are validated in step 3 or 4")
    state = registry.latest(req.db_name)
    if not (state or {}).get(f"step{step}"):
        raise HTTPException(400, f"Run step {step} first")
    result = {k: v for k, v in state[f"step{step}"].items() if k not in ("edges", "source", "saved_at")}
    result["edges"] = [{**e.model_dump(), "step": step} for e in req.edges]
    return registry.save_relationships(req.db_name, step, result, source="human")


# ---- step 5: using the validated knowledge base --------------------------------

class ExploreRequest(BaseModel):
    db_name: str
    # one field, as in the UI: "cell type, cell type = Monocytes, percent live cell > 10"
    query: Optional[str] = None
    # or, for programs, separately:
    terms: List[str] = []                  # attributes named in plain words
    filters: List[str] = []                # conditions: "C3D1 > C2D1", "sex_female = 0"
    limit: Optional[int] = None            # documents of the root collection to read
    all_rows: bool = False                 # every row (for a download), not only a preview


@app.post("/api/explore")
def explore_route(req: ExploreRequest):
    """Match the terms to the pseudo-graph, connect them, compile and run a read-only pipeline."""
    if not registry.validated(registry.latest(req.db_name), 2):
        raise HTTPException(400, "Validate at least step 2 first")
    try:
        result = explore(req.db_name, req.terms, req.filters, req.limit, req.all_rows, query=req.query)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return json.loads(json_util.dumps(result))        # ObjectId, dates, ... as plain JSON


# A download reads every document of the root collection without a time limit, so it runs as a
# background job (like inference): POST starts it, /api/jobs/{id} reports it, GET fetches the file.
EXPLORE_DIR = Path(tempfile.gettempdir()) / "flekh_explore"


@app.post("/api/explore/download")
def explore_download_start(req: ExploreRequest):
    if not registry.validated(registry.latest(req.db_name), 2):
        raise HTTPException(400, "Validate at least step 2 first")
    job_id = uuid.uuid4().hex[:8]
    job = jobs[job_id] = {"status": "running", "step": 5, "log": [], "error": None}

    def work():
        try:
            r = explore(req.db_name, req.terms, req.filters, query=req.query, full=True)
            out = {"database": req.db_name, "attributes": req.terms, "conditions": req.filters,
                   "matches": r["matches"], "join_tree": r["tree"], "resolved_conditions": r["filters"],
                   "collection": r.get("collection"), "pipeline": r.get("pipeline"),
                   "documents_read": r.get("scanned"), "n_rows": r.get("n_rows", 0),
                   "n_complete": r.get("n_complete", 0), "columns": r["columns"], "rows": r["rows"]}
            EXPLORE_DIR.mkdir(exist_ok=True)
            (EXPLORE_DIR / f"{job_id}.json").write_text(
                json_util.dumps(out, json_options=json_util.RELAXED_JSON_OPTIONS, indent=1), encoding="utf-8")
            job["log"].append(f"{out['n_rows']:,} rows from {out['documents_read'] or 0:,} documents")
            job["status"] = "done"
        except Exception as exc:
            job["error"], job["status"] = str(exc), "failed"

    threading.Thread(target=work, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/explore/download/{job_id}")
def explore_download_file(job_id: str, name: str = "explore"):
    path = EXPLORE_DIR / f"{job_id}.json"
    if not (job_id.isalnum() and path.exists()):
        raise HTTPException(404, "unknown or unfinished download")
    safe = "".join(ch for ch in name if ch.isalnum() or ch in "-_") or "explore"
    return FileResponse(path, media_type="application/json", filename=f"{safe}_explore.json")


@app.get("/api/export/{db_name}")
def export_route(db_name: str, format: Literal["json", "md", "csv"] = "json"):
    """The validated knowledge base: JSON adjacency list (with evidence), CSV adjacency matrix, or a
    Markdown data dictionary."""
    if format == "csv":
        return PlainTextResponse(export.as_matrix_csv(db_name), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="{db_name}_adjacency_matrix.csv"'})
    if format == "md":
        return PlainTextResponse(export.as_markdown(db_name), media_type="text/markdown",
                                 headers={"Content-Disposition": f'attachment; filename="{db_name}_dictionary.md"'})
    return JSONResponse(json.loads(json_util.dumps(export.as_json(db_name))),
                        headers={"Content-Disposition": f'attachment; filename="{db_name}_knowledge_base.json"'})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
