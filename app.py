"""
FLEKH (Flexible Knowledge Harness through Pseudo-Graphs with Human-in-the-Loop for
Clinical Trial Applications), from darkness to knowledge. FastAPI backend: it infers the conceptual model
(Relationship Pseudo-Graph) of a MongoDB database in four reviewed steps.

Run from the project root:   python app.py      ->  http://127.0.0.1:8000
(or: uvicorn app:app --port 8000)
"""
import threading
import uuid
from pathlib import Path
from typing import List, Literal, Optional

ROOT = Path(__file__).resolve().parent

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from Build_Knowledge_Harness import registry
from Build_Knowledge_Harness.mongo import client
from Build_Knowledge_Harness.pipeline import infer_associations, infer_structure
from Build_Knowledge_Harness.relations import rules

HIDDEN_DBS = {"admin", "config", "local"}   # MongoDB's own databases
# databases not to show
HIDDEN_DBS |= {"REMISSION"}
STATIC = ROOT / "Frontend"       # index.html + app.js, served under /static
IMAGES = ROOT / "Images"

app = FastAPI(title="FLEKH")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/images", StaticFiles(directory=IMAGES), name="images")

jobs = {}   # job_id -> {"status", "step", "log", "error"}


@app.middleware("http")
async def always_fresh_frontend(request, call_next):
    """Make browsers re-check index.html / app.js on every load, so an update is never hidden by the cache."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/databases")
def databases():
    # KH_* databases hold the knowledge harnesses this app writes, never data to analyse
    return sorted(d for d in client.list_database_names()
                  if d not in HIDDEN_DBS and not d.startswith(registry.KH_DB_PREFIX))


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
            job["log"].append(f"Draft saved to {registry.agent_db_name(req.db_name)}.{registry.STATE_COLLECTION}. "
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
