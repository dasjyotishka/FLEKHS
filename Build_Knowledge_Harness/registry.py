"""
Storage of the Relationship Pseudo-Graph of an analysed database.

Each analysed database <name> gets a companion database "KB_<name>" (its knowledge base; the app hides
every database starting with "KB_", and with the former prefix "KH_") with two collections:

Inference_State   ONE document: the working state behind the review UI.
    step1   {entities: [{name, count}], source}             base entities
    step2   {entities: [entity, ...], source}               sub-entities and properties
            entity = {name, base, parent, path, kind ("base" | "object" | "array" | "map"),
                      depth, count, active, properties: [{name, types, examples, active, ...}]}
    step3   {edges: [...], rules, source}                   associative, base <-> base
    step4   {edges: [...], rules, source}                   associative, involving sub-entities
            rules = the association criteria the draft was inferred with (set by the user in the UI),
                    plus their defaults (relations.rules)
    matrix  {entities: [...], values: [[...]]}              adjacency matrix of the validated graph
    source is "agent" (a draft to review) or "human" (validated by the user).

Adjacency_List    THE PSEUDO-GRAPH, rebuilt from the validated steps after every save.
    One document per entity; it grows step by step:
      step 1  {_id/entity: "MIMICPATIENT", entity_type: "base", collection: "MimicPatient", path: null}
      step 2  + sub-entity documents {_id/entity: "MIMICPATIENT.IDENTIFIER", entity_type: "sub_entity",
                parent, collection, path: "identifier", sub_entity_kind}
              + "properties" of every entity
              + containment relationships (parent -> sub-entity, strong, weight 1)
      step 3  + associative relationships between base entities
      step 4  + associative relationships involving sub-entities
    Each relationship sits on its source entity:
        {entity (target), relationship_type: "containment" | "associative", step, weight (1 | 0.5),
         strength, type: "structural" | "heuristic" | "user_defined", direction: "outgoing",
         source_field, target_field, target_key_ratio, name_similarity, overlap}
    (associative relationships store only these three check scores: uniqueness, similarity, inclusion)
    Entity names are in CAPITALS; "path" keeps the field names as stored in MongoDB.
"""
import re
from datetime import datetime, timezone

from .mongo import client
from .pipeline import active_entities
from .relations import STRENGTH_WEIGHT, verify_edge

KB_DB_PREFIX = "KB_"
HIDDEN_PREFIXES = (KB_DB_PREFIX, "KH_")      # KH_: knowledge bases written by earlier versions
GRAPH_COLLECTION = "Adjacency_List"
STATE_COLLECTION = "Inference_State"
SUB_ENTITY_KIND = {"object": "nested key-value pairs", "array": "a list of key-value objects",
                   "map": "a map whose keys are data"}
DROPPED_FIELDS = ("reason", "rule")   # no longer stored: a relationship keeps only its three check scores
VERSION = 2               # states written by the earlier 4-step design keep only step 1


def kb_db_name(db_name):
    """CMIPD -> KB_CMIPD, Ct-DNA-Database -> KB_Ct_DNA_Database."""
    return f"{KB_DB_PREFIX}{re.sub(r'[^A-Za-z0-9_]', '_', db_name)}"


def _state(db_name):
    return client[kb_db_name(db_name)][STATE_COLLECTION]


def _graph(db_name):
    return client[kb_db_name(db_name)][GRAPH_COLLECTION]


def _now():
    return datetime.now(timezone.utc).isoformat()


def entity_name(name):
    return name.upper()


def latest(db_name):
    """The working state of this database, or None."""
    doc = _state(db_name).find_one({"db_name": db_name}, {"_id": 0})
    if doc and doc.get("version") != VERSION:
        doc = {"db_name": db_name, "version": VERSION, "step1": doc["step1"]} if doc.get("step1") else None
        _state(db_name).delete_many({"db_name": db_name})
        if doc:
            _state(db_name).insert_one(dict(doc))
    if doc and _strip_dropped(doc):        # states saved before reasons were dropped
        _state(db_name).update_one({"db_name": db_name},
                                   {"$set": {k: doc[k] for k in ("step3", "step4") if doc.get(k)}})
        sync_adjacency_list(db_name)
    return doc


def _strip_dropped(doc):
    """Remove DROPPED_FIELDS from the step 3 / 4 edges of a state; True when something was removed."""
    changed = False
    for k in ("step3", "step4"):
        for e in (doc.get(k) or {}).get("edges", []):
            for f in DROPPED_FIELDS:
                if f in e:
                    del e[f]
                    changed = True
    return changed


def adjacency_list(db_name):
    """The pseudo-graph: one document per entity, in tree order."""
    return list(_graph(db_name).find({}, sort=[("order", 1)]))


def validated(state, step):
    """Steps 1..step are all validated by the user."""
    return all(((state or {}).get(f"step{k}") or {}).get("source") == "human" for k in range(1, step + 1))


# ---- saving a step ---------------------------------------------------------

def _write(db_name, set_fields, drop_steps=()):
    update = {"$set": {"db_name": db_name, "version": VERSION, **set_fields}}
    if drop_steps:
        update["$unset"] = {f"step{n}": "" for n in drop_steps}
    _state(db_name).update_one({"db_name": db_name}, update, upsert=True)
    sync_adjacency_list(db_name)
    return latest(db_name)


def save_entities(db_name, entities):
    """Step 1. A different entity list drops every later step (they no longer fit)."""
    previous = latest(db_name) or {}
    old = sorted(e["name"] for e in (previous.get("step1") or {}).get("entities", []))
    step1 = {"entities": [{"name": e["name"], "count": e.get("count")} for e in entities],
             "source": "human", "saved_at": _now()}
    changed = old != sorted(e["name"] for e in entities)
    return _write(db_name, {"step1": step1}, drop_steps=(2, 3, 4) if changed else ())


def _structure_signature(structure):
    return sorted((name, sorted(p["name"] for p in e["properties"]))
                  for name, e in active_entities(structure).items())


def save_structure(db_name, structure, source):
    """Step 2. If the kept entities / properties changed, steps 3 and 4 are dropped."""
    previous = (latest(db_name) or {}).get("step2")
    changed = previous is not None and _structure_signature(previous) != _structure_signature(structure)
    step2 = {**structure, "source": source, "saved_at": _now()}
    return _write(db_name, {"step2": step2}, drop_steps=(3, 4) if changed else ())


def _finalize_edges(db_name, edges, source, entities):
    """Weights from strengths, evidence for relationships a user added, override flags."""
    for e in edges:
        for k in DROPPED_FIELDS:
            e.pop(k, None)
        e["strength"] = e.get("strength") or "strong"
        e["weight"] = STRENGTH_WEIGHT[e["strength"]]
        e["kind"] = "associative"
        if e.get("origin") == "human" and e.get("overlap") is None:
            src, tgt = entities.get(e["source"]), entities.get(e["target"])
            if src and tgt:
                e["overlap"], e["target_key_ratio"] = verify_edge(
                    db_name, src, e["source_field"], tgt, e["target_field"])
        agent = e.get("agent_strength")
        e["human_override"] = source == "human" and (
            e.get("origin") == "human" or bool(e["active"]) != (agent is not None)
            or (e["active"] and e["strength"] != agent))
    return edges


def save_relationships(db_name, step, result, source):
    """Step 3 or 4: the associative relationships (agent draft or validated by the user)."""
    state = latest(db_name) or {}
    entities = active_entities(state.get("step2"))
    edges = _finalize_edges(db_name, result["edges"], source, entities)
    active = [e for e in edges if e["active"]]
    doc = {**result, "edges": edges, "source": source, "saved_at": _now(),
           "strong_count": sum(e["strength"] == "strong" for e in active),
           "weak_count": sum(e["strength"] == "weak" for e in active)}
    return _write(db_name, {f"step{step}": doc})


# ---- Adjacency_List (the pseudo-graph) ----------------------------------------

def _relationship(e, step):
    user = e.get("origin") == "human" or bool(e.get("human_override"))
    return {
        "entity": entity_name(e["target"]), "relationship_type": "associative", "step": step,
        "weight": STRENGTH_WEIGHT[e["strength"]], "strength": e["strength"],
        "type": "user_defined" if user else "heuristic", "direction": "outgoing",
        "source_field": e.get("source_field"), "target_field": e.get("target_field"),
        "target_key_ratio": e.get("target_key_ratio"), "name_similarity": e.get("name_similarity"),
        "overlap": e.get("overlap"),
    }


def build_adjacency_list(state):
    """Entity documents from the validated steps of `state` (each step needs the ones before)."""
    if not validated(state, 1):
        return []
    nodes = {}
    for e in state["step1"]["entities"]:
        nodes[entity_name(e["name"])] = {
            "_id": entity_name(e["name"]), "entity": entity_name(e["name"]), "entity_type": "base",
            "collection": e["name"], "parent": None, "path": None, "depth": 0,
            "document_count": e.get("count"), "added_in_step": 1, "properties": [], "relationships": [],
        }

    if validated(state, 2):
        for e in active_entities(state["step2"]).values():
            name = entity_name(e["name"])
            if e["kind"] == "base":
                if name not in nodes:
                    continue
            else:
                if entity_name(e["parent"]) not in nodes:
                    continue
                nodes[name] = {
                    "_id": name, "entity": name, "entity_type": "sub_entity",
                    "collection": e["base"], "parent": entity_name(e["parent"]), "path": e["path"],
                    "sub_entity_kind": SUB_ENTITY_KIND[e["kind"]],
                    "depth": e["depth"], "document_count": e.get("count"), "added_in_step": 2,
                    "relationships": [],
                }
                nodes[entity_name(e["parent"])]["relationships"].append({
                    "entity": name, "relationship_type": "containment", "step": 2,
                    "weight": 1.0, "strength": "strong", "type": "structural", "direction": "outgoing",
                    "source_field": e["path"].split(".")[-1], "target_field": None,
                })
            nodes[name]["properties"] = [p["name"] for p in e["properties"]]

    for step in (3, 4):
        if validated(state, step):
            for e in state[f"step{step}"]["edges"]:
                src = nodes.get(entity_name(e["source"]))
                if e.get("active") and src and entity_name(e["target"]) in nodes:
                    src["relationships"].append(_relationship(e, step))

    # tree order: each base entity followed by its sub-entities
    bases = [entity_name(e["name"]) for e in state["step1"]["entities"]]
    docs = sorted(nodes.values(), key=lambda d: (bases.index(d["entity"].split(".")[0])
                                                 if d["entity"].split(".")[0] in bases else len(bases),
                                                 d["entity"]))
    for i, d in enumerate(docs):
        d["order"] = i
        d["updated_at"] = _now()
    return docs


def adjacency_matrix(docs):
    """Weighted matrix of the pseudo-graph: [A][B] = strongest relationship A -> B (1, 0.5 or 0)."""
    names = [d["entity"] for d in docs]
    pos = {n: i for i, n in enumerate(names)}
    values = [[0.0] * len(names) for _ in names]
    for d in docs:
        for r in d.get("relationships", []):
            if r["entity"] in pos:
                i, j = pos[d["entity"]], pos[r["entity"]]
                values[i][j] = max(values[i][j], r["weight"])
    return {"entities": names, "values": values}


def sync_adjacency_list(db_name):
    """Rewrite Adjacency_List (and the stored matrix) from the validated steps."""
    docs = build_adjacency_list(latest(db_name))
    coll = _graph(db_name)
    coll.delete_many({})
    if docs:
        coll.insert_many(docs)
    _state(db_name).update_one({"db_name": db_name}, {"$set": {"matrix": adjacency_matrix(docs)}})
    return docs
