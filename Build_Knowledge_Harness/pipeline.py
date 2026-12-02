"""
The four inference steps. Each step adds to the Relationship Pseudo-Graph:

    step 1  base entities           one per collection, chosen by the user (no inference)
    step 2  sub-entities, properties and containment relationships
            found recursively inside every base entity (profiler.profile_tree);
            containment = an entity physically holds its sub-entity: always strong (1)
    step 3  associative relationships between two base entities
    step 4  associative relationships involving sub-entities:
              sub-entity <-> another sub-entity of the same base entity
              sub-entity <-> another base entity
              sub-entity <-> a sub-entity of another base entity
            (an entity and its own ancestors / descendants are already joined by containment)

Steps 3 and 4 use the same rules (relations.py) on what the user validated in step 2.
"""
from datetime import datetime, timezone

from .profiler import profile_tree, public
from .relations import criteria as criteria_of, find_relationships, rules


def _now():
    return datetime.now(timezone.utc).isoformat()


def is_within(a, b):
    """True when entity a is b or lies inside b (MimicPatient.identifier is within MimicPatient)."""
    return a == b or a.startswith(b + ".")


def base_pair(a, b):
    """Step 3: both are base entities."""
    return "." not in a and "." not in b


def sub_entity_pair(a, b):
    """Step 4: at least one sub-entity, and neither contains the other."""
    return ("." in a or "." in b) and not is_within(a, b) and not is_within(b, a)


PAIR_RULE = {3: base_pair, 4: sub_entity_pair}


def infer_structure(db_name, base_entities, log=print):
    """Step 2: every base entity's sub-entities and properties, all active."""
    entities = []
    for name in base_entities:
        tree = profile_tree(db_name, name)
        log(f"{name}: {len(tree) - 1} sub-entities, "
            f"{sum(len(n['properties']) for n in tree)} properties, deepest level {max(n['depth'] for n in tree)}")
        for node in tree:
            p = public(node)
            p["active"] = True
            p["properties"] = [{"name": f, **info, "active": True} for f, info in p["properties"].items()]
            entities.append(p)
    n_sub = sum(e["kind"] != "base" for e in entities)
    log(f"Containment relationships: {n_sub} (one per sub-entity, all strong)")
    return {"entities": entities, "created_at": _now()}


def active_entities(structure):
    """The entities kept in step 2 (an entity is dropped with any dropped ancestor),
    each with only the properties kept: {name: entity}."""
    kept = {}
    for e in (structure or {}).get("entities", []):       # parents come before children
        if e.get("active", True) and (e["parent"] is None or e["parent"] in kept):
            kept[e["name"]] = {**e, "properties": [p for p in e["properties"] if p.get("active", True)]}
    return kept


def _profiles(db_name, structure, share, maximum):
    """Fresh samples (min(share, maximum documents) per base entity) of the step 2 entities, limited
    to what the user kept."""
    kept = active_entities(structure)
    profiles = []
    for base in [n for n, e in kept.items() if e["kind"] == "base"]:
        for node in profile_tree(db_name, base, share, maximum):
            if node["name"] in kept:
                props = {p["name"] for p in kept[node["name"]]["properties"]}
                node["properties"] = {f: i for f, i in node["properties"].items() if f in props}
                profiles.append(node)
    return profiles


def infer_associations(db_name, structure, step, log=print, criteria=None):
    """Step 3 or 4: associative relationships between the pairs that step allows,
    under the user's association criteria (defaults where not given). The criteria used
    are stored with the draft, in its "rules"."""
    c = criteria_of(criteria)
    profiles = _profiles(db_name, structure, c["sample_share"], c["sample_max"])
    edges = find_relationships(profiles, db_name, PAIR_RULE[step], log=log, crit=criteria)
    for e in edges:
        e["step"] = step
    return {"edges": edges, "rules": rules(criteria), "created_at": _now()}
