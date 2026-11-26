"""
What each base entity (collection) contains, found recursively from a sample.

Every field of the sampled documents is sorted by the shape of its value:
    key-value pairs (an object, or a list of objects)  -> sub-entity, walked again
    anything else (text, number, date, true/false,
                   a list of plain values)              -> property
A sub-entity is named after its path: MimicPatient.identifier.type.coding.

When the objects of a field use more than MAX_KEYS different keys, the keys are data
(gene names, dates, ...), not field names. Such a sub-entity is kept whole, of kind "map",
and not split further.
"""
from .mongo import client

SAMPLE_SIZE = 2000          # documents sampled per base entity
MAX_DEPTH = 8               # deeper nesting stays inside the deepest sub-entity
MAX_KEYS = 50               # more different keys than this: the object is a map (keys are data)
TARGET_SAMPLE = 50_000      # documents sampled to check a target property B.g (uniqueness, inclusion)


def _type_name(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return type(value).__name__


def normalize(value):
    """Values are compared as trimmed lower-case text; a whole float (12.0) as the integer (12)."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip().lower()


def profile_tree(db_name, collection):
    """The base entity `collection` and all its sub-entities, parents before children."""
    coll = client[db_name][collection]
    count = coll.estimated_document_count()
    docs = list(coll.aggregate([{"$sample": {"size": SAMPLE_SIZE}}, {"$project": {"_id": 0}}]))
    out = []
    _walk(out, docs, name=collection, base=collection, parent=None, path="",
          kind="base", depth=0, count=count)
    return out


def _walk(out, records, name, base, parent, path, kind, depth, count):
    node = {"name": name, "base": base, "parent": parent, "path": path, "kind": kind,
            "depth": depth, "count": count,
            "sampled": len(records), "properties": {}, "children": []}
    out.append(node)
    keys = {k for rec in records for k in rec}
    if depth > 0 and len(keys) > MAX_KEYS:                # a map: its keys are data
        node.update(kind="map", keys=len(keys), key_examples=sorted(keys)[:5])
        return

    fields = {}
    for rec in records:
        for key, value in rec.items():
            f = fields.setdefault(key, {"present": 0, "types": set(), "is_list": False,
                                        "values": set(), "examples": [], "nested": []})
            f["present"] += 1
            f["types"].add(_type_name(value))
            f["is_list"] |= isinstance(value, list)
            for v in value if isinstance(value, list) else [value]:
                if isinstance(v, dict):
                    f["nested"].append(v)
                elif v is not None and not isinstance(v, list):
                    norm = normalize(v)
                    if norm not in f["values"] and len(f["examples"]) < 3:
                        f["examples"].append(str(v))
                    f["values"].add(norm)

    for key in sorted(fields):
        f = fields[key]
        if f["nested"] and depth < MAX_DEPTH:            # key-value pairs: a sub-entity
            child = f"{name}.{key}"
            node["children"].append(child)
            _walk(out, f["nested"], name=child, base=base, parent=name,
                  path=f"{path}.{key}" if path else key,
                  kind="array" if f["is_list"] else "object", depth=depth + 1,
                  count=round(count * len(f["nested"]) / max(len(records), 1)))
        else:                                            # a plain value: a property
            node["properties"][key] = {
                "types": sorted(f["types"]),
                "is_list": f["is_list"],
                "presence": round(f["present"] / max(len(records), 1), 3),
                "distinct": len(f["values"]),
                "examples": f["examples"],
                "_values": f["values"],
            }


def sample_values(db_name, base, path, field, size=TARGET_SAMPLE):
    """
    (distinct normalized values, number of records) of property `field` of the entity at `path`
    inside collection `base`, from a random sample of `size` documents (the whole collection
    when it is smaller). Records = records of the entity in the sample, with or without the field.
    $unwind on every level opens lists of sub-entities; on a plain object it is a no-op.
    """
    full = f"{path}.{field}" if path else field
    parts = full.split(".")
    pipeline = [{"$sample": {"size": size}}]
    pipeline += [{"$unwind": "$" + ".".join(parts[:i])} for i in range(1, len(parts))]       # the entity's records
    pipeline += [{"$unwind": {"path": "$" + full, "preserveNullAndEmptyArrays": True}},     # list values
                 {"$group": {"_id": "$" + full, "n": {"$sum": 1}}}]
    try:
        rows = list(client[db_name][base].aggregate(pipeline, allowDiskUse=True))
    except Exception:       # a field name MongoDB cannot address (e.g. containing "$")
        return set(), 0
    values = {normalize(r["_id"]) for r in rows if r["_id"] is not None and not isinstance(r["_id"], dict)}
    return values, sum(r["n"] for r in rows)


def public(node):
    """A profiled entity without the internal value sets (JSON-safe)."""
    return {**{k: v for k, v in node.items() if k != "properties"},
            "properties": {f: {k: v for k, v in i.items() if k != "_values"}
                           for f, i in node["properties"].items()}}
