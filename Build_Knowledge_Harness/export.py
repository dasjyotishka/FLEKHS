"""
Exports of the validated knowledge base, for use outside FLEKHS:

  json  the pseudo-graph (adjacency list) with the evidence of every relationship and the
        provenance of every decision; machine-readable, for agents, pipelines and other tools
  md    a data dictionary: every entity, its properties and its relationships, in plain text
        for clinicians and analysts
  csv   the adjacency matrix: [A][B] = weight of the strongest relationship A -> B (1, 0.5 or 0)
"""
from datetime import datetime, timezone

from .registry import adjacency_list, adjacency_matrix, latest


def _clean(doc):
    return {k: v for k, v in doc.items() if k not in ("_id", "order", "updated_at")}


def as_json(db_name):
    state = latest(db_name) or {}
    rules = {f"step{s}": (state.get(f"step{s}") or {}).get("rules") for s in (3, 4)}
    return {
        "database": db_name,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "criteria": rules,
        "entities": [_clean(d) for d in adjacency_list(db_name)],
    }


def _rel_line(r):
    if r["relationship_type"] == "containment":
        return f"- contains **{r['entity']}** (field `{r['source_field']}`)"
    scores = ", ".join(f"{k} {r[k]:.2f}" for k, n in (("target_key_ratio", "U"), ("name_similarity", "S"),
                                                      ("overlap", "I")) if r.get(k) is not None)
    who = "set by the user" if r.get("type") == "user_defined" else "inferred"
    return (f"- `{r['source_field']}` references **{r['entity']}**.`{r['target_field']}` "
            f"({r['strength']}, {who}{'; ' + scores if scores else ''})")


def as_markdown(db_name):
    docs = adjacency_list(db_name)
    out = [f"# Data dictionary: {db_name}", "",
           f"{len(docs)} entities, validated in FLEKHS. Scores: U uniqueness, S name similarity, I inclusion.", ""]
    for d in docs:
        kind = "base entity (collection)" if d["entity_type"] == "base" else f"sub-entity, {d.get('sub_entity_kind')}"
        out.append(f"## {d['entity']}")
        out.append(f"*{kind}*; collection `{d['collection']}`" + (f", path `{d['path']}`" if d.get("path") else "")
                   + (f"; about {d['document_count']:,} records" if d.get("document_count") else ""))
        if d.get("properties"):
            out.append("")
            out.append("Properties: " + ", ".join(f"`{p}`" for p in d["properties"]))
        if d.get("relationships"):
            out.append("")
            out += [_rel_line(r) for r in d["relationships"]]
        out.append("")
    return "\n".join(out)


def as_matrix_csv(db_name):
    m = adjacency_matrix(adjacency_list(db_name))
    names = m["entities"]
    quote = lambda x: f'"{x}"' if ("," in x or '"' in x) else x
    lines = ["," + ",".join(quote(n) for n in names)]
    for n, row in zip(names, m["values"]):
        lines.append(quote(n) + "," + ",".join(f"{v:g}" for v in row))
    return "\n".join(lines) + "\n"
