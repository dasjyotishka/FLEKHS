"""
Step 5, Explore: use the validated pseudo-graph to reach the data, without an LLM.

The user (or any agent, through the API) names the attributes of interest in plain words,
e.g. "sex, OS event, ctDNA concentration, TP53 VAF". FLEKHS then

  1. MATCHES each term to an entity or a property of the pseudo-graph: every word of the
     term must appear in the entity path + property name (lexical match); otherwise the
     closest one by the same embedding model as steps 3 and 4 (semantic.py);
  2. CONNECTS the matched entities through the validated relationships, like keyword search
     over a schema graph (BANKS, DISCOVER): a root base entity is chosen so that the sum of
     shortest-path costs to all matches is smallest. Containment is free to follow (the data
     sits in the same document); a strong association costs 1 and a weak one 2;
  3. COMPILES the join tree into one MongoDB aggregation pipeline: containment becomes a
     dotted path, an association becomes a $lookup that compares the last part of the
     values, normalised as in step 3 / 4 ("Patient/123" matches "123"). When a sample shows
     that the stored values (or the normalised local ones) match as well, the $lookup compares
     fields directly, which MongoDB runs as a hash join; each condition is checked as soon as
     the entities it names are joined;
  4. RUNS it read-only and returns a flat table (one column per matched property),
     optionally filtered by simple conditions ("C3D1 > C2D1", "sex_female = 0"). A preview
     reads up to FULL_SCAN_LIMIT documents within MAX_TIME_MS; a download (full=True) reads
     every document without a time limit.

Nothing is written to any database.
"""
import heapq
import re

from pymongo.errors import ExecutionTimeout

from .mongo import client
from .registry import adjacency_list
from .semantic import similarity_matrix, words

CONTAINMENT_COST = 0.0
ASSOCIATION_COST = {1.0: 1.0, 0.5: 2.0}         # by weight: strong 1, weak 2
REVERSE_COST = 0.5                                # following a reference backwards (from the referenced
                                                  # record to the referencing ones) would keep one row per
                                                  # referenced record, so the root is put on the referencing side
SEMANTIC_MIN = 0.45                               # below this, a term is reported as unmatched
PREVIEW_ROWS = 50
MAX_ROWS = 100_000                                # rows returned for a download
FULL_SCAN_LIMIT = 100_000                         # larger root collections are previewed on their first documents
DEFAULT_LIMIT = 2_000                             # (also when reading all of them exceeds MAX_TIME_MS);
MAX_TIME_MS = 30_000                              # a download always reads every document
OPS = {"=": "$eq", "==": "$eq", "!=": "$ne", ">": "$gt", ">=": "$gte", "<": "$lt", "<=": "$lte"}
_NOT_ALNUM = re.compile(r"[^a-z0-9]")


def _bare(text):
    return _NOT_ALNUM.sub("", (text or "").lower())


def _label(doc, prop=None):
    """'gene_data TP53 Max of VAF (time_series) [BL]' style description used for matching."""
    path = doc.get("path") or doc["collection"]
    return f"{doc['collection']} {path}" + (f" {prop}" if prop else "")


# ---- 1. matching ----------------------------------------------------------------

def _candidates(docs):
    """Every entity with properties, and every property: (kind, entity, property, label)."""
    out = []
    for d in docs:
        props = d.get("properties") or []
        if props:
            out.append(("entity", d["entity"], None, _label(d)))
        out += [("property", d["entity"], p, _label(d, p)) for p in props]
    return out


def _tokens(text):
    """Lower-case words: split at separators and at lower->upper case changes only, so that
    'ct_DNA_concentration' -> ct, dna, concentration and 'C3D1' stays one word, c3d1."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "")
    return [w for w in re.split(r"[^A-Za-z0-9]+", text.lower()) if w]


def _lexical(term, label):
    """(1, exact words) when every word of the term occurs in the label, else (0, 0). A word occurs
    when it is a label word or the start of one; a word of 5 letters or more may also occur inside
    the label written without separators ('ctdna' in 'ct_DNA')."""
    tokens, lab = _tokens(term), _tokens(label)
    if not tokens:
        return 0.0, 0
    joined = "".join(lab)
    exact = sum(1 for t in tokens if t in lab)
    ok = all(t in lab or any(w.startswith(t) for w in lab) or (len(t) >= 5 and t in joined) for t in tokens)
    return (1.0, exact) if ok else (0.0, 0)


def match_terms(terms, docs):
    """For each term: the best entity / property, how it matched, and runner-ups."""
    cands = _candidates(docs)
    if not cands:
        return []
    sem = similarity_matrix([words(t) for t in terms] + [words(c[3]) for c in cands])
    out = []
    for i, term in enumerate(terms):
        scored = []
        for j, c in enumerate(cands):
            lex, exact = _lexical(term, c[3])
            # prefer lexical hits; among them, the most words matched exactly, then the shortest
            # description (the most specific)
            key = (lex, exact, -len(c[3])) if lex else (0.0, 0, float(sem[i, len(terms) + j]))
            scored.append((key, j, lex, float(sem[i, len(terms) + j])))
        scored.sort(reverse=True)
        (_, j, lex, s), rest = scored[0], scored[1:4]
        kind, entity, prop, label = cands[j]
        ok = lex == 1.0 or s >= SEMANTIC_MIN
        out.append({"term": term, "matched": ok, "kind": kind, "entity": entity, "property": prop,
                    "how": "name" if lex == 1.0 else "semantic", "score": round(1.0 if lex else s, 3),
                    "alternatives": [{"entity": cands[k][1], "property": cands[k][2]} for _, k, _, _ in rest]})
    return out


# ---- 2. connecting ---------------------------------------------------------------

def _graph(docs):
    """Undirected adjacency: entity -> [(neighbour, cost, edge)]; edge keeps its direction."""
    adj = {d["entity"]: [] for d in docs}
    for d in docs:
        for r in d.get("relationships", []):
            if r["entity"] not in adj:
                continue
            cost = CONTAINMENT_COST if r["relationship_type"] == "containment" \
                else ASSOCIATION_COST.get(r["weight"], 2.0)
            edge = {"source": d["entity"], "target": r["entity"], "type": r["relationship_type"],
                    "source_field": r.get("source_field"), "target_field": r.get("target_field"),
                    "weight": r["weight"]}
            back = cost + (REVERSE_COST if r["relationship_type"] == "associative" else 0.0)
            adj[d["entity"]].append((r["entity"], cost, edge))
            adj[r["entity"]].append((d["entity"], back, edge))
    return adj


def _dijkstra(adj, root):
    dist, prev, heap = {root: 0.0}, {}, [(0.0, root)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        for v, c, edge in adj[u]:
            if d + c < dist.get(v, float("inf")):
                dist[v], prev[v] = d + c, (u, edge)
                heapq.heappush(heap, (d + c, v))
    return dist, prev


def join_tree(docs, entities):
    """The root base entity and the union of shortest paths from it to every matched entity."""
    adj = _graph(docs)
    bases = [d["entity"] for d in docs if d["entity_type"] == "base"]
    best = None
    for root in bases:
        dist, prev = _dijkstra(adj, root)
        if all(e in dist for e in entities):
            cost = sum(dist[e] for e in set(entities))
            if best is None or cost < best[0]:
                best = (cost, root, prev)
    if best is None:
        return None
    cost, root, prev = best
    edges = {}                                         # child entity -> (parent entity, edge)
    for e in set(entities):
        while e != root and e not in edges:
            edges[e] = prev[e]
            e = prev[e][0]
    return {"root": root, "cost": cost, "edges": edges}


# ---- 3. compiling ----------------------------------------------------------------

def _norm(expr):
    """MongoDB expression: last part after '/', ':', '#' or '|', as trimmed lower-case text."""
    as_text = {"$convert": {"input": expr, "to": "string", "onError": None, "onNull": None}}
    last = as_text
    for sep in ("/", ":", "#", "|"):
        last = {"$arrayElemAt": [{"$split": [last, sep]}, -1]}
    return {"$toLower": {"$trim": {"input": last}}}


def _array_prefixes(docs_by_name, collection, path):
    """The parts of `path` inside `collection` that hold lists of objects (to $unwind before a join)."""
    out, parts = [], (path or "").split(".") if path else []
    for i in range(1, len(parts) + 1):
        name = f"{collection}.{'.'.join(parts[:i])}".upper()
        if (docs_by_name.get(name) or {}).get("sub_entity_kind", "").startswith("a list"):
            out.append(".".join(parts[:i]))
    return out


_NONE_KEY = "\u0000flekh:none"                     # stands for a missing key, so it never joins
_JOIN_MODE = {}                                      # (db, local, foreign) -> join mode, cached per server run
JOIN_SAMPLE_SOURCE, JOIN_SAMPLE_TARGET = 2_000, 50_000


def _pnorm(v):
    """Python twin of _norm, for the sampled values used to choose a join mode."""
    if v is None or isinstance(v, (bool, list, dict)):
        return None
    s = str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
    for sep in ("/", ":", "#", "|"):
        s = s.split(sep)[-1]
    return s.strip().lower()


def _join_mode(db_name, l_coll, l_unwind, l_path, f_coll, f_path):
    """How to compile one association, chosen on samples of both sides:
      'raw'   the stored values already match as they are (cell_type_name, specimen_id);
      'norm'  the normalised local value matches the stored foreign value ("Patient/12" -> "12");
      'slow'  only the full normalisation on both sides works.
    'raw' and 'norm' compile to a $lookup on localField / foreignField, which MongoDB runs as a hash
    (or index) join; 'slow' to a correlated $lookup that compares normalised values for every row.
    A fast mode is used only if, on the sample, it finds exactly the values the normalised comparison finds."""
    key = (db_name, l_coll, l_path, f_coll, f_path)
    if key in _JOIN_MODE:
        return _JOIN_MODE[key]
    db = client[db_name]
    local = [d.get("v") for d in db[l_coll].aggregate(
        [{"$sample": {"size": JOIN_SAMPLE_SOURCE}}]
        + [{"$unwind": {"path": "$" + a, "preserveNullAndEmptyArrays": True}} for a in l_unwind]
        + [{"$project": {"_id": 0, "v": "$" + l_path}}], allowDiskUse=True)]
    foreign = [d.get("v") for d in db[f_coll].aggregate(
        [{"$sample": {"size": JOIN_SAMPLE_TARGET}}, {"$project": {"_id": 0, "v": "$" + f_path}}],
        allowDiskUse=True)]
    mode = "slow"
    if not any(isinstance(v, (list, dict)) for v in local + foreign):
        raw = {v for v in foreign if v is not None and not isinstance(v, bool)}
        normed = {_pnorm(v) for v in raw} - {None}
        local = [v for v in local if v is not None and not isinstance(v, bool)]
        found = [_pnorm(v) in normed for v in local]
        if any(found):
            if all((v in raw) == f for v, f in zip(local, found)):
                mode = "raw"
            elif all((_pnorm(v) in raw) == f for v, f in zip(local, found)):
                mode = "norm"
    _JOIN_MODE[key] = mode
    return mode


def compile_pipeline(docs, tree, matches, conditions=(), db_name=None):
    """(collection, pipeline stages before the projection, {column: field path}).
    A condition is checked as soon as the entities it names are joined, so that later joins run on
    the rows that remain; all conditions are checked again on the final rows."""
    by = {d["entity"]: d for d in docs}
    root = by[tree["root"]]
    where = {tree["root"]: None}                       # entity -> alias of the joined document (None = root)
    stages, n_join = [], 0

    def prefix(entity):
        alias, path = where[entity], by[entity].get("path")
        return ".".join(p for p in (alias, path) if p)

    def place(entity):
        """Make `entity` reachable in the pipeline (recursively from the root)."""
        nonlocal n_join
        if entity in where:
            return
        parent, edge = tree["edges"][entity]
        place(parent)
        if edge["type"] == "containment":              # same document: only the path changes
            where[entity] = where[parent]
            return
        # an association between two collections (or within one collection, through a self-join)
        forward = edge["source"] == parent
        local_field = edge["source_field"] if forward else edge["target_field"]
        foreign_field = edge["target_field"] if forward else edge["source_field"]
        p_path = prefix(parent)
        for arr in _array_prefixes(by, by[parent]["collection"], by[parent].get("path")):
            stages.append({"$unwind": {"path": "$" + ".".join(x for x in (where[parent], arr) if x),
                                       "preserveNullAndEmptyArrays": True}})
        local = ".".join(x for x in (p_path, local_field) if x)
        e_doc = by[entity]
        e_arrays = _array_prefixes(by, e_doc["collection"], e_doc.get("path"))
        foreign = ".".join(x for x in (e_doc.get("path"), foreign_field) if x)
        n_join += 1
        alias = f"join{n_join}"
        p_doc = by[parent]
        mode = "slow" if e_arrays or not db_name else _join_mode(
            db_name, p_doc["collection"], _array_prefixes(by, p_doc["collection"], p_doc.get("path")),
            ".".join(x for x in (p_doc.get("path"), local_field) if x), e_doc["collection"], foreign)
        if mode == "slow":
            inner = [{"$unwind": {"path": "$" + arr, "preserveNullAndEmptyArrays": True}} for arr in e_arrays]
            inner.append({"$match": {"$expr": {"$and": [{"$ne": ["$$k", None]},
                                                       {"$eq": [_norm("$" + foreign), "$$k"]}]}}})
            inner.append({"$limit": 1})
            stages.append({"$lookup": {"from": e_doc["collection"], "let": {"k": _norm("$" + local)},
                                       "pipeline": inner, "as": alias}})
            stages.append({"$unwind": {"path": "$" + alias, "preserveNullAndEmptyArrays": True}})
        else:
            if mode == "norm":                         # the normalised local value, as a temporary key
                k = f"_k{n_join}"
                stages.append({"$set": {k: {"$ifNull": [_norm("$" + local), _NONE_KEY]}}})
            else:                                      # the stored value: no stage before the $lookup,
                k = local                              # so MongoDB can run it as a hash join
            stages.append({"$lookup": {"from": e_doc["collection"], "localField": k,
                                       "foreignField": foreign, "as": alias}})
            # one referenced record, as with $limit 1; a missing key matches the records without the
            # field, which are not references and are dropped
            stages.append({"$set": {alias: {"$first": {"$filter": {
                "input": "$" + alias, "cond": {"$ne": [{"$ifNull": ["$$this." + foreign, None]}, None]}}}}}})
        where[entity] = alias

    columns, owner = {}, {}
    for m in matches:
        if not m["matched"]:
            continue
        d = by[m["entity"]]
        short = (d.get("path") or d["collection"]).split(".")[-1]
        props = [m["property"]] if m["kind"] == "property" else d.get("properties", [])
        for p in props:
            owner[f"{short}: {p}"] = m["entity"]

    def path_of(col):
        m_entity = owner[col]
        return "$" + ".".join(x for x in (prefix(m_entity), col.split(": ", 1)[1]) if x)

    # entities named in conditions first, each condition right after what it needs (except "!=",
    # which may only be checked on the final rows: a later $unwind can turn a list into its elements)
    pending = [c for c in conditions if c["op"] != "!="]

    def flush():
        for c in list(pending):
            cols = [c["left"]] + ([c["right"]] if c["right_is_column"] else [])
            if all(owner.get(x) in where for x in cols):
                stages.append({"$match": {"$expr": _condition(c, path_of)}})
                pending.remove(c)

    flush()
    for c in conditions:
        for col in [c["left"]] + ([c["right"]] if c["right_is_column"] else []):
            if col in owner:
                place(owner[col])
                flush()
    for m in matches:
        if m["matched"]:
            place(m["entity"])
            flush()
    for col in owner:
        columns[col] = path_of(col)
    return root["collection"], stages, columns


# ---- 4. one query field: attributes and conditions -------------------------------

_OP = re.compile(r"^\s*(.+?)\s*(==|!=|>=|<=|=|>|<)\s*(.+?)\s*$")


def split_query(text):
    """'cell type, cell type = Monocytes, concentration > 2.5' -> terms, conditions.
    Items are separated by commas (a comma inside quotes is kept). An item with a comparison is a
    condition (left, op, right); its left side is an attribute too, so it is always fetched."""
    items, cur, quote = [], "", None
    for ch in text or "":
        if quote:
            quote = None if ch == quote else quote
            cur += ch
        elif ch in "\"'":
            quote = ch
            cur += ch
        elif ch in ",;\n":
            items.append(cur)
            cur = ""
        else:
            cur += ch
    items.append(cur)
    terms, conds = [], []
    for item in (i.strip() for i in items):
        if not item:
            continue
        m = _OP.match(item)
        if m:
            conds.append(m.groups())
        else:
            terms.append(item)
    return terms, conds


def _columns_of(match, by):
    """The result columns one match contributes (same names as compile_pipeline)."""
    d = by[match["entity"]]
    short = (d.get("path") or d["collection"]).split(".")[-1]
    props = [match["property"]] if match["kind"] == "property" else d.get("properties", [])
    return [f"{short}: {p}" for p in props]


def _by_name(text, names):
    """A column named by `text`: its full name, its property name, or an unambiguous part of it."""
    text = text.strip()
    for found in ([c for c in names if c == text],
                  [c for c in names if c.split(": ")[-1] == text],
                  [c for c in names if _lexical(text, c)[0] == 1.0]):
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            return None
    return None


def _literal(text):
    """A value written in a condition: quoted text, a number, true / false, or plain text."""
    t = text.strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        return t[1:-1], True
    try:
        return (float(t) if any(c in t for c in ".eE") else int(t)), True
    except ValueError:
        pass
    if t.lower() in ("true", "false"):
        return t.lower() == "true", True
    return t, False


def _resolve_conditions(conds, matches, docs):
    """Each condition -> (left column, op, right column or value). Attributes named only in a
    condition are matched and added to `matches`. The right side is another attribute when it
    names a result column, or a property of the same entity as the left side ("ctDNA C3D1 >
    ctDNA C2D1"); otherwise it is a value ("cell type = Monocytes")."""
    by = {d["entity"]: d for d in docs}
    have = {(m["entity"], m["property"]) for m in matches if m["matched"]}

    def names():
        return [c for m in matches if m["matched"] for c in _columns_of(m, by)]

    def add(m):
        if (m["entity"], m["property"]) not in have:
            have.add((m["entity"], m["property"]))
            matches.append(m)

    out = []
    for left, op, right in conds:
        text = f"{left} {op} {right}"
        lcol = _by_name(left, names())
        if lcol is None:
            m = match_terms([left], docs)[0]
            if not m["matched"]:
                raise ValueError(f"Nothing in the knowledge base matches '{left}' (in '{text}')")
            cols = _columns_of(m, by)
            if len(cols) > 1:                            # a group: the member named by the condition
                # the member named by the condition: its words are in the member's name ("cell type" ->
                # cell_type_name) or the member's name is written in it ("condition coding code" -> code)
                named = [c for c in cols if _lexical(left, c.split(": ")[-1])[0] == 1.0
                         or _lexical(c.split(": ")[-1], left)[0] == 1.0]
                if len(named) == 1:
                    m = {**m, "kind": "property", "property": named[0].split(": ")[-1]}
                    cols = named
            if len(cols) != 1:
                raise ValueError(f"'{left}' (in '{text}') is a group of {len(cols)} attributes "
                                 f"({', '.join(c.split(': ')[-1] for c in cols[:6])}): name one of them")
            m["condition"] = True
            add(m)
            lcol, lent = cols[0], m["entity"]
        else:
            lent = next(m["entity"] for m in matches if m["matched"] and lcol in _columns_of(m, by))
        value, is_literal = _literal(right)
        rcol = None if is_literal else _by_name(right, names())
        if rcol is None and not is_literal:              # a property of the same entity?
            d = by[lent]
            hits = sorted((p for p in d.get("properties", []) if _lexical(right, _label(d, p))[0] == 1.0),
                          key=lambda p: (-_lexical(right, _label(d, p))[1], len(p)))
            if hits:
                m = {"term": right, "matched": True, "kind": "property", "entity": lent, "property": hits[0],
                     "how": "name", "score": 1.0, "alternatives": [], "condition": True}
                add(m)
                rcol = _columns_of(m, by)[0]
        out.append({"condition": text, "left": lcol, "op": op,
                    "right": rcol if rcol else value, "right_is_column": bool(rcol)})
    return out


def _values(expr):
    """The values of a column as a flat list: a single value -> [value], a list (or a list of lists,
    from a property inside nested lists of objects) -> its elements."""
    as_list = lambda e: {"$cond": [{"$isArray": e}, e, [e]]}
    flat = lambda e: {"$reduce": {"input": as_list(e), "initialValue": [],
                                  "in": {"$concatArrays": ["$$value", as_list("$$this")]}}}
    return flat(flat(expr))


def _condition(c, path_of=lambda col: f"${col}"):
    """A condition on columns that may hold lists: it holds when ANY value of the left column meets it
    (with ANY value of the right column, for a column on the right); != holds when NO value equals.
    `path_of` gives the field of a column: its name after the projection, its path before it."""
    left = _values(path_of(c["left"]))
    rights = _values(path_of(c["right"])) if c["right_is_column"] else [c["right"]]
    op = "$eq" if c["op"] == "!=" else OPS[c["op"]]
    # a number written in the condition is compared as a number, also with numbers stored as text
    # ("308335008", "60"); text that is not a number never meets it
    numeric = not c["right_is_column"] and isinstance(c["right"], (int, float)) and not isinstance(c["right"], bool)
    l = {"$convert": {"input": "$$l", "to": "double", "onError": None, "onNull": None}} if numeric else "$$l"
    any_ = {"$anyElementTrue": [{"$map": {"input": left, "as": "l", "in": {"$anyElementTrue": [
        {"$map": {"input": rights, "as": "r", "in": {"$and": [{"$ne": [l, None]}, {op: [l, "$$r"]}]}
                  if numeric else {op: [l, "$$r"]}}}]}}}]}
    return {"$not": [any_]} if c["op"] == "!=" else any_


def _filter_stage(conditions):
    conds = [_condition(c) for c in conditions]
    return {"$match": {"$expr": {"$and": conds}}} if conds else None


def explore(db_name, terms=None, filters=None, limit=None, all_rows=False, query=None, full=False):
    """`query` is the single field of the UI ("cell type, cell type = Monocytes, ..."); `terms` and
    `filters` ("column op value" strings) remain accepted for programs. `full`: every document of the
    root collection and every row, without a time limit (for a download, run as a background job)."""
    docs = adjacency_list(db_name)
    if not docs:
        raise ValueError("No validated pseudo-graph for this database yet")
    q_terms, conds = split_query(query) if query else ([], [])
    terms = [t.strip() for t in (terms or []) + q_terms if t and t.strip()]
    for f in filters or []:
        m = _OP.match(f or "")
        if not m:
            raise ValueError(f"Cannot read the condition '{f}' (use: attribute op value)")
        conds.append(m.groups())
    if not terms and not conds:
        raise ValueError("Name at least one attribute")
    matches = match_terms(terms, docs) if terms else []
    conditions = _resolve_conditions(conds, matches, docs)
    found = [m for m in matches if m["matched"]]
    if not found:
        return {"matches": matches, "tree": None, "columns": [], "rows": [], "filters": conditions}
    tree = join_tree(docs, [m["entity"] for m in found])
    if tree is None:
        return {"matches": matches, "tree": None, "columns": [], "rows": [], "filters": conditions,
                "message": "The matched entities are not connected in the validated pseudo-graph."}
    collection, stages, columns = compile_pipeline(docs, tree, found, conditions, db_name)
    total = client[db_name][collection].estimated_document_count()
    project = {"$project": {"_id": 0, **{c: p for c, p in columns.items()}}}
    match_stage = _filter_stage(conditions)
    coll = client[db_name][collection]
    complete = {"$match": {c: {"$ne": None} for c in columns}}

    def build(n):
        return ([{"$limit": n}] if n < total else []) + stages + [project] + ([match_stage] if match_stage else [])

    note = None
    if full:                                           # a download: everything, however long it takes
        limit = total
        pipeline = build(limit)
        rows = list(coll.aggregate(pipeline, allowDiskUse=True))
        n_rows = len(rows)
        n_complete = sum(all(r.get(c) is not None for c in columns) for r in rows)
    else:
        auto = not limit
        limit = int(limit or (total if total <= FULL_SCAN_LIMIT else DEFAULT_LIMIT))

        def preview(n):
            p = build(n)
            if all_rows:
                rows = list(coll.aggregate(p + [{"$limit": MAX_ROWS}], allowDiskUse=True, maxTimeMS=MAX_TIME_MS))
                return p, rows, len(rows), sum(all(r.get(c) is not None for c in columns) for r in rows)
            # one pass: the first rows, the number of rows and the number of complete rows
            out = next(coll.aggregate(p + [{"$facet": {
                "rows": [{"$limit": PREVIEW_ROWS}], "n": [{"$count": "n"}],
                "complete": [complete, {"$count": "n"}]}}], allowDiskUse=True, maxTimeMS=MAX_TIME_MS))
            return p, out["rows"], (out["n"] or [{"n": 0}])[0]["n"], (out["complete"] or [{"n": 0}])[0]["n"]

        try:
            pipeline, rows, n_rows, n_complete = preview(limit)
        except ExecutionTimeout:
            if not auto or limit <= DEFAULT_LIMIT:
                raise ValueError(f"The query took longer than {MAX_TIME_MS // 1000} s; "
                                 "download it to run it without a time limit")
            limit = DEFAULT_LIMIT
            pipeline, rows, n_rows, n_complete = preview(limit)
            note = (f"Reading all {total:,} documents took longer than {MAX_TIME_MS // 1000} s: the preview "
                    f"covers the first {limit:,}. The download covers every document.")
    path = [{"child": child, **edge} for child, (_, edge) in tree["edges"].items()]
    return {
        "matches": matches,
        "tree": {"root": tree["root"], "cost": tree["cost"], "edges": path},
        "collection": collection, "pipeline": pipeline, "columns": list(columns),
        "filters": conditions, "rows": rows,
        "n_rows": n_rows, "n_complete": n_complete,
        "scanned": min(limit, total), "total": total, "note": note,
    }
