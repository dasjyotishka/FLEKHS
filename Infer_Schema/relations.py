"""
Associative relationships (steps 3 and 4). The rules are deliberately simple.

A relationship A.f -> B.g reads "a value of property f of entity A points at a record of
entity B through property g", like a foreign key. Two signals are checked:

1. NAME MATCH (semantic). The embedding model (semantic.py) scores the similarity of
     a) the two property names                          subject_id  ~ subject_id
   and, when g is an identifier (its name ends in id / key / code / name / identifier),
   of B's name with how A names it:
     b) the property name f                             specimen    ~ SPECIMEN
     c) the sub-entity that holds f                     managingOrganization.reference ~ ORGANIZATION
     d) the type written in f's values                  "Patient/123" ~ PATIENT
   The names match when the best score is at least NAME_SIM. Words shared by the start
   of every collection name (e.g. "Mimic") are ignored.

2. VALUE INCLUSION. overlap = share of A.f's sampled values that exist in B.g (all of
   B.g's values, read from the database). A value also counts as included when its last
   part is ("Patient/123" or "urn:uuid:123" is included in B.g when "123" is).

Only identifiers can reference: A.f must hold text or whole numbers (decimals are
measurements, true / false is a flag), and B.g must be key-like: its uniqueness (distinct
values / records of B) is at least MIN_KEY_RATIO. B must not be a large fact table.

    strong (1)   names match AND overlap >= MIN_OVERLAP
    weak (0.5)   only one signal holds:
                 - the names match, but only some values are included (0 < overlap < MIN_OVERLAP)
                 - the values are included (overlap >= MIN_OVERLAP), but the names do not match;
                   only for text values with at least MIN_DISTINCT of them, since small
                   numbers coincide by chance

To keep the result readable:
    - one relationship per pair of properties: if both directions pass, the stronger
      one is kept (tie: the one pointing at the more unique side)
    - a property with a strong relationship into B has no weak ones into B as well
    - two properties that both strongly reference the same key are not linked to each
      other: they already join through that key
"""
import re
from collections import Counter, defaultdict

from profiler import LARGE_ENTITY, SAMPLE_SIZE, distinct_values
from semantic import model_label, similarity_matrix, words

NAME_SIM = 0.75
MIN_OVERLAP = 0.8
MIN_KEY_RATIO = 0.3
MIN_DISTINCT = 5
REF_SHARE = 0.8             # share of values that must look like "Type/id" to name a type
STRENGTH_WEIGHT = {"strong": 1.0, "weak": 0.5}
ID_WORDS = {"id", "key", "code", "name", "identifier"}

_REF = re.compile(r"^([a-z][a-z0-9_]*)/[^/\s]+$")
_SPLIT = re.compile(r"[/:#|]")
_INTEGER = re.compile(r"-?\d+")
_DECIMAL = re.compile(r"-?\d*\.\d+(e-?\d+)?|-?\d+e-?\d+|nan|inf")


def rules():
    """Sent to the UI so the explanation always matches the code."""
    return {"name_sim": NAME_SIM, "min_overlap": MIN_OVERLAP, "min_key_ratio": MIN_KEY_RATIO,
            "min_distinct": MIN_DISTINCT, "sample_size": SAMPLE_SIZE, "large_entity": LARGE_ENTITY,
            "strong_weight": STRENGTH_WEIGHT["strong"], "weak_weight": STRENGTH_WEIGHT["weak"],
            "model": model_label()}


def _tail(value):
    """'patient/123' -> '123', 'urn:uuid:123' -> '123'; None when there is no prefix."""
    last = _SPLIT.split(value)[-1]
    return last if last and last != value else None


def overlap(source_values, target_values):
    if not source_values:
        return 0.0
    hit = sum(1 for v in source_values if v in target_values or _tail(v) in target_values)
    return hit / len(source_values)


def _pct(v):
    return f"{round(v * 100)}%"


def _is_id(field):
    w = words(field).split()
    return bool(w) and w[-1] in ID_WORDS


def _entity_words(profiles):
    """The name each entity goes by: base -> collection name minus the words every
    collection starts with; sub-entity -> its own field name."""
    bases = [words(p["name"]).split() for p in profiles if p["kind"] == "base"]
    common = 0
    if len(bases) > 1:
        while all(len(b) > common + 1 and b[common] == bases[0][common] for b in bases):
            common += 1
    out = {}
    for p in profiles:
        if p["kind"] == "base":
            out[p["name"]] = " ".join(words(p["name"]).split()[common:])
        else:
            out[p["name"]] = words(p["path"].split(".")[-1])
    return out


def _columns(profiles):
    """Every property holding identifiers (text or whole numbers), as a comparable column."""
    cols = []
    for p in profiles:
        for field, info in p["properties"].items():
            values = info["_values"]
            if not values or values <= {"true", "false"} or any(_DECIMAL.fullmatch(v) for v in values):
                continue
            refs = Counter(m.group(1) for v in values if (m := _REF.match(v)))
            ref_type, n = refs.most_common(1)[0] if refs else (None, 0)
            cols.append({
                "entity": p["name"], "field": field, "values": values,
                "examples": info["examples"], "distinct": len(values),
                "is_text": any(not _INTEGER.fullmatch(v) for v in values),
                "ref_type": words(ref_type) if n >= REF_SHARE * len(values) else None,
            })
    return cols


class _Names:
    """Semantic name scores between columns (rule 1 a-d), from one similarity matrix."""

    def __init__(self, profiles, cols):
        self.entity = _entity_words(profiles)
        self.holder = {p["name"]: self.entity[p["name"]] for p in profiles if p["kind"] != "base"}
        texts = {words(c["field"]) for c in cols} | set(self.entity.values())
        texts |= {c["ref_type"] for c in cols if c["ref_type"]}
        texts = sorted(texts)
        self.index = {t: i for i, t in enumerate(texts)}
        self.sim = similarity_matrix(texts)

    def _s(self, a, b):
        return float(self.sim[self.index[a], self.index[b]])

    def score(self, s, t):
        """(best score, which rule) for A.f -> B.g."""
        options = [(self._s(words(s["field"]), words(t["field"])), "similar_field_names")]
        if _is_id(t["field"]):
            target = self.entity[t["entity"]]
            options.append((self._s(words(s["field"]), target), "field_named_after_target"))
            if s["entity"] in self.holder:
                options.append((self._s(self.holder[s["entity"]], target), "holder_named_after_target"))
            if s["ref_type"]:
                options.append((self._s(s["ref_type"], target), "values_name_target"))
        return max(options)

    def explain(self, rule, score, s, t):
        target = self.entity[t["entity"]]
        if rule == "similar_field_names":
            if words(s["field"]) == words(t["field"]):
                return f"same property name '{s['field']}'"
            return f"similar property names '{s['field']}' ~ '{t['field']}' ({score:.2f})"
        if rule == "field_named_after_target":
            return f"'{s['field']}' is named after '{target}' ({score:.2f})"
        if rule == "holder_named_after_target":
            return f"the sub-entity '{self.holder[s['entity']]}' holding it is named after '{target}' ({score:.2f})"
        return f"its values name the type '{s['ref_type']}' ~ '{target}' ({score:.2f})"


def _shared_value_index(cols):
    """For each column, the columns that share at least one sampled value with it
    (directly, or through the value's last part). A cheap filter before the database is read."""
    holders = defaultdict(set)
    for i, c in enumerate(cols):
        for v in c["values"]:
            holders[v].add(i)
    shares = []
    for c in cols:
        hits = set()
        for v in c["values"]:
            hits |= holders.get(v, set())
            tail = _tail(v)
            if tail:
                hits |= holders.get(tail, set())
        shares.append(hits)
    return shares


def find_relationships(profiles, db_name, allow_pair, log=print):
    """
    Every associative relationship the rules support between entities A and B for
    which allow_pair(A, B) is true. `profiles` come from profiler.profile_tree.
    """
    entities = {p["name"]: p for p in profiles}
    cols = _columns(profiles)
    names = _Names(profiles, cols)
    shares = _shared_value_index(cols)
    log(f"Comparing {len(cols)} properties of {len(profiles)} entities (names: {model_label()})")

    target_values = {}

    def values_of(t):
        key = (t["entity"], t["field"])
        if key not in target_values:
            e = entities[t["entity"]]
            target_values[key] = distinct_values(db_name, e["base"], e["path"], t["field"])
        return target_values[key]

    found = []
    for i, s in enumerate(cols):
        for j, t in enumerate(cols):
            if s["entity"] == t["entity"] or entities[t["entity"]]["is_large"]:
                continue
            if not allow_pair(s["entity"], t["entity"]):
                continue
            score, rule = names.score(s, t)
            name_ok = score >= NAME_SIM
            if not name_ok and j not in shares[i]:
                continue
            tv = values_of(t)
            uniq = min(1.0, len(tv) / max(entities[t["entity"]]["count"], 1))
            if uniq < MIN_KEY_RATIO:                     # B.g is not a key
                continue
            ov = overlap(s["values"], tv)
            evidence = (f"{_pct(ov)} of {s['entity']}.{s['field']} values are found in "
                        f"{t['entity']}.{t['field']}, a key ({_pct(uniq)} unique)")
            if name_ok and ov >= MIN_OVERLAP:
                strength = "strong"
                reason = f"Strong: {names.explain(rule, score, s, t)}; {evidence}."
            elif name_ok and ov > 0:
                strength = "weak"
                reason = f"Weak: {names.explain(rule, score, s, t)}, but only {evidence} (needs ≥ {_pct(MIN_OVERLAP)})."
            elif ov >= MIN_OVERLAP and s["is_text"] and s["distinct"] >= MIN_DISTINCT:
                strength, rule = "weak", "values_only"
                reason = f"Weak: {evidence}, but the names do not match (best score {score:.2f} < {NAME_SIM})."
            else:
                continue
            found.append({
                "id": f"{s['entity']}|{s['field']}->{t['entity']}|{t['field']}",
                "kind": "associative",
                "source": s["entity"], "source_field": s["field"],
                "target": t["entity"], "target_field": t["field"],
                "strength": strength, "agent_strength": strength,
                "weight": STRENGTH_WEIGHT[strength], "active": True, "origin": "agent",
                "rule": rule, "name_similarity": round(score, 3),
                "overlap": round(ov, 3), "target_key_ratio": round(uniq, 3),
                "examples": s["examples"], "reason": reason,
            })

    edges = _prune(found)
    n_strong = sum(e["strength"] == "strong" for e in edges)
    log(f"Associative relationships: {n_strong} strong, {len(edges) - n_strong} weak")
    return sorted(edges, key=lambda e: (e["strength"] != "strong", e["id"]))


def _prune(found):
    """The three readability rules of the module docstring."""
    def rank(e):
        return e["strength"] == "strong", e["target_key_ratio"]

    best = {}
    for e in found:
        pair = frozenset({(e["source"], e["source_field"]), (e["target"], e["target_field"])})
        if pair not in best or rank(e) > rank(best[pair]):
            best[pair] = e
    edges = list(best.values())

    strong = [e for e in edges if e["strength"] == "strong"]
    strong_into = {(e["source"], e["source_field"], e["target"]) for e in strong}
    keys_of = defaultdict(set)
    for e in strong:
        keys_of[(e["source"], e["source_field"])].add((e["target"], e["target_field"]))

    def keep(e):
        if e["strength"] == "strong":
            return True
        if (e["source"], e["source_field"], e["target"]) in strong_into:
            return False
        return not (keys_of[(e["source"], e["source_field"])] & keys_of[(e["target"], e["target_field"])])

    return [e for e in edges if keep(e)]


def verify_edge(db_name, source, source_field, target, target_field):
    """(overlap, target uniqueness) of a relationship a user added. source / target: {base, path, count}."""
    sv = distinct_values(db_name, source["base"], source["path"], source_field, sample=True)
    tv = distinct_values(db_name, target["base"], target["path"], target_field)
    return round(overlap(sv, tv), 3), round(min(1.0, len(tv) / max(target.get("count") or 0, 1)), 3)
