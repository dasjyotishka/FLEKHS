"""
Associative relationships (steps 3 and 4). The rules are deliberately simple.

A relationship A.f -> B.g reads "a value of property f of entity A points at a record of
entity B through property g", like a foreign key. Three checks are made; the UI shows them
in the order UNIQUENESS (3 below), SIMILARITY (1), INCLUSION (2):

1. SIMILARITY (name match). The better of two scores:
     a) the embedding model (semantic.py) scores the two property names   subject_id ~ ID_Subject
     b) direct match: one name contains the other once both are lower-cased and stripped of
        every character that is not a letter or a digit (score 1)         subject ⊂ subject_id
   The names match when the score is at least NAME_SIM (the thresholds in capitals are
   defaults; the user can change them for a run, see criteria()).

Everything is estimated from samples, so a large collection costs no more than a small one:
A.f from the profile sample (SAMPLE_SIZE documents), B.g from TARGET_SAMPLE documents of B.
When B is no larger than its sample, the estimates are exact.

2. INCLUSION. overlap = share of A.f's sampled values that exist in B.g. A value also counts
   as included when its last part is ("Patient/123" or "urn:uuid:123" is included in B.g
   when "123" is). B's sample holds only part of B.g's values, so the share found in it is
   divided by that part (coverage, see _estimate).

3. UNIQUENESS. B.g must identify records of B: its uniqueness (distinct values / records of B)
   is at least MIN_KEY_RATIO. This also rules out large fact tables, whose values repeat.
   (Only properties holding text or whole numbers are compared at all: decimals are
   measurements and true / false is a flag, so they never point at a record.)

A relationship needs the key check, then:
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
import math
import re
from collections import defaultdict

from .profiler import SAMPLE_SIZE, TARGET_SAMPLE, sample_values
from .semantic import model_label, similarity_matrix, words

# Default association criteria. The user can change them for a run of step 3 or 4 (see criteria()).
NAME_SIM = 0.75
MIN_OVERLAP = 0.8
MIN_KEY_RATIO = 0.3
MIN_DISTINCT = 5
DEFAULT_CRITERIA = {"min_key_ratio": MIN_KEY_RATIO, "name_sim": NAME_SIM,
                    "min_overlap": MIN_OVERLAP, "min_distinct": MIN_DISTINCT}
STRENGTH_WEIGHT = {"strong": 1.0, "weak": 0.5}

_NOT_ALNUM = re.compile(r"[^a-z0-9]")
_SPLIT = re.compile(r"[/:#|]")
_INTEGER = re.compile(r"-?\d+")
_DECIMAL = re.compile(r"-?\d*\.\d+(e-?\d+)?|-?\d+e-?\d+|nan|inf")


def criteria(overrides=None):
    """The association criteria for a run: the defaults, with the user's values where given.
    Shares and the similarity score are kept within [0, 1]; min_distinct is a whole number >= 1."""
    c = dict(DEFAULT_CRITERIA)
    for k, v in (overrides or {}).items():
        if k not in c or v is None:
            continue
        c[k] = max(1, int(round(float(v)))) if k == "min_distinct" else min(1.0, max(0.0, float(v)))
    return c


def rules(used=None):
    """Sent to the UI and stored with each draft: the criteria used, the defaults, and the fixed settings."""
    return {**criteria(used), "defaults": dict(DEFAULT_CRITERIA),
            "sample_size": SAMPLE_SIZE, "target_sample": TARGET_SAMPLE,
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


def _estimate(distinct, sampled, records):
    """
    (uniqueness, coverage) of B.g from a sample: `distinct` values among `sampled` records,
    out of `records` records of B. When values are spread evenly, a sample of n records shows
    D * (1 - exp(-n / D)) of D distinct values; D is solved from that (between `distinct` and
    `records`). uniqueness = D / records; coverage = distinct / D, the share of B.g's values seen.
    """
    if not sampled or not distinct:
        return 0.0, 1.0
    if sampled >= records:                       # the whole entity was read: exact
        return min(1.0, distinct / max(records, 1)), 1.0
    seen = lambda d: d * (1 - math.exp(-sampled / d))
    lo, hi = float(distinct), float(records)
    if seen(hi) <= distinct:                     # no value repeats more than chance allows: a key
        lo = hi
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if seen(mid) < distinct else (lo, mid)
    d = (lo + hi) / 2
    return min(1.0, d / records), min(1.0, distinct / d)


def _pct(v):
    return f"{round(v * 100)}%"


def _columns(profiles):
    """Every property holding identifiers (text or whole numbers), as a comparable column."""
    cols = []
    for p in profiles:
        for field, info in p["properties"].items():
            values = info["_values"]
            if not values or values <= {"true", "false"} or any(_DECIMAL.fullmatch(v) for v in values):
                continue
            cols.append({
                "entity": p["name"], "field": field, "values": values,
                "examples": info["examples"], "distinct": len(values),
                "is_text": any(not _INTEGER.fullmatch(v) for v in values),
            })
    return cols


def _bare(name):
    """'Subject_ID' -> 'subjectid': lower case, letters and digits only."""
    return _NOT_ALNUM.sub("", (name or "").lower())


class _Names:
    """Name scores between columns (rule 1 a-b): embeddings from one similarity matrix,
    and the direct substring match."""

    def __init__(self, profiles, cols):
        texts = sorted({words(c["field"]) for c in cols})
        self.index = {t: i for i, t in enumerate(texts)}
        self.sim = similarity_matrix(texts)

    def score(self, s, t):
        """(best score, which rule) for A.f -> B.g."""
        f, g = s["field"], t["field"]
        options = [(float(self.sim[self.index[words(f)], self.index[words(g)]]), "similar_field_names")]
        bf, bg = _bare(f), _bare(g)
        if bf and bg and (bf in bg or bg in bf):
            options.append((1.0, "direct_match"))
        return max(options)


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


def find_relationships(profiles, db_name, allow_pair, log=print, crit=None):
    """
    Every associative relationship the rules support between entities A and B for
    which allow_pair(A, B) is true. `profiles` come from profiler.profile_tree;
    `crit` holds the association criteria (see criteria()).
    """
    c = criteria(crit)
    name_sim, min_overlap, min_key_ratio, min_distinct = (
        c["name_sim"], c["min_overlap"], c["min_key_ratio"], c["min_distinct"])
    entities = {p["name"]: p for p in profiles}
    cols = _columns(profiles)
    names = _Names(profiles, cols)
    shares = _shared_value_index(cols)
    log(f"Comparing {len(cols)} properties of {len(profiles)} entities (names: {model_label()})")
    log(f"Criteria: uniqueness >= {_pct(min_key_ratio)}, similarity >= {name_sim:.2f}, "
        f"inclusion >= {_pct(min_overlap)}, inclusion alone needs >= {min_distinct} distinct text values")

    targets = {}

    def target_of(t):
        """(values in B's sample, uniqueness, coverage) of B.g, read once."""
        key = (t["entity"], t["field"])
        if key not in targets:
            e = entities[t["entity"]]
            values, sampled = sample_values(db_name, e["base"], e["path"], t["field"])
            targets[key] = (values, *_estimate(len(values), sampled, max(e["count"], sampled, 1)))
        return targets[key]

    found = []
    for i, s in enumerate(cols):
        for j, t in enumerate(cols):
            if s["entity"] == t["entity"]:
                continue
            if not allow_pair(s["entity"], t["entity"]):
                continue
            score, _ = names.score(s, t)
            name_ok = score >= name_sim
            if not name_ok and j not in shares[i]:
                continue
            tv, uniq, coverage = target_of(t)
            if uniq < min_key_ratio:                     # check 1, uniqueness: B.g is not a key
                continue
            ov = min(1.0, overlap(s["values"], tv) / coverage)   # check 3, inclusion
            if name_ok and ov >= min_overlap:            # similarity and inclusion
                strength = "strong"
            elif name_ok and ov > 0:                     # similarity only
                strength = "weak"
            elif ov >= min_overlap and s["is_text"] and s["distinct"] >= min_distinct:   # inclusion only
                strength = "weak"
            else:
                continue
            found.append({
                "id": f"{s['entity']}|{s['field']}->{t['entity']}|{t['field']}",
                "kind": "associative",
                "source": s["entity"], "source_field": s["field"],
                "target": t["entity"], "target_field": t["field"],
                "strength": strength, "agent_strength": strength,
                "weight": STRENGTH_WEIGHT[strength], "active": True, "origin": "agent",
                # the three checks: uniqueness, similarity, inclusion
                "target_key_ratio": round(uniq, 3), "name_similarity": round(score, 3),
                "overlap": round(ov, 3), "examples": s["examples"],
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
    """(inclusion, uniqueness) of a relationship a user added, from samples. source / target: {base, path, count}."""
    sv, _ = sample_values(db_name, source["base"], source["path"], source_field, size=SAMPLE_SIZE)
    tv, sampled = sample_values(db_name, target["base"], target["path"], target_field)
    uniq, coverage = _estimate(len(tv), sampled, max(target.get("count") or 0, sampled, 1))
    return round(min(1.0, overlap(sv, tv) / coverage), 3), round(uniq, 3)
