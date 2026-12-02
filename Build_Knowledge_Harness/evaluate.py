"""
Evaluation of the inferred associations against ground truth, and the runtime of each step.
Read-only: steps 2-4 are re-run on what the user validated, and nothing is saved.

    python -m Build_Knowledge_Harness.evaluate [DB ...]          (default: the three demo databases)

Ground truth, restricted to the entities kept in steps 1-2 of each database:
  MIMIC_IV             FHIR typed references (13 resource types, Data_Download/download_from_MIMIC-IV.py):
                       a property `reference` whose values read "<Type>/<id>" references the collection
                       of resourceType <Type> that holds those ids. Derived from the data, not by hand.
  CMI_PB               the published CMI-PB relational model (https://www.cmi-pb.org/data): every assay
                       table references specimen.specimen_id, specimen references subject.subject_id,
                       pbmc_cell_frequency references cell_type, pbmc_gene_expression references gene.
  PhaseIII-IMpower150  one collection of nested documents: no association exists.
Containment needs no evaluation: it is read from the nesting of the documents.

A proposal A.f -> B.g matches a true reference when A, f, B and g are equal (either direction).
"""
import json
import re
import sys
import time

from .mongo import client
from .profiler import sample_values
from .pipeline import active_entities, infer_associations, infer_structure
from .registry import latest
from .relations import DEFAULT_CRITERIA, review_order

CMI_PB_TRUTH = [("specimen", "subject_id", "subject", "subject_id")] + [
    (t, "specimen_id", "specimen", "specimen_id")
    for t in ("pbmc_cell_frequency", "pbmc_gene_expression", "plasma_ab_titer",
              "plasma_cytokine_concentration_by_legendplex", "plasma_cytokine_concentration_by_olink",
              "t_cell_activation", "t_cell_polarization")] + [
    ("pbmc_cell_frequency", "cell_type_name", "cell_type", "cell_type_name"),
    ("pbmc_gene_expression", "versioned_ensembl_gene_id", "gene", "versioned_ensembl_gene_id"),
]
_TYPED = re.compile(r"^([A-Z][A-Za-z]+)/[^/]+$")


def _fhir_truth(db_name, kept):
    """(entity, 'reference', target collection, 'id') for every FHIR reference property, from the data:
    a property `reference` whose values read "<Type>/<id>" references the collection of resourceType
    <Type> that holds those ids (at least half of them; several collections may share a type, e.g.
    MimicEncounter and MimicEncounterICU)."""
    by_type, ids = {}, {}
    for name, e in kept.items():
        if e["kind"] == "base":
            doc = client[db_name][name].find_one({}, {"resourceType": 1})
            if doc and doc.get("resourceType"):
                by_type.setdefault(doc["resourceType"].lower(), []).append(name)
                ids[name] = {str(v).strip().lower() for v in client[db_name][name].distinct("id")}
    truth = []
    for name, e in kept.items():
        if not any(p["name"] == "reference" for p in e["properties"]):
            continue
        values, _ = sample_values(db_name, e["base"], e["path"], "reference", share=1.0)
        by_prefix = {}
        for v in values:
            if "/" in v:
                t, _, rest = v.rpartition("/")
                by_prefix.setdefault(t.split("/")[-1], set()).add(rest)
        for t, refs in by_prefix.items():
            for target in by_type.get(t, []):
                if len(refs & ids[target]) >= 0.5 * len(refs):
                    truth.append((name, "reference", target, "id"))
    return truth


def ground_truth(db_name, kept):
    if db_name.startswith("MIMIC_IV"):
        truth = _fhir_truth(db_name, kept)
    elif db_name == "CMI_PB":
        truth = CMI_PB_TRUTH
    else:
        truth = []
    return {t for t in truth if t[0] in kept and t[2] in kept}


def _key(e):
    a, b = (e["source"], e["source_field"]), (e["target"], e["target_field"])
    return tuple(sorted([a, b]))


def evaluate(db_name, criteria=None, log=lambda *_: None, fresh=False):
    """fresh=True: no human input at all; every non-empty collection, every proposed sub-entity and
    property (what FLEKHS proposes before any review). Otherwise steps 1-2 as the user validated them."""
    state = None if fresh else latest(db_name)
    if not fresh and (not state or not state.get("step2")):
        raise ValueError(f"{db_name}: validate steps 1 and 2 first, or use fresh=True")
    if fresh:
        bases = [n for n in sorted(client[db_name].list_collection_names())
                 if not n.startswith("system.") and client[db_name][n].estimated_document_count()]
    else:
        bases = [e["name"] for e in state["step1"]["entities"]]
    t0 = time.time()
    structure = infer_structure(db_name, bases, log=log)
    t_step2 = time.time() - t0
    validated = structure if fresh else state["step2"]   # the input of steps 3 and 4
    kept = active_entities(validated)
    times, proposals = {"step2": t_step2}, []
    for step in (3, 4):
        t0 = time.time()
        proposals += infer_associations(db_name, validated, step, log=log, criteria=criteria)["edges"]
        times[f"step{step}"] = time.time() - t0
    truth = ground_truth(db_name, kept)
    truth_keys = {tuple(sorted([(a, f), (b, g)])) for a, f, b, g in truth}
    found = {_key(e): e for e in proposals}
    tp = [k for k in found if k in truth_keys]
    fp = [k for k in found if k not in truth_keys]
    fn = [k for k in truth_keys if k not in found]
    p = len(tp) / len(found) if found else None
    r = len(tp) / len(truth_keys) if truth_keys else None
    f1 = 2 * p * r / (p + r) if p and r else None
    # human effort: reading the review queue from the top, how many proposals until every error is seen
    queue = review_order(list(found.values()), criteria)
    wrong = [i + 1 for i, e in enumerate(queue) if _key(e) not in truth_keys]
    n_sub = sum(e["kind"] != "base" for e in structure["entities"])
    n_props = sum(len(e["properties"]) for e in structure["entities"])
    return {
        "database": db_name, "collections": len(bases), "sub_entities": n_sub, "properties": n_props,
        "containments": n_sub, "proposed": len(found),
        "strong": sum(e["strength"] == "strong" for e in found.values()),
        "weak": sum(e["strength"] == "weak" for e in found.values()),
        "true": len(truth_keys), "tp": len(tp), "fp": len(fp), "fn": len(fn),
        "precision": p, "recall": r, "f1": f1,
        "strong_precision": (sum(1 for k, e in found.items() if e["strength"] == "strong" and k in truth_keys)
                             / max(1, sum(e["strength"] == "strong" for e in found.values()))),
        "review_positions_of_errors": wrong,
        "read_to_find_all_errors": max(wrong) if wrong else 0,
        "false_positives": [" ~ ".join(".".join(x) for x in k) for k in fp],
        "missed": [" ~ ".join(".".join(x) for x in k) for k in fn],
        "seconds": {k: round(v, 1) for k, v in times.items()},
        "criteria": criteria or DEFAULT_CRITERIA,
    }


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--fresh"]:
        for db in args[1:] or ["CMI_PB", "MIMIC_IV"]:
            print(json.dumps(evaluate(db, fresh=True), indent=1, default=str))
        sys.exit()
    dbs = args or ["CMI_PB", "MIMIC_IV", "PhaseIII-IMpower150"]
    results = [evaluate(db) for db in dbs]
    for r in results:
        print(json.dumps(r, indent=1, default=str))
