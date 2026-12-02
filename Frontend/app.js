// React, ReactDOM, htm and vis are loaded as globals by index.html.
const { useEffect, useMemo, useRef, useState } = React;
const { createRoot } = ReactDOM;
const html = htm.bind(React.createElement);

const api = async (path, opts = {}) => {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json();
};

// The four discovery steps; each one adds to the Relationship Pseudo-Graph (the conceptual model).
// Step 5 uses the validated knowledge base: explore the data through it, and export it.
const STEPS = [
  { n: 1, label: "Base Entities" },
  { n: 2, label: "Sub-entities & Containment" },
  { n: 3, label: "Base Associations" },
  { n: 4, label: "Sub-entity Associations" },
  { n: 5, label: "Explore" },
];

// Three kinds of relationship, one colour each (matrix cells, graph lines, badges):
//   containment  an entity physically holds its sub-entity (step 2)  orange, always strong
//   base         associative, base <-> base (step 3)                 blue
//   sub          associative, involving a sub-entity (step 4)        violet
const relKind = (e) => (e.kind === "containment" ? "containment" : e.step === 4 ? "sub" : "base");
const KIND_LABEL = { containment: "containment", base: "associative", sub: "associative" };
const KIND_PRIORITY = { containment: 3, sub: 2, base: 1 };
const KIND_ORDER = ["containment", "base", "sub"];
const KIND_NAME = { containment: "Containment (step 2)", base: "Between base entities (step 3)",
                    sub: "Involving sub-entities (step 4)" };
const COLORS = {
  containment: { agent: "#eb6834", human: "#eb6834" },
  base: { agent: "#2a78d6", human: "#8dbcf0" },
  sub: { agent: "#8e44ad", human: "#c9a0dc" },
};
const WEIGHT = { strong: 1, weak: 0.5 };
// Association criteria (thresholds of the three checks). The server's defaults replace these on load;
// the user can change them for each run of step 3 or 4 (Build_Knowledge_Harness/relations.py criteria()).
const DEFAULT_CRITERIA = { min_key_ratio: 0.3, name_sim: 0.75, min_overlap: 0.8, min_distinct: 5,
                           sample_share: 0.1, sample_max: 5000 };
const CRITERIA_KEYS = Object.keys(DEFAULT_CRITERIA);
const pickCriteria = (r) => Object.fromEntries(CRITERIA_KEYS.map((k) => [k, r?.[k] ?? DEFAULT_CRITERIA[k]]));
// edited by you: added by you, or its strength changed from what the agent inferred
const isEdited = (e) => e.kind !== "containment" && (e.origin === "human" || e.human_override
  || (e.agent_strength && e.agent_strength !== e.strength));
const SUB_KIND_TEXT = { object: "nested key-value pairs", array: "list of key-value objects", map: "map: its keys are data" };
const SUB_KIND_BADGE = { object: "object", array: "list", map: "map" };

const pct = (v) => (v === null || v === undefined ? "–" : `${Math.round(v * 100)}%`);
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
// entity names are shown in capitals (MIMICPATIENT.IDENTIFIER); property names keep their case
const disp = (name) => (name || "").toUpperCase();
const lastPart = (name) => name.split(".").pop();
const isWithin = (a, b) => a === b || a.startsWith(`${b}.`);
// which pairs of entities each step relates (same rule as Build_Knowledge_Harness/pipeline.py)
const PAIR_RULE = {
  3: (a, b) => !a.includes(".") && !b.includes("."),
  4: (a, b) => (a.includes(".") || b.includes(".")) && !isWithin(a, b) && !isWithin(b, a),
};

function edgeStatus(e) {
  if (e.kind === "containment") return "Containment (automatic, always strong)";
  if (e.readonly) return `${cap(e.strength)} · validated in step ${e.step}`;
  if (e.origin === "human") return e.active ? `Added by you (${e.strength})` : "Removed by you";
  if (!e.active) return "Switched off by you";
  if (e.agent_strength && e.agent_strength !== e.strength) return `Changed to ${e.strength} by you`;
  return `${cap(e.strength)} (inferred)`;
}
const fieldLabel = (e) => (e.kind === "containment" ? `holds ${e.source_field}`
  : e.source_field === e.target_field ? e.source_field : `${e.source_field} → ${e.target_field}`);

// Working copy of a step's stored relationships, with the edits not validated yet.
function useEdgeSet(savedEdges, step) {
  const [edges, setEdges] = useState([]);
  useEffect(() => setEdges((savedEdges || []).map((e) => ({ ...e }))), [savedEdges]);
  const saved = useMemo(() => new Map((savedEdges || []).map((e) => [e.id, e])), [savedEdges]);
  const pendingIds = useMemo(() => new Set(edges.filter((e) => {
    const s = saved.get(e.id);
    return !s || s.active !== e.active || s.strength !== e.strength;
  }).map((e) => e.id)), [edges, saved]);
  // level: "strong" | "weak" | "off"
  const setLevel = (id, level) => setEdges((es) => es.map((e) => (e.id !== id ? e
    : level === "off" ? { ...e, active: false } : { ...e, active: true, strength: level })));
  const add = (source, sourceField, target, targetField, strength) => {
    const id = `${source}|${sourceField}->${target}|${targetField}`;
    setEdges((es) => (es.some((e) => e.id === id)
      ? es.map((e) => (e.id === id ? { ...e, active: true, strength } : e))
      : [...es, { id, kind: "associative", step, source, source_field: sourceField, target,
                  target_field: targetField, active: true, strength, origin: "human",
                  agent_strength: null, overlap: null, target_key_ratio: null, name_similarity: null }]));
  };
  return { edges, pendingIds, setLevel, add };
}

// Step 2: the entities kept (an entity is dropped with any dropped ancestor), each with the
// properties kept. Same rule as pipeline.active_entities.
function keptEntities(entities) {
  const kept = new Map();
  for (const e of entities || []) {
    if (e.active !== false && (!e.parent || kept.has(e.parent))) {
      kept.set(e.name, { ...e, properties: e.properties.filter((p) => p.active !== false) });
    }
  }
  return kept;
}
const containmentEdges = (kept) => [...kept.values()].filter((e) => e.parent).map((e) => ({
  id: `${e.parent}=>${e.name}`, kind: "containment", step: 2, source: e.parent, target: e.name,
  source_field: lastPart(e.name), target_field: "", strength: "strong", active: true, readonly: true,
  origin: "structure",
}));
// number of entities / properties whose "kept" flag differs between two step 2 lists
function structureChanges(saved, working) {
  const before = new Map((saved || []).map((e) => [e.name, e]));
  let n = 0;
  for (const e of working || []) {
    const s = before.get(e.name);
    if (!s) continue;
    if ((s.active !== false) !== (e.active !== false)) n++;
    e.properties.forEach((p, i) => { if ((s.properties[i]?.active !== false) !== (p.active !== false)) n++; });
  }
  return n;
}
const clone = (x) => JSON.parse(JSON.stringify(x));

// ---------------------------------------------------------------------------

function App() {
  const [dbs, setDbs] = useState(null);                // null while loading
  const [dbError, setDbError] = useState(null);
  const [db, setDb] = useState("");
  const [collections, setCollections] = useState([]);  // every collection in the database
  const [entities, setEntities] = useState([]);        // step 1 working list
  const [state, setState] = useState(null);            // KB_<db>.Inference_State
  const [structure, setStructure] = useState([]);      // step 2 working copy
  const [slide, setSlide] = useState(1);
  const [slideDir, setSlideDir] = useState(1);
  const [job, setJob] = useState(null);                // {id, step, status, log, error}
  const [editor, setEditor] = useState(null);          // {step, source, target}
  const [expanded, setExpanded] = useState(false);
  const [highlight, setHighlight] = useState(null);    // step 5: entities on the explored path
  // width of the graph column in px, set by dragging the splitter (null = default proportions); remembered
  const [graphWidth, setGraphWidthState] = useState(() => Number(localStorage.getItem("flekh.graphWidth")) || null);
  const setGraphWidth = (w) => {
    setGraphWidthState(w);
    if (w) localStorage.setItem("flekh.graphWidth", String(w)); else localStorage.removeItem("flekh.graphWidth");
  };
  const splitRef = useRef(null);
  const startResize = (ev) => {
    const box = splitRef.current?.getBoundingClientRect();
    if (!box) return;
    ev.preventDefault();
    document.body.classList.add("resizing");
    const move = (e) => {    // keep at least 360px for each side
      const w = Math.round(box.right - e.clientX - 6);
      setGraphWidthState(Math.max(320, Math.min(w, box.width - 360 - 12)));
    };
    const up = (e) => {
      move(e);
      document.body.classList.remove("resizing");
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      setGraphWidth(Math.max(320, Math.min(Math.round(box.right - e.clientX - 6), box.width - 372)));
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };
  // "steps" (steps 1-4) | "model" (the validated conceptual model, full window); #model in the URL
  const [page, setPageState] = useState(location.hash === "#model" ? "model" : "steps");
  const setPage = (p) => {
    setPageState(p);
    if ((location.hash === "#model") !== (p === "model")) history.pushState(null, "", p === "model" ? "#model" : location.pathname + location.search);
    window.scrollTo(0, 0);
  };
  useEffect(() => {
    const onPop = () => setPageState(location.hash === "#model" ? "model" : "steps");
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  // association criteria: the defaults (from the server), the user's choice per step (null = as in the draft),
  // and the criteria last sent to the server per step (to tell when a draft did not use them)
  const [defaultRules, setDefaultRules] = useState(null);
  const defaults = useMemo(() => pickCriteria(defaultRules?.defaults || defaultRules), [defaultRules]);
  const [criteria, setCriteria] = useState({ 3: null, 4: null });
  const [requested, setRequested] = useState({ 3: null, 4: null });
  useEffect(() => { api("/api/rules").then(setDefaultRules).catch(() => {}); }, []);
  // the criteria a step's draft was inferred with (step 4 starts from step 3's choice)
  const usedCriteria = (n) => {
    const r = state?.[`step${n}`]?.rules || (n === 4 ? state?.step3?.rules : null);
    return r ? pickCriteria(r) : defaults;
  };
  const currentCriteria = (n) => criteria[n] || usedCriteria(n);
  THRESHOLDS[3] = pickCriteria(state?.step3?.rules);   // what the agent actually used, per step
  THRESHOLDS[4] = pickCriteria(state?.step4?.rules);
  const step3 = useEdgeSet(state?.step3?.edges, 3);
  const step4 = useEdgeSet(state?.step4?.edges, 4);
  useEffect(() => setStructure(clone(state?.step2?.entities || [])), [state?.step2]);

  useEffect(() => {
    api("/api/databases").then(setDbs).catch((e) => { setDbs([]); setDbError(e.message); });
    const preset = new URLSearchParams(location.search).get("db");   // e.g. /?db=CMIPD
    if (preset) selectDb(preset, true);
  }, []);

  const validatedIn = (s, n) => [1, 2, 3, 4].slice(0, n).every((k) => s?.[`step${k}`]?.source === "human");

  const selectDb = async (name, keepPage = false) => {
    setDb(name); setJob(null); setState(null); setSlideDir(1); setExpanded(false);
    setCriteria({ 3: null, 4: null }); setRequested({ 3: null, 4: null });
    if (!keepPage) setPage("steps");
    if (!name) return;
    const [cols, s] = await Promise.all([api(`/api/databases/${name}/entities`), api(`/api/state/${name}`)]);
    setCollections(cols);
    setState(s);
    const countOf = (n) => cols.find((c) => c.name === n)?.count ?? null;
    setEntities(s?.step1 ? s.step1.entities.map((e) => ({ name: e.name, count: e.count ?? countOf(e.name) }))
                         : cols.filter((c) => c.count > 0));
    setSlide([1, 2, 3, 4].find((n) => !validatedIn(s, n)) || 4);   // first step still to validate
  };

  const startInference = async (step) => {
    const sent = step >= 3 ? { ...currentCriteria(step) } : null;
    const body = { db_name: db, step, ...(sent ? { criteria: sent } : {}) };
    if (sent) {   // keep the user's values on screen; the new draft should carry the same ones
      setCriteria((c) => ({ ...c, [step]: sent }));
      setRequested((r) => ({ ...r, [step]: sent }));
    }
    const { job_id } = await api("/api/infer", { method: "POST", body });
    setJob({ id: job_id, step, status: "running", log: [] });
  };
  useEffect(() => {
    if (!job || job.status !== "running") return;
    const t = setInterval(async () => {
      const j = await api(`/api/jobs/${job.id}`);
      setJob({ id: job.id, ...j });
      if (j.status === "done") setState(await api(`/api/state/${db}`));
    }, 1000);
    return () => clearInterval(t);
  }, [job?.id, job?.status]);
  const running = job?.status === "running";
  const rerun = (step, pending) => {
    if (pending && !confirm(`Re-running inference discards your ${pending} unsaved change${pending > 1 ? "s" : ""}. Continue?`)) return;
    startInference(step);
  };

  // ---- validation, one call per step; each returns the new state
  const save = async (path, body) => setState(await api(path, { method: "POST", body: { db_name: db, ...body } }));
  const saveStep1 = () => save("/api/step1", { entities });
  const saveStep2 = () => save("/api/step2", { entities: structure });
  const saveStep3 = () => save("/api/relationships/3", { edges: step3.edges });
  const saveStep4 = () => save("/api/relationships/4", { edges: step4.edges });

  // ---- what is pending / validated / unlocked
  const savedNames = (state?.step1?.entities || []).map((e) => e.name).join("|");
  const pending = {
    1: entities.map((e) => e.name).join("|") !== savedNames ? 1 : 0,
    2: structureChanges(state?.step2?.entities, structure),
    3: step3.pendingIds.size,
    4: step4.pendingIds.size,
  };
  const done = Object.fromEntries([1, 2, 3, 4].map((n) => [n, validatedIn(state, n) && !pending[n]]));
  const allDone = done[1] && done[2] && done[3] && done[4];
  done[5] = allDone;                                   // step 5 has nothing to validate
  const unlocked = Object.fromEntries([1, 2, 3, 4, 5].map((n) => [n, [1, 2, 3, 4].slice(0, n - 1).every((k) => done[k])]));
  const goTo = (n) => {
    if (!unlocked[n] || n === slide) return;
    setSlideDir(n > slide ? 1 : -1);
    setSlide(n);
    window.scrollTo({ top: 0 });
  };
  useEffect(() => {    // the open step got locked (e.g. step 1 changed): go back to the last open one
    if (db && !unlocked[slide]) { setSlideDir(-1); setSlide([5, 4, 3, 2, 1].find((n) => unlocked[n])); }
  }, [db, unlocked[slide]]);

  // ---- entities and relationships shown by the matrices and the graph
  const kept = useMemo(() => keptEntities(structure), [structure]);
  const allNodes = useMemo(() => [...kept.values()], [kept]);
  const baseNodes = useMemo(() => allNodes.filter((n) => n.kind === "base"), [allNodes]);
  const containment = useMemo(() => containmentEdges(kept), [kept]);
  // step 2 matrix: only the entities and sub-entities that take part in a containment
  const containmentNodes = useMemo(() => {
    const inUse = new Set(containment.flatMap((e) => [e.source, e.target]));
    return allNodes.filter((n) => inUse.has(n.name));
  }, [containment, allNodes]);
  const step3ReadOnly = useMemo(() => step3.edges.map((e) => ({ ...e, readonly: true })), [step3.edges]);
  const step4Shown = useMemo(() => [...containment, ...step3ReadOnly, ...step4.edges], [containment, step3ReadOnly, step4.edges]);

  // the graph grows with the steps: what the open step (or the conceptual model page: all of it) has reached.
  // Memoized, so it is only laid out again when its content changes.
  const graphStep = page === "model" && allDone ? 4 : Math.min(slide, 4);
  const hasStep2 = !!state?.step2;
  const shownGraph = useMemo(() => {
    if (graphStep < 2 || !hasStep2) {
      return { nodes: entities.map((e) => ({ name: e.name, base: e.name, kind: "base", depth: 0, count: e.count })), edges: [] };
    }
    const edges = [...containment, ...(graphStep >= 3 ? step3.edges : []), ...(graphStep >= 4 ? step4.edges : [])];
    return { nodes: allNodes, edges: edges.filter((e) => kept.has(e.source) && kept.has(e.target)) };
  }, [graphStep, hasStep2, entities, allNodes, kept, containment, step3.edges, step4.edges]);

  // what the final Pseudo-Graph holds (shown once all four steps are validated)
  const finalStats = useMemo(() => {
    const rels = [...containment, ...step3.edges, ...step4.edges]
      .filter((e) => e.active && kept.has(e.source) && kept.has(e.target));
    return { entities: allNodes.length, bases: baseNodes.length, subs: allNodes.length - baseNodes.length,
             containment: rels.filter((e) => e.kind === "containment").length,
             associative: rels.filter((e) => e.kind !== "containment").length, rels: rels.length };
  }, [containment, step3.edges, step4.edges, kept, allNodes, baseNodes]);

  // what the user keeps (selected) and drops (deselected) on each step page, live as they edit
  const selection = useMemo(() => {
    const bases = structure.filter((e) => e.depth === 0).length;
    const subsAll = structure.length - bases;
    const subsKept = [...kept.values()].filter((e) => e.depth > 0).length;
    const propsAll = structure.reduce((n, e) => n + e.properties.length, 0);
    const propsKept = [...kept.values()].reduce((n, e) => n + e.properties.length, 0);
    const assoc = (edges) => { const on = edges.filter((e) => e.active).length; return [on, edges.length - on]; };
    const available = collections.filter((c) => c.count > 0);
    return {
      1: [["Base entities", entities.length, available.filter((c) => !entities.some((e) => e.name === c.name)).length]],
      2: [["Sub-entities", subsKept, subsAll - subsKept], ["Properties", propsKept, propsAll - propsKept]],
      3: [["Base associations", ...assoc(step3.edges)]],
      4: [["Sub associations", ...assoc(step4.edges)]],
    };
  }, [structure, kept, entities, collections, step3.edges, step4.edges]);

  useEffect(() => {
    if (!expanded) return;
    const onKey = (e) => { if (e.key === "Escape") setExpanded(false); };
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", onKey);
    return () => { document.body.style.overflow = ""; window.removeEventListener("keydown", onKey); };
  }, [expanded]);

  // ---- the relationship editor (a matrix cell)
  const editorEdges = editor?.step === 3 ? step3.edges : step4Shown;
  const editorSet = editor?.step === 3 ? step3 : step4;

  // the association criteria panel of step 3 or 4
  const criteriaCard = (n) => html`
    <${CriteriaCard} value=${currentCriteria(n)} used=${state?.[`step${n}`] ? usedCriteria(n) : null}
      requested=${requested[n]} defaults=${defaults} running=${running} hasDraft=${!!state?.[`step${n}`]}
      onChange=${(v) => setCriteria((c) => ({ ...c, [n]: v }))}
      onReset=${() => setCriteria((c) => ({ ...c, [n]: { ...defaults } }))}
      onApply=${() => rerun(n, pending[n])} />`;

  const goHome = () => {
    selectDb("");
    if (location.search) history.replaceState(null, "", location.pathname);
  };

  return html`
    ${db && html`<header>
      <${Brand} onHome=${goHome} />
      <div style=${{ flex: 1 }}></div>
      <div className="row header-db"><span>Database</span>
        <select className="db-select" value=${db} onChange=${(e) => selectDb(e.target.value)}>
          ${(dbs || [db]).map((d) => html`<option key=${d} value=${d}>${d}</option>`)}
        </select></div>
    </header>`}

    ${!db ? html`
      <${Landing} dbs=${dbs} error=${dbError} onSelect=${selectDb} />` : page === "model" && allDone ? html`
      <${ExpandedGraph} db=${db} nodes=${shownGraph.nodes} edges=${shownGraph.edges}
        title=${"Final Pseudo-Graph"} stage=${`Validated in steps 1 to 4 · ${finalStats.entities} entities · ${finalStats.rels} relationships`}
        onMinimize=${() => setPage("steps")} minimizeLabel=${"Back to the steps"} />` : html`
      <div className="layout">
        <div className="page-head steps-head">
          <nav className="stepper">
            ${STEPS.map((s, i) => html`
              ${i > 0 && html`<span key=${`c${s.n}`} className=${`stepper-line ${unlocked[s.n] ? "on" : ""}`}></span>`}
              <button key=${s.n} className=${`stepper-item ${slide === s.n ? "current" : ""} ${done[s.n] ? "done" : ""}`}
                disabled=${!unlocked[s.n]} onClick=${() => goTo(s.n)}
                title=${unlocked[s.n] ? `Step ${s.n}: ${s.label}` : `Validate step ${s.n - 1} first`}>
                <span className="stepper-num">${done[s.n] ? "✓" : s.n}</span>
                <span className="stepper-label">${s.label}</span>
              </button>`)}
          </nav>
        </div>

        <div className="with-graph" ref=${splitRef}
             style=${graphWidth ? { gridTemplateColumns: `minmax(0, 1fr) 12px ${graphWidth}px` } : null}>
          <div className="steps-col">
            <div key=${slide} className=${`slide ${slideDir > 0 ? "from-right" : "from-left"}`}>
              ${slide === 1 && html`
                <${Step} n="1" title="Identifying base entities." subtitle="Every collection is a base entity. Validate to proceed." done=${done[1]}>
                  <${SelectionSummary} rows=${selection[1]} />
                  <${EntitiesCard} entities=${entities} collections=${collections} valid=${done[1]}
                    onChange=${setEntities} onValidate=${saveStep1}
                    onReset=${() => setEntities(state?.step1?.entities || collections.filter((c) => c.count > 0))} />
                </${Step}>`}

              ${slide === 2 && html`
                <${Step} n="2" title="Identifying sub-entities, properties and containment relationships."
                    subtitle="Validate to proceed." done=${done[2]}>
                  <${InferCard} has=${!!state?.step2} job=${job} step=${2}
                    label="Infer sub-entities, properties and containment" onInfer=${startInference} />
                  ${state?.step2 && structure.length > 0 && html`
                    <${SelectionSummary} rows=${selection[2]} />
                    <${StructureRulesCard} />
                    <${StructureTree} entities=${structure} setEntities=${setStructure} />
                    ${containmentNodes.length ? html`
                      <${RelationshipsView} title="Containment adjacency matrix" nodes=${containmentNodes} edges=${containment}
                        listEdges=${containment} />` : html`
                      <div className="card small muted">No containment: none of the kept entities has a sub-entity.</div>`}
                    <${ReviewBar} pending=${pending[2]} validated=${validatedIn(state, 2)} running=${running}
                      onSave=${saveStep2} onRerun=${() => rerun(2, pending[2])} />`}
                </${Step}>`}

              ${slide === 3 && html`
                <${Step} n="3" title="Identifying associative relationships between base entities."
                    subtitle="Set the association criteria, infer, review, then validate to proceed." done=${done[3]}>
                  <${AssociativeRulesCard} step=${3} rules=${state?.step3?.rules || defaultRules} />
                  ${criteriaCard(3)}
                  <${InferCard} has=${!!state?.step3} job=${job} step=${3}
                    label="Infer associative relationships between base entities" onInfer=${startInference} />
                  ${state?.step3 && structure.length > 0 && html`
                    <${SelectionSummary} rows=${selection[3]} />
                    <${ReviewQueue} edges=${step3.edges} pendingIds=${step3.pendingIds} onSetLevel=${step3.setLevel} />
                    ${baseNodes.length < 2 ? html`
                      <div className="card small muted">There is only one base entity, so there is nothing to relate in this step.</div>` : html`
                      <${RelationshipsView} title="Adjacency matrix: base entities" nodes=${baseNodes} edges=${step3.edges}
                        listEdges=${step3.edges} editableStep=${3} pendingIds=${step3.pendingIds}
                        onSetLevel=${step3.setLevel} onCellClick=${(source, target) => setEditor({ step: 3, source, target })} />`}
                    <${ReviewBar} pending=${pending[3]} validated=${validatedIn(state, 3)} running=${running}
                      onSave=${saveStep3} onRerun=${() => rerun(3, pending[3])} />`}
                </${Step}>`}

              ${slide === 4 && html`
                <${Step} n="4" title="Identifying associative relationships involving sub-entities."
                    subtitle="Validate to finish." done=${done[4]}>
                  <${AssociativeRulesCard} step=${4} rules=${state?.step4?.rules || defaultRules} />
                  ${criteriaCard(4)}
                  <${InferCard} has=${!!state?.step4} job=${job} step=${4}
                    label="Infer associative relationships involving sub-entities" onInfer=${startInference} />
                  ${state?.step4 && structure.length > 0 && html`
                    <${SelectionSummary} rows=${selection[4]} />
                    <${ReviewQueue} edges=${step4.edges} pendingIds=${step4.pendingIds} onSetLevel=${step4.setLevel} />
                    ${allNodes.length === baseNodes.length ? html`
                      <div className="card small muted">No sub-entities were kept in step 2, so there is nothing to relate in this step.</div>` : html`
                      <${RelationshipsView} title="Adjacency matrix: all entities" nodes=${allNodes} edges=${step4Shown}
                        listEdges=${step4.edges} editableStep=${4} pendingIds=${step4.pendingIds}
                        onSetLevel=${step4.setLevel} onCellClick=${(source, target) => setEditor({ step: 4, source, target })} />`}
                    <${ReviewBar} pending=${pending[4]} validated=${validatedIn(state, 4)} running=${running}
                      onSave=${saveStep4} onRerun=${() => rerun(4, pending[4])} />`}
                </${Step}>`}

              ${slide === 4 && allDone && html`
                <${FinishCard} db=${db} stats=${finalStats} onShow=${() => setPage("model")} />`}

              ${slide === 5 && html`
                <${Step} n="5" title="Using the knowledge base."
                    subtitle="Name the attributes you need in plain words. FLEKHS finds them in the validated pseudo-graph, connects them and extracts the data, without an LLM." done=${false}>
                  <${ExploreCard} db=${db} onPath=${setHighlight} />
                </${Step}>`}

              <div className="slide-nav">
                ${slide > 1 && html`
                  <button className="nav-back" onClick=${() => goTo(slide - 1)}>Previous</button>`}
                <div style=${{ flex: 1 }}></div>
                ${slide < 5 && !done[slide] && html`<span className="small muted">Validate step ${slide} to continue.</span>`}
                ${slide < 5 && html`
                  <button className="primary agent-btn" disabled=${!done[slide]} onClick=${() => goTo(slide + 1)}
                    title=${slide === 4 ? "Explore the data through the validated knowledge base" : ""}>
                    ${slide === 4 ? "Explore" : "Next"}</button>`}
              </div>
            </div>
          </div>

          <div className="splitter" onPointerDown=${startResize} onDoubleClick=${() => setGraphWidth(null)}
               title="Drag to resize the two sections · double-click to reset" role="separator"
               aria-orientation="vertical"></div>

          <aside className="graph-col">
            ${shownGraph.nodes.length ? html`
              <${GraphCard} title="Relationship Pseudo-Graph" nodes=${shownGraph.nodes} edges=${shownGraph.edges}
                highlight=${slide === 5 ? highlight : null} onExpand=${() => setExpanded(true)} />` : html`
              <div className="card muted small graph-placeholder">Select at least one entity in step 1. The Relationship
                Pseudo-Graph shows your entities here and grows with every step.</div>`}
          </aside>
        </div>
      </div>`}

    ${expanded && db && html`<${ExpandedGraph} db=${db} nodes=${shownGraph.nodes} edges=${shownGraph.edges}
        stage=${`Step ${slide} of 5 · ${STEPS[slide - 1].label}`}
        onMinimize=${() => setExpanded(false)} />`}

    ${editor && html`<${PairEditor} ...${editor} edges=${editorEdges} pendingIds=${editorSet.pendingIds}
        fieldsOf=${(name) => (kept.get(name)?.properties || []).map((p) => p.name)}
        onSetLevel=${editorSet.setLevel} onAdd=${editorSet.add} onClose=${() => setEditor(null)} />`}
  `;
}

// ---------------------------------------------------------------------------

function Step({ n, title, subtitle, done, children }) {
  return html`
    <section className="step">
      <div className="step-header">
        <div className="step-num">${n}</div>
        <div>
          <div className="step-head">
            <h2 className="step-title">${title}</h2>
            ${done && html`<span className="step-done">✓ Validated</span>`}
          </div>
          <p className="step-sub">${subtitle}</p>
        </div>
      </div>
      <div className="step-body">${children}</div>
    </section>`;
}

// After step 4 is validated: what was built, and the way to the final Pseudo-Graph.
function FinishCard({ db, stats, onShow }) {
  const items = [
    [stats.bases, "base entities"], [stats.subs, "sub-entities"],
    [stats.containment, "containment links"], [stats.associative, "associative links"],
  ];
  return html`
    <div className="finish-card">
      <div className="finish-text">
        <div className="finish-kicker">All four steps validated</div>
        <h2>The knowledge base for <span>${db}</span> is ready</h2>
        <div className="finish-stats">
          ${items.map(([n, label]) => html`<div key=${label}><b>${n.toLocaleString()}</b><span>${label}</span></div>`)}
        </div>
      </div>
      <div className="finish-actions">
        <button className="finish-btn" onClick=${onShow}>Show final Pseudo-Graph →</button>
        <a className="finish-dl" href=${`/api/export/${encodeURIComponent(db)}?format=csv`} download
          title="Adjacency matrix of the pseudo-graph: weight of the strongest relationship from each row entity to each column entity">↓ Adjacency matrix</a>
        <a className="finish-dl" href=${`/api/export/${encodeURIComponent(db)}?format=json`} download
          title="Pseudo-graph as an adjacency list (JSON), with the evidence of every relationship and the provenance of every decision">↓ Adjacency list</a>
        <a className="finish-dl" href=${`/api/export/${encodeURIComponent(db)}?format=md`} download
          title="Every entity, its properties and its relationships, in plain text (Markdown)">↓ Data dictionary</a>
      </div>
    </div>`;
}

// ---- step 5: using the validated knowledge base ------------------------------------

const cellText = (v) => (v === null || v === undefined ? "" : typeof v === "object" ? JSON.stringify(v) : String(v));

// Attributes (what to retrieve) and conditions (how to filter), in plain words. FLEKHS matches them
// to the pseudo-graph, connects them through the validated relationships, compiles a read-only
// MongoDB pipeline and shows the rows.
function ExploreCard({ db, onPath }) {
  const [terms, setTerms] = useState("");
  const [filters, setFilters] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [res, setRes] = useState(null);
  useEffect(() => { setTerms(""); setFilters(""); setRes(null); onPath(null); }, [db]);
  const body = (extra = {}) => ({ db_name: db, terms: terms.split(/[,;\n]/).map((t) => t.trim()).filter(Boolean),
    filters: filters.split("\n").map((t) => t.trim()).filter(Boolean), ...extra });
  const run = async () => {
    setBusy(true); setError(null);
    try {
      const r = await api("/api/explore", { method: "POST", body: body() });
      setRes(r);
      const ents = new Set([r.tree?.root, ...(r.tree?.edges || []).flatMap((e) => [e.source, e.target]),
                            ...r.matches.filter((m) => m.matched).map((m) => m.entity)].filter(Boolean));
      onPath([...ents]);
    } catch (e) { setError(e.message.replace(/^\d+ /, "")); setRes(null); onPath(null); }
    setBusy(false);
  };
  // The download reads every document, without a time limit, as a background job on the server.
  const [saving, setSaving] = useState(false);
  const downloadJson = async () => {
    setSaving(true); setError(null);
    try {
      const { job_id } = await api("/api/explore/download", { method: "POST", body: body() });
      for (;;) {
        await new Promise((ok) => setTimeout(ok, 1000));
        const j = await api(`/api/jobs/${job_id}`);
        if (j.status === "failed") throw new Error(j.error || "The download failed");
        if (j.status === "done") break;
      }
      const a = document.createElement("a");
      a.href = `/api/explore/download/${job_id}?name=${encodeURIComponent(db)}`;
      a.download = `${db}_explore.json`;
      a.click();
    } catch (e) { setError(e.message.replace(/^\d+ /, "")); }
    setSaving(false);
  };
  const joins = (res?.tree?.edges || []).filter((e) => e.type !== "containment");
  return html`
    <div className="card explore">
      <div className="card-head"><h2>Explore through the knowledge base</h2>
        <span className="muted small">read-only · no LLM</span></div>
      <label className="explore-label"><b>1. Attributes</b> · what to retrieve</label>
      <input type="text" className="explore-input" value=${terms} onInput=${(e) => setTerms(e.target.value)}
        placeholder="Example: patient age, diagnosis, visit date"
        onKeyDown=${(e) => { if (e.key === "Enter") run(); }} />
      <p className="explore-help">Plain words, comma-separated. Each is matched semantically to an entity, a sub-entity or a property.</p>
      <label className="explore-label"><b>2. Conditions</b> · how to filter the rows (optional, one per line)</label>
      <textarea className="explore-filters" rows=${Math.max(2, filters.split("\n").length)} value=${filters}
        onInput=${(e) => setFilters(e.target.value)} placeholder=${"Example: patient age > 60"}></textarea>
      <p className="explore-help">Write one condition per line. Compare an attribute with a value (<code>patient age ${">"} 60</code>) or with another attribute (<code>patient weight ${">"} patient height</code>), using =, !=, ${">"}, ${">="}, ${"<"}, ${"<="}.</p>
      <div className="row" style=${{ marginTop: 8 }}>
        <button className="primary" disabled=${busy || !terms.trim() && !filters.trim()} onClick=${run}>${busy ? "Running…" : "Find and extract"}</button>
        ${res?.rows?.length > 0 && html`<button onClick=${downloadJson} disabled=${saving}
          title="Every row, from every document, as JSON with the matches, the join path and the pipeline used">${saving ? "Preparing JSON…" : "Download JSON"}</button>`}
        ${error && html`<span className="small criteria-warn">${error}</span>`}
      </div>
      ${res && html`
        <div className="explore-section">
          <h3>1 · Matched in the pseudo-graph</h3>
          <table className="explore-matches"><tbody>
            ${res.matches.map((m) => html`<tr key=${m.term} className=${m.matched ? "" : "unmatched"}>
              <td><b>${m.term}</b></td><td>→</td>
              <td>${m.matched ? html`<code>${disp(m.entity)}</code>${m.property && html` · <code>${m.property}</code>`}` : "no match"}</td>
              <td className="muted small">${m.how === "name" ? "by name" : `semantic ${m.score.toFixed(2)}`}${m.condition ? " · from a condition" : ""}</td></tr>`)}
          </tbody></table>
          ${res.filters.length > 0 && html`<p className="small" style=${{ margin: "8px 0 0" }}>Conditions:
            ${res.filters.map((c, i) => html`<span key=${i} className="explore-cond"><code>${c.left}</code> ${c.op}
              ${c.right_is_column ? html`<code>${c.right}</code>` : html`<b>${JSON.stringify(c.right)}</b>`}</span>`)}</p>`}
        </div>
        <div className="explore-section">
          <h3>2 · Connected through validated relationships</h3>
          ${!res.tree ? html`<p className="small criteria-warn">${res.message || "Nothing to connect."}</p>` : html`
            <p className="small">From <code>${disp(res.tree.root)}</code>${joins.length ? ":" : ", all inside the same documents (containment only)."}</p>
            ${joins.length > 0 && html`<ul className="explore-joins">${joins.map((e) => html`<li key=${e.source + e.target}>
              <code>${disp(e.source)}.${e.source_field}</code> → <code>${disp(e.target)}.${e.target_field}</code>
              <span className="muted"> · ${e.weight === 1 ? "strong" : "weak"}</span></li>`)}</ul>`}
            <details className="explore-pipeline"><summary>MongoDB pipeline (${res.pipeline.length} stages on <code>${res.collection}</code>)</summary>
              <pre>${JSON.stringify(res.pipeline, null, 1)}</pre></details>`}
        </div>
        ${res.tree && html`<div className="explore-section">
          <h3>3 · Result</h3>
          <p className="small"><b>${res.n_rows.toLocaleString()}</b> rows${res.filters.length ? " meet the conditions" : ""}${" "}
            (${res.n_complete.toLocaleString()} with every value), from ${res.scanned === res.total
              ? `all ${res.total.toLocaleString()}` : `the first ${res.scanned.toLocaleString()} of ${res.total.toLocaleString()}`} documents of <code>${res.collection}</code>.
            ${res.rows.length < res.n_rows && html`<span className="muted"> Showing ${res.rows.length}.</span>`}</p>
          ${res.note && html`<p className="small criteria-warn">${res.note}</p>`}
          <div className="explore-table"><table className="rel-list"><thead><tr>${res.columns.map((c) => html`<th key=${c}>${c}</th>`)}</tr></thead>
            <tbody>${res.rows.map((r, i) => html`<tr key=${i}>${res.columns.map((c) => html`<td key=${c}>${cellText(r[c])}</td>`)}</tr>`)}</tbody></table></div>
        </div>`}`}
    </div>`;
}

// How many items of each kind the step keeps (selected) and drops (deselected).
function SelectionSummary({ rows }) {
  return html`
    <div className="card sel-summary">
      ${rows.map(([label, on, off]) => html`
        <div key=${label} className="sel-item">
          <span className="sel-label">${label}</span>
          <span className="sel-on" title="Selected: kept in the knowledge base"><b>${on.toLocaleString()}</b> selected</span>
          <span className=${`sel-off ${off ? "" : "none"}`} title="Deselected: left out of the knowledge base"><b>${off.toLocaleString()}</b> deselected</span>
        </div>`)}
    </div>`;
}

function EntitiesCard({ entities, collections, valid, onChange, onValidate, onReset }) {
  const [adding, setAdding] = useState(false);
  const [name, setName] = useState("");
  const available = collections.filter((c) => !entities.some((e) => e.name === c.name));
  const submit = () => {
    const n = name.trim();
    const col = collections.find((c) => c.name === n);
    if (n && !entities.some((e) => e.name === n)) onChange([...entities, { name: n, count: col ? col.count : null }]);
    setName(""); setAdding(false);
  };
  return html`
    <div className="card">
      <h2>Base entities (${entities.length})</h2>
      <div className="entity-list">
        ${entities.map((e) => html`
          <span key=${e.name} className="entity">
            ${disp(e.name)}<span className="muted">${e.count == null ? " · new" : ` · ${e.count.toLocaleString()}`}</span>
            <button className="entity-x" title=${`Remove ${disp(e.name)}`}
              onClick=${() => onChange(entities.filter((x) => x.name !== e.name))}>×</button>
          </span>`)}
        ${adding ? html`
          <span className="entity entity-input">
            <input autoFocus type="text" list="collection-options" placeholder="Collection name" value=${name}
              onInput=${(e) => setName(e.target.value)}
              onKeyDown=${(e) => { if (e.key === "Enter") submit(); if (e.key === "Escape") setAdding(false); }} />
            <datalist id="collection-options">${available.map((c) => html`<option key=${c.name} value=${c.name} />`)}</datalist>
            <button className="entity-x" title="Add" onClick=${submit}>✓</button>
            <button className="entity-x" title="Cancel" onClick=${() => setAdding(false)}>×</button>
          </span>` : html`
          <button className="entity entity-add" onClick=${() => setAdding(true)}>+ Add entity</button>`}
      </div>
      <div className="row" style=${{ marginTop: 14 }}>
        <button disabled=${valid} onClick=${onReset} title="Restore the last validated list">Reset edits</button>
        <button className="primary" disabled=${valid || entities.length < 1} onClick=${onValidate}>
          ${valid ? "Entities validated" : "Validate entities"}</button>
      </div>
    </div>`;
}

// First-run button for a step, and the log of a run in progress.
function InferCard({ has, job, step, label, onInfer }) {
  const mine = job && job.step === step;
  const running = job?.status === "running";
  if (has && !mine) return null;
  return html`
    <div className="card">
      ${(!has || (mine && running)) && html`
        <button className="primary" disabled=${running} onClick=${() => onInfer(step)}>
          ${mine && running ? "Inferring…" : label}</button>`}
      ${mine && html`<div className="log" style=${{ marginTop: 10 }}>${job.log.join("\n")}${job.error ? `\nERROR: ${job.error}` : ""}</div>`}
    </div>`;
}

function ReviewBar({ pending, validated, running, onSave, onRerun }) {
  return html`
    <div className="card">
      <div className="row">
        <button disabled=${running} onClick=${onRerun}
          title="Run the agent again from scratch. Your unsaved changes are discarded.">
          ${running ? "Inferring…" : "Ignore changes and re-infer"}</button>
        <button className="primary" disabled=${running || (!pending && validated)} onClick=${onSave}
          title="Store your edits and add them to the pseudo-graph.">Validate</button>
        ${pending > 0 && html`<span className="small muted">${pending} unsaved change${pending > 1 ? "s" : ""}</span>`}
      </div>
    </div>`;
}

// ---- rules explanations ------------------------------------------------------

function StructureRulesCard() {
  return html`
    <details className="card rules">
      <summary>How this step works</summary>
      <div className="rules-grid">
        <div>
          <h3>Sub-entity or property?</h3>
          <p>FLEKHS reads a sample of each collection. A field that holds key-value pairs (an object, or a list of
            objects) becomes a <b>sub-entity</b>, like <code>PATIENT.IDENTIFIER</code>. Everything else (text, numbers,
            dates, plain lists) is a <b>property</b>. Sub-entities can have their own sub-entities.</p>
        </div>
        <div>
          <h3><span className="line-swatch orange"></span> Containment</h3>
          <p>An entity always holds its sub-entities, so this link is certain: always strong (1), drawn in orange.
            An object with more than 50 different keys is a <b>map</b> (its keys are data, like gene names) and is kept whole.</p>
        </div>
        <div>
          <h3>Your edits</h3>
          <p>Untick a sub-entity to drop it, with everything inside it. Click a property to drop it or bring it back.
            Dropped properties are left out of steps 3 and 4.</p>
        </div>
        <div>
          <h3>Validate</h3>
          <p>Saves what you kept. If you change it later, steps 3 and 4 have to be run again.</p>
        </div>
      </div>
    </details>`;
}

// The thresholds of the three checks, set by the user before inferring (steps 3 and 4).
const CRITERIA_FIELDS = [
  { k: "min_key_ratio", name: "Uniqueness", help: html`Share of distinct values <i>g</i> must have, so that it identifies the records of B.`,
    step: 0.05, fmt: (v) => pct(v) },
  { k: "name_sim", name: "Similarity", help: html`How close the names of <i>f</i> and <i>g</i> must be (a direct match always scores 1).`,
    step: 0.01, fmt: (v) => v.toFixed(2) },
  { k: "min_overlap", name: "Inclusion", help: html`Share of the values of <i>f</i> that must also appear in <i>g</i>.`,
    step: 0.05, fmt: (v) => pct(v) },
];
const sameCriteria = (a, b) => CRITERIA_KEYS.every((k) => Math.abs(a[k] - b[k]) < 1e-9);

function CriteriaCard({ value, used, requested, defaults, running, hasDraft, onChange, onReset, onApply }) {
  const changed = hasDraft && used && !sameCriteria(value, used);
  // applied, yet the draft was inferred with other values: the server did not use them
  const ignored = changed && !running && requested && sameCriteria(value, requested);
  const status = running ? "Inferring with these criteria…"
    : !hasDraft ? "The first inference below uses these criteria."
    : ignored ? "The new draft was not inferred with these criteria. Restart FLEKHS (python app.py) so the server can apply them, then click Apply again."
    : changed ? "Changed. Apply to infer a new draft, then validate it to update the stored pseudo-graph."
    : "The current draft was inferred with these criteria.";
  return html`
    <div className="card criteria">
      <div className="card-head">
        <h2>Association criteria</h2>
        <span className="muted small">Minimum scores for the three checks</span>
      </div>
      <p className="criteria-def">
        A candidate association <code>A.f → B.g</code> links two entities A and B, like a foreign key.${" "}<i>f</i> is a property of A whose values may point to records of B, and <i>g</i> is the property of B
        they would point to, such as <code>specimen.subject_id → subject.subject_id</code>.</p>
      <div className="criteria-grid">
        ${CRITERIA_FIELDS.map((f, i) => {
          const off = Math.abs(value[f.k] - defaults[f.k]) > 1e-9;
          return html`
            <div key=${f.k} className="criterion">
              <div className="criterion-top">
                <span className="criterion-name"><span className="criterion-num">${i + 1}</span>${f.name}</span>
                <span className="criterion-val">≥ ${f.fmt(value[f.k])}</span>
              </div>
              <input type="range" min="0" max="1" step=${f.step} value=${value[f.k]} disabled=${running}
                aria-label=${`${f.name} threshold`}
                onInput=${(e) => onChange({ ...value, [f.k]: Number(e.target.value) })} />
              <p className="criterion-help">${f.help}</p>
              <p className=${`criterion-default ${off ? "changed" : ""}`}>
                Default ${f.fmt(defaults[f.k])}${off && html` · <button className="link-btn" disabled=${running}
                  onClick=${() => onChange({ ...value, [f.k]: defaults[f.k] })}>restore</button>`}</p>
            </div>`;
        })}
      </div>
      <label className="criteria-extra">
        Inclusion alone (names not similar) needs a text property with at least
        <input type="number" min="1" step="1" value=${value.min_distinct} disabled=${running}
          onInput=${(e) => onChange({ ...value, min_distinct: Math.max(1, Math.round(Number(e.target.value) || 1)) })} />
        different values in the sample
        <span className="muted"> · default ${defaults.min_distinct}</span>
      </label>
      <label className="criteria-extra" title="Larger samples find sparse or skewed references, at a higher cost">
        Sample
        <input type="number" min="1" max="100" step="1" value=${Math.round(value.sample_share * 100)} disabled=${running}
          onInput=${(e) => onChange({ ...value, sample_share: Math.min(100, Math.max(1, Math.round(Number(e.target.value) || 1))) / 100 })} />
        % of every collection, but at most
        <input type="number" min="100" step="1000" className="wide" value=${value.sample_max} disabled=${running}
          onInput=${(e) => onChange({ ...value, sample_max: Math.max(100, Math.round(Number(e.target.value) || 100)) })} />
        documents, for both <i>f</i> and <i>g</i>
        <span className="muted"> · default ${Math.round(defaults.sample_share * 100)}% and ${defaults.sample_max.toLocaleString()}</span>
      </label>
      <div className="row criteria-actions">
        <button disabled=${running} onClick=${onReset}
          title=${sameCriteria(value, defaults) ? "The criteria are already at their defaults" : "Set every criterion back to its default"}>Reset to defaults</button>
        ${hasDraft && html`<button className="primary" disabled=${running || !changed} onClick=${onApply}>Apply and re-infer</button>`}
        <span className=${`small ${ignored ? "criteria-warn" : changed ? "criteria-changed" : "muted"}`}>${status}</span>
      </div>
    </div>`;
}

// How the three checks are measured and combined. The thresholds themselves are in the criteria panel.
function AssociativeRulesCard({ step, rules }) {
  const r = { weak_weight: 0.5, sample_share: 0.1, sample_max: 5000, model: "a local embedding model", ...rules };
  const sample = `${Math.round(r.sample_share * 100)}% of the documents (at most ${Number(r.sample_max).toLocaleString()})`;
  const colour = step === 3 ? "blue" : "violet";
  const n = (v) => Number(v).toLocaleString();
  return html`
    <details className="card rules">
      <summary>How relationships are found</summary>
      <div className="rules-intro">
        <p>${step === 3
          ? "This step compares the properties of every pair of base entities."
          : html`This step compares every pair of entities that involves a sub-entity. An entity and the sub-entities
              it contains are already joined by containment, so they are not compared, and pairs of base entities
              were handled in step 3.`}${" "}Only properties holding text or whole numbers are compared: decimals are measurements and true / false
          values are flags, so they never point to a record.</p>
      </div>
      <div className="rules-grid rules-checks">
        <div>
          <h3>1 · Uniqueness</h3>
          <p>Measured on a sample of ${sample} of B. The number of distinct values seen
            is corrected for the sample size, to estimate how many there are in the whole collection.</p>
        </div>
        <div>
          <h3>2 · Similarity</h3>
          <p>Only the names of <i>f</i> and <i>g</i> are compared, never record values. The better of two scores counts:</p>
          <ul>
            <li><b>Meaning</b>: ${r.model}, running locally, scores how close the names are,
              e.g. <code>subject_id</code> ~ <code>ID_Subject</code></li>
            <li><b>Direct match</b> (score 1): one name contains the other once both are lower-cased and stripped of
              every character other than letters and digits, e.g. <code>Subject</code> and <code>subject_id</code></li>
          </ul>
        </div>
        <div>
          <h3>3 · Inclusion</h3>
          <p>Values of <i>f</i> from a sample of ${sample} of A are looked up in <i>g</i>. A compound
            value counts when its identifying part is found, so <code>"Patient/123"</code> and <code>"urn:uuid:123"</code>
            match <code>123</code>.</p>
        </div>
      </div>
      <div className="rules-grid">
        <div>
          <h3>The result</h3>
          <p>Uniqueness must always pass. Then:</p>
          <ul>
            <li><span className=${`line-swatch ${colour}`}></span> <b>Strong (1)</b>: Similarity and Inclusion pass.</li>
            <li><span className=${`line-swatch dotted ${colour}`}></span> <b>Weak (${r.weak_weight})</b>: only one of them passes.
              Inclusion alone counts only for text values, since small numbers coincide by chance.</li>
            <li><b>None</b>: neither passes.</li>
          </ul>
          <p className="muted">To keep the result readable, a pair of properties keeps only its strongest association, and
            two properties that both point to the same key are not linked to each other.</p>
        </div>
        <div>
          <h3>Your edits</h3>
          <p>Click a cell in the matrix, or use the list, to set an association to Strong, Weak or Off, or to add your own.
            ${step === 4 ? " Containment (orange) and step 3 (blue) are shown for context and can't be changed here." : ""}</p>
          <p className="muted">For an association you add, Uniqueness and Inclusion are measured when you validate.</p>
        </div>
      </div>
    </details>`;
}

// ---- step 2: the tree of sub-entities and properties ------------------------------

function StructureTree({ entities, setEntities }) {
  const [query, setQuery] = useState("");
  // base entities start open, sub-entities closed; `toggled` holds the ones the user flipped
  const [toggled, setToggled] = useState(new Set());
  const kept = useMemo(() => keptEntities(entities), [entities]);
  const children = useMemo(() => {
    const m = new Map();
    for (const e of entities) if (e.parent) m.set(e.parent, [...(m.get(e.parent) || []), e]);
    return m;
  }, [entities]);
  const q = query.trim().toLowerCase();
  // with a search, show matching entities (by name or property) and the path down to them
  const visible = useMemo(() => {
    if (!q) return null;
    const show = new Set();
    for (const e of entities) {
      if (e.name.toLowerCase().includes(q) || e.properties.some((p) => p.name.toLowerCase().includes(q))) {
        for (let n = e.name; n; n = entities.find((x) => x.name === n)?.parent) show.add(n);
      }
    }
    return show;
  }, [q, entities]);

  const update = (name, fn) => setEntities((es) => es.map((e) => (e.name === name ? fn(e) : e)));
  const toggleEntity = (name) => update(name, (e) => ({ ...e, active: e.active === false }));
  const toggleProp = (name, prop) => update(name, (e) => ({
    ...e, properties: e.properties.map((p) => (p.name === prop ? { ...p, active: p.active === false } : p)) }));
  const toggleOpen = (name) => setToggled((s) => { const n = new Set(s); n.has(name) ? n.delete(name) : n.add(name); return n; });
  const subsWithKids = entities.filter((e) => e.depth > 0 && children.has(e.name)).map((e) => e.name);

  const row = (e) => {
    const kids = children.get(e.name) || [];
    const isOpen = visible ? true : (e.depth === 0) !== toggled.has(e.name);
    const dropped = !kept.has(e.name);
    if (visible && !visible.has(e.name)) return null;
    return html`
      <div key=${e.name} className=${`tree-node ${dropped ? "dropped" : ""}`}>
        <div className="tree-row" style=${{ paddingLeft: e.depth * 20 }}>
          ${kids.length ? html`<button className="tree-caret" onClick=${() => toggleOpen(e.name)}>${isOpen ? "▾" : "▸"}</button>`
                        : html`<span className="tree-caret"></span>`}
          ${e.depth > 0 && html`<input type="checkbox" checked=${e.active !== false} onChange=${() => toggleEntity(e.name)}
            title=${e.active !== false ? "Drop this sub-entity and everything inside it" : "Keep this sub-entity"} />`}
          <b className=${e.depth === 0 ? "tree-base" : "tree-sub"} title=${disp(e.name)}>${disp(e.depth === 0 ? e.name : lastPart(e.name))}</b>
          ${e.depth > 0 && html`<span className=${`kind-badge k-${e.kind}`} title=${SUB_KIND_TEXT[e.kind]}>${SUB_KIND_BADGE[e.kind]}</span>`}
          <span className="muted small">
            ${e.count != null ? ` ${e.count.toLocaleString()} ${e.depth === 0 ? "documents" : "records (est.)"}` : ""}
            ${kids.length ? ` · ${kids.length} sub-entit${kids.length > 1 ? "ies" : "y"}` : ""}
            ${e.kind === "map" ? ` · ${e.keys} different keys, e.g. ${(e.key_examples || []).slice(0, 3).join(", ")}` : ""}
          </span>
        </div>
        ${e.properties.length > 0 && html`
          <div className="tree-props" style=${{ paddingLeft: e.depth * 20 + 26 }}>
            ${e.properties.map((p) => html`
              <button key=${p.name} className=${`prop-chip ${p.active === false ? "off" : ""} ${q && p.name.toLowerCase().includes(q) ? "hit" : ""}`}
                onClick=${() => toggleProp(e.name, p.name)}
                title=${`${p.is_list ? "list of " : ""}${(p.types || []).join(", ")} · present in ${pct(p.presence)}${p.examples?.length ? ` · e.g. ${p.examples.join(", ")}` : ""}\nClick to ${p.active === false ? "keep" : "drop"}`}>
                ${p.name}</button>`)}
          </div>`}
        ${isOpen && kids.map(row)}
      </div>`;
  };

  const nSub = entities.length - entities.filter((e) => e.depth === 0).length;
  return html`
    <div className="card">
      <div className="card-head">
        <h2>${nSub ? "All entities, sub-entities and properties" : "All entities and properties"}</h2>
        <span className="muted small">${kept.size} of ${entities.length} entities kept · ${nSub} sub-entities found</span>
      </div>
      <div className="toolbar">
        <input type="text" className="search" placeholder="Search entities and properties…" value=${query}
          onInput=${(e) => setQuery(e.target.value)} />
        <button onClick=${() => setToggled(new Set(subsWithKids))}>Expand all</button>
        <button onClick=${() => setToggled(new Set())}>Collapse</button>
      </div>
      <div className="tree">${entities.filter((e) => e.depth === 0).map(row)}</div>
    </div>`;
}

// ---- adjacency matrix + list, built to stay usable when large ---------------------

// edges between source and target, for matrix cell [source, target]
function cellIndex(edges) {
  const m = new Map();
  for (const e of edges) {
    const k = `${e.source}\u0000${e.target}`;
    m.set(k, [...(m.get(k) || []), e]);
  }
  return (s, t) => m.get(`${s}\u0000${t}`) || [];
}

function RelationshipsView({ title, nodes, edges: allEdges, listEdges, editableStep, pendingIds = new Set(), onSetLevel, onCellClick }) {
  const big = nodes.length > 20;
  const [view, setView] = useState("matrix");
  const [query, setQuery] = useState("");
  const [base, setBase] = useState("");
  const [connected, setConnected] = useState(big);
  // one toggle per kind of relationship (containment, step 3, step 4); all shown by default, whatever the size
  const counts = Object.fromEntries(KIND_ORDER.map((k) => [k, allEdges.filter((e) => relKind(e) === k).length]));
  const kinds = KIND_ORDER.filter((k) => counts[k] > 0);
  const [hidden, setHidden] = useState(new Set());
  const toggleKind = (k) => setHidden((h) => { const n = new Set(h); n.has(k) ? n.delete(k) : n.add(k); return n; });
  const edges = hidden.size ? allEdges.filter((e) => !hidden.has(relKind(e))) : allEdges;
  const bases = [...new Set(nodes.map((n) => n.base))];
  const rels = useMemo(() => cellIndex(edges), [edges]);

  // rows: the entities that match the search and the base filter;
  // "only connected" keeps rows with a relationship, and the columns those rows point at
  const { rows, cols } = useMemo(() => {
    const q = query.trim().toLowerCase();
    const match = (n) => (!base || n.base === base) && (!q || n.name.toLowerCase().includes(q));
    let rows = nodes.filter(match);
    if (!connected) return { rows, cols: nodes };
    const out = new Set(edges.map((e) => e.source));
    rows = rows.filter((n) => out.has(n.name));
    const rowSet = new Set(rows.map((n) => n.name));
    const targets = new Set(edges.filter((e) => rowSet.has(e.source)).map((e) => e.target));
    return { rows, cols: nodes.filter((n) => targets.has(n.name)) };
  }, [nodes, edges, query, base, connected]);

  return html`
    <div className="card">
      <div className="card-head">
        <h2>${title}</h2>
        <div className="seg view-seg">
          ${["matrix", "list"].map((v) => html`<button key=${v} className=${view === v ? "on strong" : ""} onClick=${() => setView(v)}>${cap(v)}</button>`)}
        </div>
      </div>
      <div className="toolbar">
        <input type="text" className="search" placeholder=${view === "matrix" ? "Filter rows by entity…" : "Search relationships…"}
          value=${query} onInput=${(e) => setQuery(e.target.value)} />
        ${bases.length > 1 && html`
          <select value=${base} onChange=${(e) => setBase(e.target.value)}>
            <option value="">All base entities</option>
            ${bases.map((b) => html`<option key=${b} value=${b}>${disp(b)}</option>`)}
          </select>`}
        ${view === "matrix" && html`
          <label className="small"><input type="checkbox" checked=${connected} onChange=${(e) => setConnected(e.target.checked)} />
            Only entities with relationships</label>
          <span className="small muted">${rows.length} × ${cols.length} of ${nodes.length} × ${nodes.length}</span>`}
      </div>
      ${view === "matrix" && kinds.length > 1 && html`
        <div className="toolbar kind-bar">
          <span className="small muted">Show:</span>
          ${kinds.map((k) => html`
            <button key=${k} className=${`kind-chip ${hidden.has(k) ? "" : "on"}`} onClick=${() => toggleKind(k)}
              title=${hidden.has(k) ? "Hidden: click to show" : "Shown: click to hide"}>
              <span className=${`swatch sw-${k}`}></span>
              ${KIND_NAME[k]} <b>${counts[k]}</b>${k !== "sub" && editableStep === 4 ? html` <span className="muted">(read-only)</span>` : ""}
            </button>`)}
        </div>`}
      ${view === "matrix"
        ? html`<${MatrixTable} rows=${rows} cols=${cols} rels=${rels} pendingIds=${pendingIds} onCellClick=${onCellClick}
            empty=${connected ? "No relationship to show. Untick \"Only entities with relationships\" to see every entity, then click a cell to add one." : "No entity matches the search or the filter."} />`
        : html`<${RelationshipList} edges=${listEdges} query=${query} base=${base} editableStep=${editableStep}
            pendingIds=${pendingIds} onSetLevel=${onSetLevel} />`}
      <${Legend} kinds=${[...new Set(edges.map(relKind))]} matrix=${true} editable=${!!onCellClick} />
    </div>`;
}

function MatrixTable({ rows, cols, rels, pendingIds, onCellClick, empty }) {
  const [tip, setTip] = useState(null);   // {src, tgt, x, y}
  if (!rows.length || !cols.length) return html`<p className="small muted">${empty}</p>`;
  const compact = cols.length > 24;
  // base-entity bands help only in a wide matrix that shows sub-entities
  const grouped = cols.length >= 8 && cols.some((c) => c.depth > 0);
  // column groups: consecutive columns of the same base entity
  const groups = [];
  for (const c of cols) {
    if (groups.length && groups[groups.length - 1].base === c.base) groups[groups.length - 1].span++;
    else groups.push({ base: c.base, span: 1 });
  }
  const startsGroup = (list, i) => grouped && i > 0 && list[i - 1].base !== list[i].base;
  const label = (n) => (n.depth === 0 ? disp(n.name) : disp(lastPart(n.name)));

  return html`
    <div className="matrix-wrap" onMouseLeave=${() => setTip(null)}>
      <table className=${`matrix ${compact ? "compact" : ""} ${grouped ? "grouped" : ""}`}>
        <thead>
          ${grouped && html`<tr className="grp-row">
            <th className="corner"></th>
            ${groups.map((g, i) => html`<th key=${i} colSpan=${g.span} className=${`grp ${i > 0 ? "gs" : ""}`} title=${disp(g.base)}>${disp(g.base)}</th>`)}
          </tr>`}
          <tr className="name-row">
            <th className="corner corner-2"><span className="small muted">from ↓ · to →</span></th>
            ${cols.map((n, i) => html`<th key=${n.name} className=${`${n.depth > 0 ? "sub-h" : ""} ${startsGroup(cols, i) ? "gs" : ""}`}
              title=${disp(n.name)}><span>${label(n)}</span></th>`)}
          </tr>
        </thead>
        <tbody>
          ${rows.map((sn, ri) => html`<tr key=${sn.name} className=${startsGroup(rows, ri) ? "gs-row" : ""}>
            <th className=${sn.depth > 0 ? "sub-h" : ""} title=${disp(sn.name)} style=${{ paddingLeft: 6 + sn.depth * 10 }}>${label(sn)}</th>
            ${cols.map((tn, ci) => {
              const src = sn.name, tgt = tn.name;
              const gs = startsGroup(cols, ci) ? "gs" : "";
              if (src === tgt) return html`<td key=${tgt} className=${`diag ${gs}`}></td>`;
              const all = rels(src, tgt);
              const active = all.filter((e) => e.active);
              const top = [...active].sort((a, b) => WEIGHT[b.strength] - WEIGHT[a.strength]
                || KIND_PRIORITY[relKind(b)] - KIND_PRIORITY[relKind(a)])[0];
              const w = top ? WEIGHT[top.strength] : 0;
              const level = top ? `${top.strength} k-${relKind(top)}` : "";
              const edited = all.some((e) => pendingIds.has(e.id) || (e.human_override && !e.readonly));
              const move = (ev) => setTip({ src, tgt, x: ev.clientX, y: ev.clientY });
              return html`<td key=${tgt} className=${`${level} ${edited ? "edited" : ""} ${gs} ${onCellClick ? "clickable" : ""}`}
                onMouseEnter=${move} onMouseMove=${move}
                onClick=${() => onCellClick && onCellClick(src, tgt)}>
                ${w ? (w === 1 ? "1" : ".5") : compact ? "" : "0"}${active.length > 1 && html`<span className="cnt">${active.length}</span>`}</td>`;
            })}</tr>`)}
        </tbody>
      </table>
      ${tip && html`<${MatrixTip} ...${tip} rels=${rels(tip.src, tip.tgt)} pendingIds=${pendingIds} clickable=${!!onCellClick} />`}
    </div>`;
}

const PAGE = 100;
function RelationshipList({ edges, query, base, editableStep, pendingIds, onSetLevel }) {
  const [level, setLevel] = useState("all");
  const [limit, setLimit] = useState(PAGE);
  const q = query.trim().toLowerCase();
  const lvl = (e) => (e.active ? e.strength : "off");
  // Sorted strong → weak → off once, then the order is frozen: switching a row's strength must not
  // move it (the row would jump away from the pointer and the page would scroll). Re-sorted only
  // when relationships are added or removed.
  const order = useRef({ ids: "", rank: new Map() });
  const ids = edges.map((e) => e.id).sort().join("\u0000");
  if (order.current.ids !== ids) {
    const sorted = [...edges].sort((a, b) => ["strong", "weak", "off"].indexOf(lvl(a)) - ["strong", "weak", "off"].indexOf(lvl(b))
      || a.id.localeCompare(b.id));
    order.current = { ids, rank: new Map(sorted.map((e, i) => [e.id, i])) };
  }
  const rank = order.current.rank;
  const shown = edges
    .filter((e) => level === "all" || (level === "edited" ? pendingIds.has(e.id) || e.human_override : lvl(e) === level))
    .filter((e) => !base || e.source.split(".")[0] === base || e.target.split(".")[0] === base)
    .filter((e) => !q || `${e.source}.${e.source_field} ${e.target}.${e.target_field}`.toLowerCase().includes(q))
    .sort((a, b) => rank.get(a.id) - rank.get(b.id));
  const editable = (e) => editableStep && !e.readonly && e.step === editableStep;
  return html`
    <div className="toolbar">
      <span className="small muted">Show</span>
      <select value=${level} onChange=${(e) => { setLevel(e.target.value); setLimit(PAGE); }}>
        <option value="all">all (${edges.length})</option>
        <option value="strong">strong</option><option value="weak">weak</option><option value="off">off</option>
        <option value="edited">edited by you</option>
      </select>
      <span className="small muted">${shown.length} relationship${shown.length === 1 ? "" : "s"}</span>
    </div>
    ${shown.length === 0 ? html`<p className="small muted">No relationship to show.</p>` : html`
      <div className="list-wrap">
        <table className="rel-list">
          <thead><tr><th>From</th><th>To</th><th>Checks: Uniqueness · Similarity · Inclusion</th><th>Strength</th></tr></thead>
          <tbody>
            ${shown.slice(0, limit).map((e) => html`
              <tr key=${e.id} className=${`${e.active ? "" : "inactive"} ${pendingIds.has(e.id) ? "pending" : ""}`}>
                <td><b>${disp(e.source)}</b>${e.kind !== "containment" && html`<br /><code>${e.source_field}</code>`}</td>
                <td><b>${disp(e.target)}</b>${e.kind !== "containment" && html`<br /><code>${e.target_field}</code>`}</td>
                <td className="small">${e.kind === "containment" ? "physically nested" : html`
                  <${Evidence} e=${e} compact=${true} />`}
                  <div className="muted">${edgeStatus(e)}${pendingIds.has(e.id) ? " (unsaved)" : ""}</div></td>
                <td>${editable(e) ? html`<${LevelSwitch} e=${e} onSetLevel=${onSetLevel} />`
                  : html`<span className=${`badge ${e.active ? e.strength : "off"} b-${relKind(e)}`}>${e.active ? e.strength : "off"}</span>`}</td>
              </tr>`)}
          </tbody>
        </table>
      </div>
      ${shown.length > limit && html`<button style=${{ marginTop: 8 }} onClick=${() => setLimit(limit + PAGE)}>
        Show ${Math.min(PAGE, shown.length - limit)} more</button>`}`}`;
}

function LevelSwitch({ e, onSetLevel }) {
  const level = e.active ? e.strength : "off";
  return html`
    <div className="seg">
      ${["strong", "weak", "off"].map((l) => html`
        <button key=${l} className=${level === l ? `on ${l}` : ""} onClick=${() => onSetLevel(e.id, l)}>${cap(l)}</button>`)}
    </div>`;
}

function Legend({ kinds, matrix, editable }) {
  const has = (k) => kinds.includes(k);
  if (!matrix) {   // graph: one row each for entities, relation colour, relation weight
    return html`
      <div className="legend legend-rows">
        <div className="legend-row">
          <span className="legend-title">Entities</span>
          <div className="legend-items">
          <span><span className="swatch sw-base-node"></span>base entity</span>
          <span><span className="swatch sw-sub-node"></span>sub-entity</span>
          </div>
        </div>
        <div className="legend-row">
          <span className="legend-title">Relations (colour)</span>
          <div className="legend-items">
          <span><span className="line-swatch orange"></span>containment</span>
          <span><span className="line-swatch"></span>associative, base entities</span>
          <span><span className="line-swatch violet"></span>associative, sub-entities</span>
          </div>
        </div>
        <div className="legend-row">
          <span className="legend-title">Relations (weight)</span>
          <div className="legend-items">
          <span><span className="ls ls-bold"></span>strong</span>
          <span><span className="ls"></span>weak</span>
          <span><span className="ls ls-bold ls-dotted"></span>strong, edited by you</span>
          <span><span className="ls ls-dotted"></span>weak, edited by you</span>
          </div>
        </div>
      </div>`;
  }
  return html`
    <div className="legend">
      ${has("containment") && html`<span><span className=${matrix ? "swatch sw-containment" : "line-swatch orange"}></span>containment (always 1)</span>`}
      ${has("base") && html`<span><span className=${matrix ? "swatch sw-base" : "line-swatch"}></span>strong associative, base (1)</span>
        <span><span className=${matrix ? "swatch sw-base-weak" : "line-swatch dotted"}></span>weak associative, base (0.5)</span>`}
      ${has("sub") && html`<span><span className=${matrix ? "swatch sw-sub" : "line-swatch violet"}></span>strong associative, sub-entity (1)</span>
        <span><span className=${matrix ? "swatch sw-sub-weak" : "line-swatch dotted violet"}></span>weak associative, sub-entity (0.5)</span>`}
      ${matrix ? html`
        <span><span className="swatch sw-edited"></span>edited by you</span>
        <span>Rows point at columns. Hover a cell for details${editable ? ", click it to edit or add a relationship" : ""}.</span>` : html`
        <span>lighter line: added by you</span>
        <span><span className="swatch sw-sub-node"></span>sub-entity</span>`}
    </div>`;
}

// The three checks of an associative relationship, in order, with the thresholds the agent used
// (kept in sync with the stored rules by App).
const THRESHOLDS = { 3: { ...DEFAULT_CRITERIA }, 4: { ...DEFAULT_CRITERIA } };
const checkScores = (e) => {
  const t = THRESHOLDS[e.step] || DEFAULT_CRITERIA;
  return [
    { name: "Uniqueness", value: e.target_key_ratio, text: pct(e.target_key_ratio), min: t.min_key_ratio },
    { name: "Similarity", value: e.name_similarity, text: e.name_similarity == null ? "–" : e.name_similarity.toFixed(2),
      min: t.name_sim },
    { name: "Inclusion", value: e.overlap, text: pct(e.overlap), min: t.min_overlap },
  ];
};

// ---- review first: the most doubtful proposals, with a plain-language explanation ---------------
// Same order as relations.review_order: weak before strong, then by how close a score is to its threshold.
const margin = (e) => {
  const gaps = checkScores(e).filter((c) => c.value != null).map((c) => Math.abs(c.value - c.min));
  return gaps.length ? Math.min(...gaps) : 0;
};
// ordered by what FLEKHS proposed, so a row does not move while the user changes it
const reviewKey = (e) => [(e.agent_strength ?? e.strength) === "strong" ? 1 : 0, margin(e)];
const byReview = (a, b) => { const x = reviewKey(a), y = reviewKey(b); return x[0] - y[0] || x[1] - y[1]; };

// "names agree (0.93 ≥ 0.75), only 76% of the values are found (< 80%): weak"
function explain(e) {
  if (e.origin === "human" && e.agent_strength == null) return "Added by you.";
  const [u, sm, inc] = checkScores(e);
  const parts = [];
  if (sm.value != null) parts.push(sm.value >= sm.min ? `names agree (${sm.text} ≥ ${sm.min})` : `names differ (${sm.text} < ${sm.min})`);
  if (inc.value != null) parts.push(inc.value >= inc.min ? `${inc.text} of the values are found (≥ ${pct(inc.min)})`
    : `only ${inc.text} of the values are found (< ${pct(inc.min)})`);
  if (u.value != null) parts.push(`the target's values are ${u.text} distinct (≥ ${pct(u.min)})`);
  const verdict = e.agent_strength === "strong" ? "FLEKHS proposed it as strong, as both signals agree"
    : sm.value != null && sm.value >= sm.min ? "FLEKHS proposed it as weak, as the names agree but the values only partly"
    : "FLEKHS proposed it as weak, as the values are found but the names differ";
  const now = !e.active ? "off" : e.strength;
  const changed = e.agent_strength && now !== e.agent_strength ? ` You changed it to ${now}.` : "";
  const close = margin(e) < 0.05 ? " A score is close to its threshold." : "";
  return `${cap(parts.join(", "))}: ${verdict}.${changed}${close}`;
}

function ReviewQueue({ edges, pendingIds, onSetLevel, show = 5 }) {
  const [all, setAll] = useState(false);
  const queue = useMemo(() => edges.filter((e) => e.kind !== "containment").slice().sort(byReview), [edges]);
  if (!queue.length) return null;
  const rows = all ? queue : queue.slice(0, show);
  return html`
    <div className="card review-queue">
      <div className="card-head"><h2>Review first</h2>
        <span className="muted small">${queue.length} proposal${queue.length > 1 ? "s" : ""}, the most doubtful at the top</span></div>
      <p className="small muted" style=${{ marginTop: 0 }}>Weak proposals come first, then those whose scores are closest to a threshold.
        Check these before validating; the rest are clear-cut.</p>
      <ol className="review-list">
        ${rows.map((e) => html`
          <li key=${e.id} className=${pendingIds?.has(e.id) ? "pending" : ""}>
            <div className="review-head">
              <span className="rq-name" title=${`${disp(e.source)}.${e.source_field} → ${disp(e.target)}.${e.target_field}`}>
                <code>${disp(e.source)}.${e.source_field}</code> → <code>${disp(e.target)}.${e.target_field}</code></span>
              <span className=${`badge ${e.active ? e.strength : "off"}`}>${e.active ? e.strength : "off"}</span>
              <${LevelSwitch} e=${e} onSetLevel=${onSetLevel} />
            </div>
            <div className="review-why small">${explain(e)}</div>
          </li>`)}
      </ol>
      ${queue.length > show && html`<button className="link-btn" onClick=${() => setAll(!all)}>
        ${all ? "Show fewer" : `Show all ${queue.length}`}</button>`}
    </div>`;
}

function Evidence({ e, compact }) {
  if (e.kind === "containment") return null;
  return html`
    <div className=${compact ? "checks checks-compact" : "checks"}>
      ${checkScores(e).map((c) => {
        const known = c.value != null;
        const ok = known && c.value >= c.min;
        return html`<span key=${c.name} className=${`check ${known ? (ok ? "pass" : "fail") : ""}`}
          title=${known ? `${c.name}: ${c.text} (needs ${c.name === "Similarity" ? c.min : pct(c.min)})` : `${c.name}: measured when you validate`}>
          ${known && html`<i>${ok ? "✓" : "✗"}</i>`}${c.name} <b>${c.text}</b></span>`;
      })}
    </div>`;
}

function RelationshipHead({ e, pendingIds }) {
  const kind = relKind(e);
  return html`
    <div>
      <span className=${`badge ${e.active ? e.strength : "off"} b-${kind}`}>${KIND_LABEL[kind]}${kind === "containment" ? "" : ` · ${e.active ? e.strength : "off"}`}</span>
      <code>${fieldLabel(e)}</code>
      <span className="muted"> · ${kind === "containment" ? "physically nested · " : ""}${edgeStatus(e)}${pendingIds.has(e.id) ? " (unsaved)" : ""}</span>
    </div>`;
}

function MatrixTip({ src, tgt, x, y, rels, pendingIds, clickable }) {
  const width = 400;
  const left = x + width + 20 > window.innerWidth ? x - width - 6 : x + 14;
  const height = 50 + Math.max(1, rels.length) * 95;
  const top = y + 14 + height > window.innerHeight ? y - 14 - height : y + 14;
  return html`
    <div className="matrix-tip" style=${{ width, left: Math.max(8, left), top: Math.max(8, top) }}>
      <div className="matrix-tip-head">${disp(src)} → ${disp(tgt)}</div>
      ${rels.length === 0 ? html`<div className="muted">No relationship.${clickable ? " Click to add one." : ""}</div>` :
        rels.map((e) => html`
          <div key=${e.id} className=${`matrix-tip-link ${e.active ? "" : "inactive"}`}>
            <${RelationshipHead} e=${e} pendingIds=${pendingIds} />
            <${Evidence} e=${e} />
          </div>`)}
    </div>`;
}

// A matrix cell opened: switch its relationships, or add one (steps 3 and 4).
function PairEditor({ step, source, target, edges, pendingIds, fieldsOf, onSetLevel, onAdd, onClose }) {
  const rels = edges.filter((e) => e.source === source && e.target === target);
  const srcFields = fieldsOf(source), tgtFields = fieldsOf(target);
  const guess = srcFields.find((f) => tgtFields.includes(f));
  const [sf, setSf] = useState(guess || srcFields[0] || "");
  const [tf, setTf] = useState(guess || tgtFields[0] || "");
  const [strength, setStrength] = useState("strong");
  const canAdd = PAIR_RULE[step](source, target);
  const why = step === 3 ? "Step 3 relates two base entities."
    : isWithin(source, target) || isWithin(target, source)
      ? "One entity contains the other: they are already joined by containment."
      : "Two base entities are related in step 3.";

  return html`
    <div className="modal-bg" onClick=${onClose}>
      <div className="modal modal-wide" onClick=${(e) => e.stopPropagation()}>
        <h2 style=${{ fontSize: 15, marginTop: 0 }}>${disp(source)} → ${disp(target)}</h2>
        ${rels.length === 0 ? html`<p className="small muted">No relationship from ${disp(source)} to ${disp(target)} yet.</p>` :
          rels.map((e) => html`
            <div key=${e.id} className="rel-row">
              <div className="rel-main">
                <${RelationshipHead} e=${e} pendingIds=${pendingIds} />
                <${Evidence} e=${e} />
              </div>
              ${!e.readonly && e.step === step ? html`<${LevelSwitch} e=${e} onSetLevel=${onSetLevel} />` : html`
                <span className="small muted locked-note">${e.kind === "containment" ? "set in step 2" : `validated in step ${e.step}`}</span>`}
            </div>`)}

        <h3 className="modal-sub">Add a relationship ${disp(source)} → ${disp(target)}</h3>
        ${!canAdd ? html`<p className="small muted">${why}</p>` : html`
          <div className="add-grid">
            <div><label>${disp(lastPart(source))} property</label>
              <select value=${sf} onChange=${(e) => setSf(e.target.value)}>${srcFields.map((f) => html`<option key=${f}>${f}</option>`)}</select></div>
            <div><label>${disp(lastPart(target))} property</label>
              <select value=${tf} onChange=${(e) => setTf(e.target.value)}>${tgtFields.map((f) => html`<option key=${f}>${f}</option>`)}</select></div>
            <div><label>Strength</label>
              <select value=${strength} onChange=${(e) => setStrength(e.target.value)}>
                <option value="strong">Strong (1)</option><option value="weak">Weak (0.5)</option></select></div>
            <button disabled=${!sf || !tf} onClick=${() => onAdd(source, sf, target, tf, strength)}>Add</button>
          </div>
          <p className="small muted">The overlap and uniqueness of relationships you add are measured when you validate.</p>`}
        <div className="row" style=${{ marginTop: 12, justifyContent: "flex-end" }}>
          <button className="primary" onClick=${onClose}>Done</button>
        </div>
      </div>
    </div>`;
}

// ---- graph ---------------------------------------------------------------------------

function GraphCard({ title, nodes, edges, onExpand, onMinimize, minimizeLabel = "Minimize", full, highlight = null }) {
  const ref = useRef(null);
  const net = useRef(null);
  const dataRef = useRef(null);
  const [focus, setFocus] = useState(null);       // the clicked entity, or null
  const fs = (size) => (full ? Math.round(size * 1.15) : size);

  useEffect(() => {
    const visNodes = nodes.map((n) => {
      const sub = n.depth > 0;
      return {
        id: n.name,
        label: `<b>${disp(sub ? lastPart(n.name) : n.name)}</b>\n${n.count == null ? (sub ? "sub-entity" : "new entity")
          : `${n.count.toLocaleString()} ${sub ? "records" : "docs"}`}`,
        title: disp(n.name), shape: "box", margin: 9, borderWidth: 1.5,
        shadow: { enabled: true, color: "rgba(16, 24, 40, .12)", size: 8, x: 0, y: 2 },
        color: sub ? { background: "#fde3d3", border: "#eb6834" }
          : { background: "#ffffff", border: "#2a78d6" },
        shapeProperties: { borderDashes: n.kind === "map" ? [4, 3] : false, borderRadius: 8 },
        font: { color: "#0b1630", size: fs(sub ? 12 : 14), face: "Plus Jakarta Sans, system-ui, sans-serif",
                multi: true, bold: { size: fs(sub ? 12 : 14) } },
      };
    });
    // several relationships between the same two entities fan out as curves
    const active = edges.filter((e) => e.active);
    const groups = new Map();
    for (const e of active) {
      const k = [e.source, e.target].sort().join("|");
      groups.set(k, [...(groups.get(k) || []), e]);
    }
    // Line style: strong = bold line, weak = thin line; edited by you = dotted.
    const links = active.map((e) => {
      const group = groups.get([e.source, e.target].sort().join("|"));
      const i = group.indexOf(e);
      const kind = relKind(e);
      const cw = (i % 2 === 0) !== (e.source > e.target);
      const strong = e.strength === "strong";
      const dashes = isEdited(e) ? (strong ? [3, 5] : [2, 4]) : false;
      const width = strong ? 4 : 1.5;
      const smooth = group.length === 1 ? { type: "continuous", roundness: 0.2 }
        : { type: cw ? "curvedCW" : "curvedCCW", roundness: 0.15 + 0.15 * Math.floor(i / 2) };
      // hover: only the three checks, in order (containment has none)
      const checks = kind === "containment" ? [] : checkScores(e).map((c) =>
        `${c.value == null ? "·" : c.value >= c.min ? "✓" : "✗"} ${c.name}: ${c.text}`);
      const title = [`${cap(KIND_LABEL[kind])} · ${e.strength}`, ...checks].join("\n");
      const arrow = { to: { enabled: true, scaleFactor: strong ? 0.6 : 0.8 } };
      return {
        id: e.id, from: e.source, to: e.target, arrows: arrow, arrowStrikethrough: false,
        label: kind === "containment" ? "" : fieldLabel(e), title,
        color: { color: COLORS[kind].agent }, width, selectionWidth: 1, hoverWidth: 0.5, dashes, smooth,
        font: { size: fs(10), color: "#52514e", background: "rgba(255, 255, 255, .9)", strokeWidth: 0,
                face: "system-ui, sans-serif" },
      };
    });
    const data = { nodes: new vis.DataSet(visNodes), edges: new vis.DataSet(links) };
    dataRef.current = { ...data, links };
    setFocus(null);
    if (!net.current) {
      net.current = new vis.Network(ref.current, data, {
        // spread out: strong repulsion, long springs, no overlapping boxes; the layout is frozen once settled
        physics: { solver: "forceAtlas2Based",
                   forceAtlas2Based: { gravitationalConstant: full ? -120 : -50, centralGravity: 0.01,
                                       springLength: full ? 170 : 100, springConstant: 0.05, avoidOverlap: 1 },
                   stabilization: { iterations: 600, fit: false } },
        interaction: { hover: true, tooltipDelay: 150, navigationButtons: false, keyboard: false,
                       zoomView: true, zoomSpeed: 0.6 },
      });
      const settle = () => {
        net.current.setOptions({ physics: { enabled: false } });
        stretchToCanvas();
        fit(false);
      };
      net.current.on("stabilizationIterationsDone", settle);
      net.current.on("stabilized", () => fit(false));
      net.current.on("click", (p) => setFocus(p.nodes[0] || null));
    } else {
      net.current.setOptions({ physics: { enabled: true } });
      net.current.setData(data);
    }
  }, [nodes, edges]);

  // zoom so the graph fills the card (the full-window graph may zoom in, the small one never beyond 100%)
  const fit = (animate = true) => net.current?.fit({ maxZoomLevel: full ? 1.5 : 1,
    animation: animate ? { duration: 400, easingFunction: "easeOutQuad" } : false });
  // The settled layout is roughly round while the card is wide: stretch it (at most 2x) to the card's
  // proportions, so the graph fills the space instead of shrinking into the middle.
  const stretchToCanvas = () => {
    const pos = net.current.getPositions();
    const ids = Object.keys(pos);
    if (ids.length < 3 || !ref.current) return;
    const xs = ids.map((id) => pos[id].x), ys = ids.map((id) => pos[id].y);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const gw = Math.max(x1 - x0, 1), gh = Math.max(y1 - y0, 1);
    const want = ref.current.clientWidth / Math.max(ref.current.clientHeight, 1), have = gw / gh;
    const sx = have < want ? Math.min(want / have, 2) : 1;
    const sy = have > want ? Math.min(have / want, 2) : 1;
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    for (const id of ids) net.current.moveNode(id, cx + (pos[id].x - cx) * sx, cy + (pos[id].y - cy) * sy);
  };
  const zoomBy = (f) => {
    if (!net.current) return;
    const scale = Math.max(0.1, Math.min(net.current.getScale() * f, 4));
    net.current.moveTo({ scale, position: net.current.getViewPosition(),
                         animation: { duration: 200, easingFunction: "easeOutQuad" } });
  };
  const relayout = () => {
    setFocus(null);
    net.current?.setOptions({ physics: { enabled: true } });
    net.current?.stabilize(600);
  };

  // a clicked entity: it, its neighbours and their relationships stay lit, the rest fades.
  // Without a click, an explored path (step 5) is lit: its entities and the relationships between them.
  useEffect(() => {
    const d = dataRef.current;
    if (!d || !net.current) return;
    const path = !focus && highlight?.length
      ? new Set(d.nodes.getIds().filter((id) => highlight.includes(disp(id)))) : null;
    const near = focus ? new Set([focus, ...net.current.getConnectedNodes(focus)]) : path;
    const lit = focus ? new Set(net.current.getConnectedEdges(focus))
      : path ? new Set(d.links.filter((e) => path.has(e.from) && path.has(e.to)).map((e) => e.id)) : null;
    d.nodes.update(d.nodes.getIds().map((id) => ({ id, opacity: !near || near.has(id) ? 1 : 0.15 })));
    d.edges.update(d.links.map((e) => {
      const on = !lit || lit.has(e.id);
      const color = { ...e.color, opacity: on ? 1 : 0.07 };
      return { id: e.id, color,
               font: { ...e.font, color: on ? e.font.color : "rgba(0,0,0,0)", background: on ? e.font.background : "rgba(0,0,0,0)" } };
    }));
  }, [focus, highlight, nodes, edges]);

  useEffect(() => {    // re-fit when the card is resized
    if (!ref.current || !window.ResizeObserver) return;
    let t;
    const ro = new ResizeObserver(() => { clearTimeout(t); t = setTimeout(fit, 150); });
    ro.observe(ref.current);
    return () => { clearTimeout(t); ro.disconnect(); };
  }, []);

  return html`
    <div className=${`card ${full ? "graph-card-full" : ""}`}>
      <div className="card-head">
        <h2>${title}</h2>
        ${focus ? html`<span className="graph-focus">Showing <b>${disp(focus)}</b> and its neighbours ·
          <button className="link-btn" onClick=${() => setFocus(null)}>show all</button></span>`
          : html`<span className="graph-hint">Click an entity to highlight its relationships · scroll to zoom · drag to move</span>`}
        <button className="ghost-btn" onClick=${fit} title="Zoom to fit the whole graph">Fit</button>
        <button className="ghost-btn" onClick=${relayout} title="Lay the graph out again">Re-layout</button>
        ${onExpand && html`<button className="expand-btn" onClick=${onExpand} title="Show the graph full-window">Expand</button>`}
        ${onMinimize && html`<button className="expand-btn" onClick=${onMinimize} title="Back to the steps (Esc)">${minimizeLabel}</button>`}
      </div>
      <div className="graph-wrap">
        <div className=${`graph ${full ? "graph-full" : ""}`} ref=${ref}></div>
        <div className="zoom-ctl">
          <button onClick=${() => zoomBy(1.3)} title="Zoom in (or scroll up on the graph)" aria-label="Zoom in">+</button>
          <button onClick=${() => zoomBy(1 / 1.3)} title="Zoom out (or scroll down on the graph)" aria-label="Zoom out">−</button>
        </div>
      </div>
      <${Legend} kinds=${["containment", "base", "sub"]} matrix=${false} />
    </div>`;
}

function ExpandedGraph({ db, stage, nodes, edges, onMinimize, minimizeLabel, title = "Relationship Pseudo-Graph" }) {
  return html`
    <div className="graph-page" role="dialog" aria-label="Expanded Relationship Pseudo-Graph">
      <header><${Brand} /></header>
      <div className="page-head">
        <h2 className="page-title">${title}</h2>
        <span className="graph-page-meta"><b>${db}</b> · ${stage}</span>
      </div>
      <div className="graph-main">
        <${GraphCard} title=${`${db}: ${nodes.length} entities`} nodes=${nodes} edges=${edges} full=${true}
          onMinimize=${onMinimize} minimizeLabel=${minimizeLabel} />
      </div>
    </div>`;
}

const TAGLINE = html`From darkness to <span className="accent">knowledge</span>`;
const FULL_TITLE = "Flexible Knowledge Harvesting for Security‑Critical Clinical Applications";

// Header brand: the logo and tagline; a click goes back to the database selection.
function Brand({ onHome }) {
  const logo = html`<img className="brand-logo" src="/images/flekh_logo.png?v=flekhs" alt="FLEKHS" />`;
  return html`
    <div className="brand">
      ${onHome ? html`<button className="brand-btn" onClick=${onHome} title="Back to database selection">${logo}</button>` : logo}
      <div className="brand-tagline">${TAGLINE}</div>
    </div>`;
}

const GET_STARTED = [
  { title: "Run a MongoDB server", text: "Any MongoDB instance FLEKHS can reach." },
  { title: "Store your entities", text: "One collection per entity." },
  { title: "Skip the relationships", text: "FLEKHS finds how your entities connect, automatically." },
];

// First page: logo, tagline, full title, what FLEKHS is, then the database to explore.
function Landing({ dbs, error, onSelect }) {
  const [counts, setCounts] = useState({});   // db -> number of collections
  useEffect(() => {
    (dbs || []).forEach((d) => api(`/api/databases/${d}/entities`)
      .then((cols) => setCounts((c) => ({ ...c, [d]: cols.length }))).catch(() => {}));
  }, [dbs]);
  return html`
    <main className="landing">
      <section className="hero">
        <img className="hero-logo" src="/images/flekh_logo.png?v=flekhs" alt="FLEKHS" />
        <p className="hero-tagline">${TAGLINE}</p>
        <h1 className="hero-title">${FULL_TITLE}</h1>
      </section>

      <section className="intro">
        <p className="intro-lead"><b>FLEKHS harvests a knowledge base from your database.</b> It discovers what your entities contain
          and how they relate, as a pseudo-graph you validate, then uses it to reach the data.</p>
        <div className="intro-steps">
          ${GET_STARTED.map((s, i) => html`
            <div key=${i} className="intro-step">
              <span className="intro-num">${i + 1}</span>
              <div><b>${s.title}</b><p>${s.text}</p></div>
            </div>`)}
        </div>
        <div className="intro-row">
          <span className="intro-label">Built for</span>
          ${["Knowledge bases for AI agents", "Visualization & relationship discovery", "Machine learning experiments"]
            .map((t) => html`<span key=${t} className="chip">${t}</span>`)}
        </div>
      </section>

      <section className="db-picker">
        <h2>Choose a database to explore</h2>
        <p className="db-picker-sub">In four reviewed steps, FLEKHS harvests the knowledge base, and you validate each one; a fifth explores the data through it.</p>
        ${error ? html`<div className="db-empty">Could not reach MongoDB: ${error}</div>`
          : dbs === null ? html`<div className="db-empty">Looking for databases…</div>`
          : !dbs.length ? html`<div className="db-empty">No databases found. Load one into MongoDB, then reload this page.</div>`
          : html`<div className="db-grid">
              ${dbs.map((d, i) => html`
                <button key=${d} className="db-card" style=${{ animationDelay: `${0.25 + i * 0.06}s` }} onClick=${() => onSelect(d)}>
                  <span className="db-icon" aria-hidden="true">
                    <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
                      <ellipse cx="12" cy="5" rx="8" ry="3" /><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5" /><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3" />
                    </svg>
                  </span>
                  <span className="db-text">
                    <span className="db-name">${d}</span>
                    <span className="db-meta">${counts[d] == null ? "…" : `${counts[d]} collection${counts[d] === 1 ? "" : "s"}`}</span>
                  </span>
                  <span className="db-go" aria-hidden="true">→</span>
                </button>`)}
            </div>`}
        <ol className="landing-steps">
          ${STEPS.map((s) => html`<li key=${s.n}><span>${s.n}</span>${s.label}</li>`)}
        </ol>
      </section>
    </main>`;
}

createRoot(document.getElementById("root")).render(html`<${App} />`);
