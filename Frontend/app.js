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
const STEPS = [
  { n: 1, label: "Base Entities" },
  { n: 2, label: "Sub-entities & Containment" },
  { n: 3, label: "Base Associations" },
  { n: 4, label: "Sub-entity Associations" },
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
const RULE_TEXT = {
  similar_field_names: "similar property names",
  field_named_after_target: "property named after the target",
  holder_named_after_target: "sub-entity named after the target",
  values_name_target: "values name the target",
  values_only: "values included, names differ",
  manual: "added by you",
};
const SUB_KIND_TEXT = { object: "nested key-value pairs", array: "list of key-value objects", map: "map: its keys are data" };
const SUB_KIND_BADGE = { object: "object", array: "list", map: "map" };

const pct = (v) => (v === null || v === undefined ? "–" : `${Math.round(v * 100)}%`);
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
// entity names are shown in capitals (MIMICPATIENT.IDENTIFIER); property names keep their case
const disp = (name) => (name || "").toUpperCase();
const lastPart = (name) => name.split(".").pop();
const isWithin = (a, b) => a === b || a.startsWith(`${b}.`);
// which pairs of entities each step relates (same rule as Infer_Schema/pipeline.py)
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
                  target_field: targetField, active: true, strength, origin: "human", rule: "manual",
                  agent_strength: null, overlap: null, target_key_ratio: null, reason: "Added by you." }]));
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
  origin: "structure", reason: `${disp(e.parent)} physically holds ${disp(e.name)} (${SUB_KIND_TEXT[e.kind]}).`,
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
  const [dbs, setDbs] = useState([]);
  const [db, setDb] = useState("");
  const [collections, setCollections] = useState([]);  // every collection in the database
  const [entities, setEntities] = useState([]);        // step 1 working list
  const [state, setState] = useState(null);            // Agent_<db>.Inference_State
  const [structure, setStructure] = useState([]);      // step 2 working copy
  const [slide, setSlide] = useState(1);
  const [slideDir, setSlideDir] = useState(1);
  const [job, setJob] = useState(null);                // {id, step, status, log, error}
  const [editor, setEditor] = useState(null);          // {step, source, target}
  const [expanded, setExpanded] = useState(false);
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

  const step3 = useEdgeSet(state?.step3?.edges, 3);
  const step4 = useEdgeSet(state?.step4?.edges, 4);
  useEffect(() => setStructure(clone(state?.step2?.entities || [])), [state?.step2]);

  useEffect(() => {
    api("/api/databases").then(setDbs);
    const preset = new URLSearchParams(location.search).get("db");   // e.g. /?db=CMIPD
    if (preset) selectDb(preset, true);
  }, []);

  const validatedIn = (s, n) => [1, 2, 3, 4].slice(0, n).every((k) => s?.[`step${k}`]?.source === "human");

  const selectDb = async (name, keepPage = false) => {
    setDb(name); setJob(null); setState(null); setSlideDir(1); setExpanded(false);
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
    const { job_id } = await api("/api/infer", { method: "POST", body: { db_name: db, step } });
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
  const unlocked = Object.fromEntries([1, 2, 3, 4].map((n) => [n, [1, 2, 3, 4].slice(0, n - 1).every((k) => done[k])]));
  const allDone = done[1] && done[2] && done[3] && done[4];
  const goTo = (n) => {
    if (!unlocked[n] || n === slide) return;
    setSlideDir(n > slide ? 1 : -1);
    setSlide(n);
    window.scrollTo({ top: 0 });
  };
  useEffect(() => {    // the open step got locked (e.g. step 1 changed): go back to the last open one
    if (db && !unlocked[slide]) { setSlideDir(-1); setSlide([4, 3, 2, 1].find((n) => unlocked[n])); }
  }, [db, unlocked[slide]]);

  // ---- entities and relationships shown by the matrices and the graph
  const kept = useMemo(() => keptEntities(structure), [structure]);
  const allNodes = useMemo(() => [...kept.values()], [kept]);
  const baseNodes = useMemo(() => allNodes.filter((n) => n.kind === "base"), [allNodes]);
  const containment = useMemo(() => containmentEdges(kept), [kept]);
  const step3ReadOnly = useMemo(() => step3.edges.map((e) => ({ ...e, readonly: true })), [step3.edges]);
  const step4Shown = useMemo(() => [...containment, ...step3ReadOnly, ...step4.edges], [containment, step3ReadOnly, step4.edges]);

  // the graph grows with the steps: what the open step (or the conceptual model page: all of it) has reached.
  // Memoized, so it is only laid out again when its content changes.
  const graphStep = page === "model" && allDone ? 4 : slide;
  const hasStep2 = !!state?.step2;
  const shownGraph = useMemo(() => {
    if (graphStep < 2 || !hasStep2) {
      return { nodes: entities.map((e) => ({ name: e.name, base: e.name, kind: "base", depth: 0, count: e.count })), edges: [] };
    }
    const edges = [...containment, ...(graphStep >= 3 ? step3.edges : []), ...(graphStep >= 4 ? step4.edges : [])];
    return { nodes: allNodes, edges: edges.filter((e) => kept.has(e.source) && kept.has(e.target)) };
  }, [graphStep, hasStep2, entities, allNodes, kept, containment, step3.edges, step4.edges]);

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

  return html`
    <header>
      <${Brand} />
      <div style=${{ flex: 1 }}></div>
      ${db && html`<div className="row"><span className="muted">Database</span>
        <select value=${db} onChange=${(e) => selectDb(e.target.value)}>
          ${dbs.map((d) => html`<option key=${d} value=${d}>${d}</option>`)}
        </select></div>`}
    </header>

    ${!db ? html`
      <div className="card center-card">
        <h2>Select your database</h2>
        <p className="muted">Each collection becomes a base entity. The agent then finds what each entity contains and how the entities relate.</p>
        <select onChange=${(e) => selectDb(e.target.value)} defaultValue="">
          <option value="" disabled>Choose a database…</option>
          ${dbs.map((d) => html`<option key=${d} value=${d}>${d}</option>`)}
        </select>
      </div>` : page === "model" && allDone ? html`
      <${ExpandedGraph} db=${db} nodes=${shownGraph.nodes} edges=${shownGraph.edges}
        title=${"Conceptual Model"} stage=${"Validated in steps 1 to 4"}
        onMinimize=${() => setPage("steps")} minimizeLabel=${"Back to the steps"} />` : html`
      <div className="layout">
        <div className="page-head">
          <h2 className="page-title">Conceptual Model Discovery</h2>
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

        <div className="with-graph">
          <div className="steps-col">
            <div key=${slide} className=${`slide ${slideDir > 0 ? "from-right" : "from-left"}`}>
              ${slide === 1 && html`
                <${Step} n="1" title="Identifying base entities." subtitle="Every collection is a base entity. Validate to proceed." done=${done[1]}>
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
                    <${StructureRulesCard} />
                    <${StructureTree} entities=${structure} setEntities=${setStructure} />
                    <${RelationshipsView} title="Containment adjacency matrix" nodes=${allNodes} edges=${containment}
                      listEdges=${containment} />
                    <${ReviewBar} pending=${pending[2]} validated=${validatedIn(state, 2)} running=${running}
                      onSave=${saveStep2} onRerun=${() => rerun(2, pending[2])} />`}
                </${Step}>`}

              ${slide === 3 && html`
                <${Step} n="3" title="Identifying associative relationships between base entities."
                    subtitle="Validate to proceed." done=${done[3]}>
                  <${InferCard} has=${!!state?.step3} job=${job} step=${3}
                    label="Infer associative relationships between base entities" onInfer=${startInference} />
                  ${state?.step3 && structure.length > 0 && html`
                    <${AssociativeRulesCard} step=${3} rules=${state.step3.rules} />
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
                  <${InferCard} has=${!!state?.step4} job=${job} step=${4}
                    label="Infer associative relationships involving sub-entities" onInfer=${startInference} />
                  ${state?.step4 && structure.length > 0 && html`
                    <${AssociativeRulesCard} step=${4} rules=${state.step4.rules} />
                    ${allNodes.length === baseNodes.length ? html`
                      <div className="card small muted">No sub-entities were kept in step 2, so there is nothing to relate in this step.</div>` : html`
                      <${RelationshipsView} title="Adjacency matrix: all entities" nodes=${allNodes} edges=${step4Shown}
                        listEdges=${step4.edges} editableStep=${4} pendingIds=${step4.pendingIds}
                        onSetLevel=${step4.setLevel} onCellClick=${(source, target) => setEditor({ step: 4, source, target })} />`}
                    <${ReviewBar} pending=${pending[4]} validated=${validatedIn(state, 4)} running=${running}
                      onSave=${saveStep4} onRerun=${() => rerun(4, pending[4])} />`}
                </${Step}>`}

              <div className="slide-nav">
                ${slide > 1 && html`
                  <button className="nav-back" onClick=${() => goTo(slide - 1)}>Previous</button>`}
                <div style=${{ flex: 1 }}></div>
                ${!done[slide] && html`<span className="small muted">Validate step ${slide} to continue.</span>`}
                ${slide < 4 ? html`
                  <button className="primary agent-btn" disabled=${!done[slide]} onClick=${() => goTo(slide + 1)}>Next</button>` : html`
                  <button className="primary agent-btn" disabled=${!allDone} onClick=${() => setPage("model")}
                    title="Show the validated conceptual model full-window">Show conceptual model</button>`}
              </div>
            </div>
          </div>

          <aside className="graph-col">
            ${shownGraph.nodes.length ? html`
              <${GraphCard} title="Relationship Pseudo-Graph" nodes=${shownGraph.nodes} edges=${shownGraph.edges}
                onExpand=${() => setExpanded(true)} />` : html`
              <div className="card muted small graph-placeholder">Select at least one entity in step 1. The Relationship
                Pseudo-Graph shows your entities here and grows with every step.</div>`}
          </aside>
        </div>
      </div>`}

    ${expanded && db && html`<${ExpandedGraph} db=${db} nodes=${shownGraph.nodes} edges=${shownGraph.edges}
        stage=${`Conceptual Model Discovery · step ${slide}`}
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
      <summary>How sub-entities, properties and containment relationships are found</summary>
      <div className="rules-grid">
        <div>
          <h3>Sub-entity or property?</h3>
          <p>The agent samples documents of every base entity and looks at each field's value:</p>
          <ul>
            <li><b>Key-value pairs</b> (a nested object, or a list of objects): a <b>sub-entity</b>, named after its path,
              for example <code>MIMICPATIENT.IDENTIFIER</code>.</li>
            <li><b>Anything else</b> (text, number, date, true / false, a list of plain values): a <b>property</b>.</li>
          </ul>
          <p>Every sub-entity is examined the same way, so sub-entities can hold their own sub-entities, at any depth:
            <code>MIMICPATIENT.IDENTIFIER.TYPE.CODING</code>.</p>
        </div>
        <div>
          <h3><span className="line-swatch orange"></span> Containment relationship · always strong (1)</h3>
          <p>An entity physically holds each of its sub-entities, so containment is certain: always strong, weight
            <b>1</b>, drawn in <b>orange</b>. It runs from the entity to its sub-entity.</p>
          <p>A <b>list</b> sub-entity has one record per list element. A <b>map</b> is an object whose keys are data
            (for example gene names: more than 50 different keys); it is kept whole and not split further.</p>
        </div>
        <div>
          <h3>Editing</h3>
          <ul>
            <li>Untick a sub-entity to drop it, with everything inside it, and its containment relationship.</li>
            <li>Click a property to drop it (struck through) or bring it back. Dropped properties are not compared in steps 3 and 4.</li>
            <li>Use the search box and the expand buttons to find your way in a deep tree.</li>
          </ul>
        </div>
        <div>
          <h3>Validating</h3>
          <ul>
            <li><b>Validate</b> stores what you kept and adds the sub-entities, properties and containment relationships
              to the pseudo-graph. If you changed what is kept, steps 3 and 4 must be inferred again.</li>
            <li><b>Ignore changes and re-infer</b> discards your edits and samples the data again.</li>
          </ul>
        </div>
      </div>
    </details>`;
}

function AssociativeRulesCard({ step, rules }) {
  const r = { name_sim: 0.75, min_overlap: 0.8, min_key_ratio: 0.3, min_distinct: 5, sample_size: 2000,
              large_entity: 200000, weak_weight: 0.5, model: "sentence-transformers/all-MiniLM-L6-v2", ...rules };
  const colour = step === 3 ? "blue" : "violet";
  return html`
    <details className="card rules">
      <summary>How associative relationships (strong and weak) are decided</summary>
      <div className="rules-intro">
        <p>An <b>associative relationship</b> <code>A.f → B.g</code> means "property f of entity A points at a record of
          entity B through property g", like a foreign key. ${step === 3
            ? html`This step compares <b>base entities</b> with each other.`
            : html`This step compares every pair that involves a <b>sub-entity</b>: two sub-entities of the same base entity,
              a sub-entity and another base entity, and sub-entities of two different base entities. An entity is not
              compared with what it contains, since containment already joins them.`}
          Only the properties you kept in step 2 are compared.</p>
        <p><b>A relationship is kept only if every check passes, in this order:</b></p>
        <ol>
          <li><b>B is not a fact table</b>: B has at most ${r.large_entity.toLocaleString()} records.</li>
          <li><b>A.f holds identifiers</b>: text or whole numbers. Decimals (measurements) and true/false (flags) are skipped.</li>
          <li><b>B.g is a key on its own</b>: distinct values ÷ records of B is at least <b>${pct(r.min_key_ratio)}</b>.
            Values shared by many records fail this check, e.g. <code>country = "FRA"</code>, <code>timepoint = "SCR"</code>,
            <code>cohort_name = "NEO"</code>, or <code>patient_id = "001"</code> when it restarts in every center.
            Only single properties are tested, not combinations (center + patient). A combined ID such as
            <code>patient_unique_id</code> already does that job.</li>
          <li><b>Names match</b> (meaning score ≥ <b>${r.name_sim}</b>) and/or <b>values are included</b>
            (≥ <b>${pct(r.min_overlap)}</b> of A.f's values found in B.g): both → <b>strong</b>, one → <b>weak</b>, neither → no link.</li>
          <li><b>Duplicates are removed</b>: one link per pair of properties, and no extra links that repeat a strong one.</li>
        </ol>
        <p>The details of each check are below.</p>
      </div>
      <div className="rules-grid">
        <div>
          <h3>Signal 1 · the names match (semantic)</h3>
          <p>A small open-source model (<code>${r.model}</code>) scores how close two names are in meaning. The names match
            when the best of these scores is at least <b>${r.name_sim}</b>:</p>
          <ul>
            <li>the two property names: <code>subject_id</code> ~ <code>subject_id</code>, <code>patient_unique_id</code> ~ <code>Patient_ID</code></li>
            <li>when g is an identifier (name ending in id, key, code, name or identifier), B's name compared with
              the property name (<code>specimen</code> ~ SPECIMEN), with the sub-entity holding the property
              (<code>managingOrganization.reference</code> ~ ORGANIZATION), or with the type written in the values
              (<code>"Patient/12"</code> ~ PATIENT)</li>
          </ul>
          <p>Words that start every collection name (such as "Mimic") are ignored.</p>
        </div>
        <div>
          <h3>Signal 2 · the values are included</h3>
          <p><b>Overlap</b>: the share of A.f's sampled values (up to ${r.sample_size.toLocaleString()} documents) found among all
            values of B.g. A value also counts when its last part is found: <code>"Patient/12"</code> is included when B.g holds <code>12</code>.</p>
          <p>Only identifiers can point at a record: A.f must hold text or whole numbers (decimals are measurements),
            and B.g must be a <b>key</b>: distinct values ÷ records of B at least <b>${pct(r.min_key_ratio)}</b>. Entities with more than
            ${r.large_entity.toLocaleString()} records are fact tables and are never pointed at.</p>
        </div>
        <div>
          <h3><span className=${`line-swatch ${colour}`}></span> Strong · weight 1</h3>
          <p>Both signals hold: the names match <b>and</b> at least <b>${pct(r.min_overlap)}</b> of the values are included.</p>
          <h3 style=${{ marginTop: 12 }}><span className=${`line-swatch dotted ${colour}`}></span> Weak · weight ${r.weak_weight}</h3>
          <p>Only one signal holds:</p>
          <ul>
            <li>the names match, but fewer than ${pct(r.min_overlap)} of the values are included, or</li>
            <li>at least ${pct(r.min_overlap)} of the values are included, but the names do not match (text values only,
              at least ${r.min_distinct} different ones, since small numbers coincide by chance).</li>
          </ul>
        </div>
        <div>
          <h3>Kept readable, and editable</h3>
          <ul>
            <li>One relationship per pair of properties: when both directions pass, the stronger one stays.</li>
            <li>A property with a strong relationship into B gets no weak ones into B as well, and two properties that
              both point at the same key are not linked to each other (they already join through that key).</li>
            <li>Click a matrix cell, or use the list view, to switch a relationship between <b>Strong</b>, <b>Weak</b>
              and <b>Off</b>, or to add your own. Evidence for the ones you add is measured when you validate.</li>
            ${step === 4 && html`<li>The matrix shows all three kinds: containment (orange), step 3 (blue) and step 4 (violet). Containment and
              step 3 are shown for context and can't be edited here. Use the <b>Show</b> buttons above the matrix to hide or show each kind.</li>`}
          </ul>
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
        <h2>Sub-entities and properties</h2>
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
          <thead><tr><th>From</th><th>To</th><th>Evidence</th><th>Strength</th></tr></thead>
          <tbody>
            ${shown.slice(0, limit).map((e) => html`
              <tr key=${e.id} className=${`${e.active ? "" : "inactive"} ${pendingIds.has(e.id) ? "pending" : ""}`} title=${e.reason || ""}>
                <td><b>${disp(e.source)}</b>${e.kind !== "containment" && html`<br /><code>${e.source_field}</code>`}</td>
                <td><b>${disp(e.target)}</b>${e.kind !== "containment" && html`<br /><code>${e.target_field}</code>`}</td>
                <td className="small">${e.kind === "containment" ? "physically nested" : html`
                  ${RULE_TEXT[e.rule] || "name match"} · overlap <b>${pct(e.overlap)}</b> · key <b>${pct(e.target_key_ratio)}</b>
                  ${e.name_similarity != null && html` · names <b>${e.name_similarity.toFixed(2)}</b>`}`}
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

function Evidence({ e }) {
  if (e.kind === "containment") return null;
  return html`
    <div className="matrix-tip-stats">
      <span>Overlap <b>${pct(e.overlap)}</b></span>
      <span>Target uniqueness <b>${pct(e.target_key_ratio)}</b></span>
      ${e.name_similarity != null && html`<span>Name score <b>${e.name_similarity.toFixed(2)}</b></span>`}
    </div>`;
}

function RelationshipHead({ e, pendingIds }) {
  const kind = relKind(e);
  return html`
    <div>
      <span className=${`badge ${e.active ? e.strength : "off"} b-${kind}`}>${KIND_LABEL[kind]}${kind === "containment" ? "" : ` · ${e.active ? e.strength : "off"}`}</span>
      <code>${fieldLabel(e)}</code>
      <span className="muted"> · ${kind === "containment" ? "physically nested" : RULE_TEXT[e.rule] || "name match"} · ${edgeStatus(e)}${pendingIds.has(e.id) ? " (unsaved)" : ""}</span>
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
            ${e.reason && html`<div className="muted">${e.reason}</div>`}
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
                ${e.reason && html`<div className="small muted">${e.reason}</div>`}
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

function GraphCard({ title, nodes, edges, onExpand, onMinimize, minimizeLabel = "Minimize", full }) {
  const ref = useRef(null);
  const net = useRef(null);

  useEffect(() => {
    const visNodes = nodes.map((n) => {
      const sub = n.depth > 0;
      return {
        id: n.name,
        label: `${disp(sub ? lastPart(n.name) : n.name)}\n${n.count == null ? (sub ? "sub-entity" : "new entity")
          : `${n.count.toLocaleString()} ${sub ? "records" : "docs"}`}`,
        title: disp(n.name), shape: "box", margin: 8,
        color: sub ? { background: "#fde3d3", border: "#eb6834" }
          : { background: (n.count || 0) > 200000 ? "#eaf2fc" : "#ffffff", border: "#2a78d6" },
        shapeProperties: { borderDashes: n.kind === "map" ? [4, 3] : false },
        font: { color: "#0b0b0b", size: sub ? 12 : 14 },
      };
    });
    // several relationships between the same two entities fan out as curves
    const active = edges.filter((e) => e.active);
    const groups = new Map();
    for (const e of active) {
      const k = [e.source, e.target].sort().join("|");
      groups.set(k, [...(groups.get(k) || []), e]);
    }
    const links = active.map((e) => {
      const group = groups.get([e.source, e.target].sort().join("|"));
      const i = group.indexOf(e);
      const kind = relKind(e);
      const cw = (i % 2 === 0) !== (e.source > e.target);
      return {
        id: e.id, from: e.source, to: e.target, arrows: "to",
        label: kind === "containment" ? "" : fieldLabel(e),
        title: `${cap(KIND_LABEL[kind])} · ${edgeStatus(e)}\n${e.reason || ""}`,
        color: { color: COLORS[kind][e.origin === "human" ? "human" : "agent"] },
        width: kind === "containment" ? 2 : 2.5,
        dashes: e.strength === "strong" ? false : [3, 5],
        font: { size: 11, color: "#52514e", strokeWidth: 3, strokeColor: "#fcfcfb" },
        smooth: group.length === 1 ? { type: "dynamic" }
          : { type: cw ? "curvedCW" : "curvedCCW", roundness: 0.12 + 0.14 * Math.floor(i / 2) },
      };
    });
    const data = { nodes: new vis.DataSet(visNodes), edges: new vis.DataSet(links) };
    if (!net.current) {
      net.current = new vis.Network(ref.current, data, {
        physics: { solver: "forceAtlas2Based", forceAtlas2Based: { springLength: 140 }, stabilization: { iterations: 250 } },
        interaction: { hover: true },
      });
    } else {
      net.current.setData(data);
    }
  }, [nodes, edges]);

  useEffect(() => {    // re-fit when the card is resized (never zooms in beyond 100%)
    if (!ref.current || !window.ResizeObserver) return;
    let t;
    const ro = new ResizeObserver(() => { clearTimeout(t); t = setTimeout(() => net.current?.fit({ maxZoomLevel: 1 }), 150); });
    ro.observe(ref.current);
    return () => { clearTimeout(t); ro.disconnect(); };
  }, []);

  return html`
    <div className=${`card ${full ? "graph-card-full" : ""}`}>
      <div className="card-head">
        <h2>${title}</h2>
        ${onExpand && html`<button className="expand-btn" onClick=${onExpand} title="Show the graph full-window">Expand</button>`}
        ${onMinimize && html`<button className="expand-btn" onClick=${onMinimize} title="Back to the steps (Esc)">${minimizeLabel}</button>`}
      </div>
      <div className=${`graph ${full ? "graph-full" : ""}`} ref=${ref}></div>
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

function Brand() {
  return html`
    <div className="brand">
      <img className="brand-logo" src="/images/data_facile.png" alt="DataFacile logo" />
      <div className="brand-text">
        <h1>DataFacile</h1>
        <div className="brand-tagline">Conceptual model discovery for NoSQL databases through <span className="accent">Pseudo-Graph</span> based Explanations</div>
      </div>
    </div>`;
}

createRoot(document.getElementById("root")).render(html`<${App} />`);
