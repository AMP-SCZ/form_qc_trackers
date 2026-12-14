"""Calculated Fields tab for the FormQC Analytics Portal.

Reads the "Calculated Fields" tab of each network's V2 tracker and shows
the open mismatches in two views:

  By form         form -> calculated field -> every participant with it
  By participant  participant -> every calculated field that mismatches

Each tracker row is one participant + visit + form and packs several
fields into its cells ("field: value" blocks separated by a blank line,
or "field : text | field : text" for Flags / Translations). Rows are
split here into one record per field.

These flags are NOT added to the main flag counts.

SECURITY: Generated HTML contains participant-level QC data.
Store and share only in an approved, access-controlled location.
"""

import json
import re
from collections import Counter

import pandas as pd

from analyze_flags.qc_dashboard import participant_qc_tab as pqc


SHEET = "Calculated Fields"
FALSY = {"", "false", "0", "no", "f", "nan", "none", "nat"}


def _filled(value):
    return pqc.clean(value).lower() not in FALSY


def _flag_fields(flags_text):
    """'f1 : msg | f2 : msg' -> ['f1', 'f2'] (in order)."""
    fields = []
    for item in pqc.clean(flags_text).split(" | "):
        name = item.split(":", 1)[0].strip()
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) and name not in fields:
            fields.append(name)
    return fields


def _split_by_field(text, fields):
    """'f1: a\\n\\nf2: b' -> {'f1': 'a', 'f2': 'b'}.

    Only the field names from the Flags column count as block starts,
    so a value that itself contains ': ' or single newlines is kept whole.
    """
    text = pqc.clean(text)
    if not text or not fields:
        return {}
    names = "|".join(re.escape(f) for f in sorted(fields, key=len, reverse=True))
    matches = list(re.finditer(rf"(?:^|\n\n)({names})[ ]?:[ ]?", text))
    if not matches:
        return {fields[0]: text} if len(fields) == 1 else {}
    out = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        out[match.group(1)] = text[match.end():end].strip()
    return out


def _col(frame, name):
    return frame[name] if name in frame.columns else pd.Series([""] * len(frame))


_VAR_RE = re.compile(r"\[([A-Za-z][A-Za-z0-9_]*)(?:\([^)]*\))?\]")
_EVENT_RE = re.compile(r"_arm_\d+$")


def _formula_variables(formula):
    """Variables a REDCap formula uses, in order ([event] names skipped)."""
    seen = []
    for name in _VAR_RE.findall(formula or ""):
        name = name.lower()
        if not _EVENT_RE.search(name) and name not in seen:
            seen.append(name)
    return seen


def _parse_inputs(text, labels):
    """'var = value - short label...' lines -> {var: value}.

    The value itself can contain ' - ' (e.g. '4 (4 - Marked)'), so the
    split point is the ' - ' after which the full label starts.
    """
    values = {}
    for line in pqc.clean(text).split("\n"):
        match = re.match(r"\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
        if not match:
            continue
        name, rest = match.group(1).lower(), match.group(2)
        label = labels.get(name, "")
        value = rest
        if label:
            for cut in [m.start() for m in re.finditer(" - ", rest)]:
                tail = rest[cut + 3:].rstrip(". ").rstrip("\u2026")
                if tail and label.startswith(tail[:40]):
                    value = rest[:cut]
                    break
        values[name] = value.strip()
    return values


def read_network(path, network):
    """Open calculated-field mismatches, one dict per field, plus the
    logic of each field: REDCap formula, readable formula and the
    variables it uses with their meanings."""
    try:
        frame = pd.read_excel(path, sheet_name=SHEET, dtype=str)
    except ValueError:                    # tracker has no such tab
        return [], {}
    frame = frame.fillna("")

    open_rows = ~(_col(frame, "Date Resolved").map(_filled)
                  | _col(frame, "Manually Resolved").map(_filled)
                  | _col(frame, "Currently Resolved").map(_filled))
    frame = frame[open_rows.values]

    # Meanings of every variable seen anywhere in the tab.
    labels = {}
    for text in _col(frame, "Translations"):
        for name, label in pqc.parse_translations(text).items():
            labels.setdefault(name, label)

    records, logic = [], {}
    for row in frame.to_dict("records"):
        fields = _flag_fields(row.get("Flags", ""))
        if not fields:
            continue
        cells = {name: _split_by_field(row.get(name, ""), fields) for name in (
            "Stored Value", "Expected Value", "Action", "Inputs Used",
            "Formula (readable)", "REDCap Formula", "Mismatch Type")}
        subject = pqc.clean(row.get("Participant", ""))
        for field in fields:
            key = field.lower()
            if key not in logic:
                redcap = cells["REDCap Formula"].get(field, "")
                logic[key] = {
                    "label": labels.get(key, ""),
                    "redcap": redcap,
                    "readable": cells["Formula (readable)"].get(field, ""),
                    "vars": [[v, labels.get(v, "")]
                             for v in _formula_variables(redcap)],
                }
            records.append({
                "p": subject,
                "site": pqc.site_for_subject(subject, network),
                "cohort": pqc.cohort_label(row.get("Cohort", "")),
                "tp": pqc.clean(row.get("Timepoint", "")),
                "form": pqc.clean(row.get("Form", "")),
                "field": key,
                "stored": cells["Stored Value"].get(field, ""),
                "expected": cells["Expected Value"].get(field, ""),
                "action": cells["Action"].get(field, ""),
                "inputs": _parse_inputs(cells["Inputs Used"].get(field, ""), labels),
                "type": cells["Mismatch Type"].get(field, ""),
                "days": pqc.clean(row.get("Days Since Detected", "")),
                "priority": _filled(row.get("Priority Item", "")),
            })
    return records, logic


def build_page(workbooks, recruited=None):
    recruited_set = (None if recruited is None
                     else {str(s).strip().upper() for s in recruited})
    data = {}
    for network, path in workbooks.items():
        records, logic = read_network(path, network)
        if recruited_set is not None:
            for record in records:
                record["rec"] = record["p"].upper() in recruited_set
        data[network] = {"records": records, "logic": logic}
        fields = Counter(r["field"] for r in records)
        print(f"Calculated Fields tab: {network} {len(records):,} open "
              f"mismatches, {len({r['p'] for r in records}):,} participants, "
              f"{len(fields):,} fields", flush=True)
    payload = json.dumps(
        {"networks": data, "recruitment_available": recruited is not None},
        separators=(",", ":")).replace("</", "<\\/")
    return (PAGE_HTML + "<script>const CF_DATA = " + payload + ";</script>"
            + PAGE_JS)


def add_tab(portal_html, workbooks, recruited=None):
    """Add the tab as the last portal tab (after any existing ones)."""
    if 'id="portal-calcfields"' in portal_html:
        raise ValueError("Calculated Fields tab already inserted")

    buttons = list(re.finditer(
        r'<button\b[^>]*data-target=["\']portal-[^"\']+["\'][^>]*>[\s\S]*?</button>',
        portal_html, re.IGNORECASE))
    if not buttons:
        raise ValueError("Cannot locate portal navigation buttons")
    position = buttons[-1].end()
    portal_html = (portal_html[:position]
                   + '\n<button type="button" data-target="portal-calcfields">'
                   'Calculated Fields</button>' + portal_html[position:])

    ends = list(re.finditer(
        r'(</div>\s*<div\s+id=["\']tip["\']\s+role=["\']tooltip["\']\s*></div>)',
        portal_html, re.IGNORECASE))
    if len(ends) != 1:
        raise ValueError("Cannot locate portal closing wrapper")
    page = ('<div id="portal-calcfields" class="portal-page" hidden>\n'
            + build_page(workbooks, recruited) + '\n</div>\n')
    position = ends[0].start()
    return portal_html[:position] + page + portal_html[position:]


def safe_add_tab(portal_html, workbooks, recruited=None, issues=None):
    """Like add_tab, but a problem never stops the portal from building."""
    try:
        return add_tab(portal_html, workbooks, recruited)
    except Exception as error:            # noqa: BLE001
        message = f"Calculated Fields tab skipped: {error}"
        print(message, flush=True)
        if issues is not None:
            issues.append(message)
        return portal_html


# ==============================================
# HTML / CSS / JAVASCRIPT
# ==============================================

PAGE_HTML = r'''
<section class="card cf-section">
  <h2>Calculated Fields</h2>
  <p class="note">
    Calculated fields whose stored value does not match what the current
    data dictionary formula gives. One row per mismatch. These are not part
    of the main flag numbers. Click a row to see its formula and variables.
  </p>
  <div class="cf-toolbar">
    <div class="cf-group" id="cf-networks">
      <button type="button" data-network="PRONET" class="selected">ProNET</button>
      <button type="button" data-network="PRESCIENT">PRESCIENT</button>
    </div>
    <div class="cf-group" id="cf-views">
      <button type="button" data-view="form" class="selected">By form</button>
      <button type="button" data-view="participant">By participant</button>
    </div>
    <select id="cf-site"></select>
    <select id="cf-form"></select>
    <select id="cf-field"></select>
    <input id="cf-search" type="search" placeholder="Search participant, field or meaning">
    <label class="cf-toggle" id="cf-rec-wrap" hidden>
      <input type="checkbox" id="cf-rec"><span>Recruited participants only</span>
    </label>
  </div>
  <div id="cf-tiles" class="cf-tiles"></div>
  <div class="cf-charts">
    <div class="cf-chart" id="cf-chart-forms"></div>
    <div class="cf-chart" id="cf-chart-types"></div>
  </div>
  <div class="cf-layout">
    <div class="cf-table-wrap">
      <table class="cf-table" id="cf-table"><thead></thead><tbody></tbody></table>
      <div id="cf-pager" class="cf-pager"></div>
    </div>
    <aside id="cf-detail" class="cf-detail">
      <p class="note">Click a row to see the formula, the variables it uses
      with their meanings, and this participant's values.</p>
    </aside>
  </div>
</section>
<style>
.cf-section {
  --cf-border: var(--border, #dce3eb);
  --cf-surface: var(--surface, #fff);
  --cf-muted: var(--plane, #f5f7fa);
  --cf-text: var(--ink, #263247);
  --cf-secondary: #64748b;
  --cf-blue: #2563eb;
  --cf-select: rgba(37, 99, 235, .10);
  color: var(--cf-text);
}
.cf-toolbar { display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:18px 0; }
.cf-group { display:flex; gap:5px; }
.cf-toolbar button, .cf-toolbar input[type=search], .cf-toolbar select, .cf-pager button {
  font:inherit; font-size:14px; padding:8px 11px; border:1px solid var(--cf-border);
  border-radius:8px; background:var(--cf-surface); color:var(--cf-text); }
.cf-toolbar select { max-width:240px; }
.cf-toolbar button, .cf-pager button { cursor:pointer; }
.cf-toolbar button.selected { background:var(--cf-blue); border-color:var(--cf-blue); color:#fff; }
#cf-search { flex:1; min-width:200px; }
.cf-toggle { display:inline-flex; align-items:center; gap:7px; font-size:13px; cursor:pointer; }
.cf-toggle input { width:16px; height:16px; accent-color:var(--cf-blue); }
.cf-tiles { display:flex; flex-wrap:wrap; gap:12px; margin-bottom:14px; }
.cf-tile { border:1px solid var(--cf-border); border-radius:10px; padding:10px 16px;
  background:var(--cf-surface); min-width:140px; }
.cf-tile b { display:block; font-size:22px; }
.cf-tile span { color:var(--cf-secondary); font-size:13px; }
.cf-charts { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:14px; }
@media (max-width: 1000px) { .cf-charts { grid-template-columns:1fr; } }
.cf-chart { border:1px solid var(--cf-border); border-radius:10px; background:var(--cf-surface);
  padding:12px 14px; }
.cf-chart h4 { margin:0 0 2px; font-size:14px; }
.cf-chart .cf-hint { font-size:12px; color:var(--cf-secondary); margin-bottom:10px; }
.cf-bar-row { display:grid; grid-template-columns:minmax(120px, 38%) 1fr 56px; gap:8px;
  align-items:center; padding:3px 4px; border-radius:6px; font-size:13px; }
.cf-bar-row.clickable { cursor:pointer; }
.cf-bar-row.clickable:hover { background:var(--cf-muted); }
.cf-bar-row.active { background:var(--cf-select); }
.cf-bar-label { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.cf-bar-track { height:14px; background:var(--cf-muted); border-radius:4px; overflow:hidden; }
.cf-bar { height:100%; background:var(--cf-blue); border-radius:4px; min-width:2px; }
.cf-bar.alt { background:#0e9384; }
.cf-bar-num { text-align:right; font-variant-numeric:tabular-nums; }
.cf-more-note { font-size:12px; color:var(--cf-secondary); margin-top:6px; }
.cf-layout { display:grid; grid-template-columns:minmax(0, 1fr) 400px; gap:14px; align-items:start; }
@media (max-width: 1250px) { .cf-charts { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:14px; }
@media (max-width: 1000px) { .cf-charts { grid-template-columns:1fr; } }
.cf-chart { border:1px solid var(--cf-border); border-radius:10px; background:var(--cf-surface);
  padding:12px 14px; }
.cf-chart h4 { margin:0 0 2px; font-size:14px; }
.cf-chart .cf-hint { font-size:12px; color:var(--cf-secondary); margin-bottom:10px; }
.cf-bar-row { display:grid; grid-template-columns:minmax(120px, 38%) 1fr 56px; gap:8px;
  align-items:center; padding:3px 4px; border-radius:6px; font-size:13px; }
.cf-bar-row.clickable { cursor:pointer; }
.cf-bar-row.clickable:hover { background:var(--cf-muted); }
.cf-bar-row.active { background:var(--cf-select); }
.cf-bar-label { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.cf-bar-track { height:14px; background:var(--cf-muted); border-radius:4px; overflow:hidden; }
.cf-bar { height:100%; background:var(--cf-blue); border-radius:4px; min-width:2px; }
.cf-bar.alt { background:#0e9384; }
.cf-bar-num { text-align:right; font-variant-numeric:tabular-nums; }
.cf-more-note { font-size:12px; color:var(--cf-secondary); margin-top:6px; }
.cf-layout { grid-template-columns:1fr; } }
.cf-table-wrap { overflow:auto; max-height:75vh; border:1px solid var(--cf-border);
  border-radius:10px; background:var(--cf-surface); }
.cf-table { width:100%; border-collapse:collapse; font-size:13px; }
.cf-table th, .cf-table td { text-align:left; vertical-align:top; padding:7px 9px;
  border-bottom:1px solid var(--cf-border); }
.cf-table thead th { position:sticky; top:0; z-index:1; background:var(--cf-muted);
  color:var(--cf-secondary); font-weight:600; white-space:nowrap; cursor:pointer; user-select:none; }
.cf-table thead th.sorted { color:var(--cf-text); }
.cf-table tbody tr { cursor:pointer; }
.cf-table tbody tr:hover { background:var(--cf-muted); }
.cf-table tbody tr.selected { background:var(--cf-select); }
.cf-table tbody tr.cf-new-group td { border-top:2px solid var(--cf-border); }
.cf-mono { font-family:ui-monospace,Menlo,monospace; font-size:12px; }
.cf-nowrap { white-space:nowrap; }
.cf-pre { white-space:pre-line; }
.cf-dim { color:var(--cf-secondary); }
.cf-repeat { color:transparent; }
.cf-meaning { max-width:260px; }
.cf-inputs { max-width:280px; }
.cf-action-cell { max-width:220px; font-size:12px; }
.cf-badge { display:inline-block; font-size:11px; padding:0 6px; border-radius:999px;
  border:1px solid var(--cf-border); color:var(--cf-secondary); margin-left:4px; }
.cf-stored { color:#b42318; }
.cf-expected { color:#067647; }
.cf-pager { display:flex; justify-content:space-between; align-items:center; gap:8px;
  padding:8px 10px; font-size:13px; color:var(--cf-secondary); position:sticky; left:0; }
.cf-detail { border:1px solid var(--cf-border); border-radius:10px; background:var(--cf-surface);
  padding:14px; position:sticky; top:12px; max-height:80vh; overflow:auto; font-size:13px; }
.cf-detail h3 { margin:0 0 2px; font-size:16px; font-family:ui-monospace,Menlo,monospace; }
.cf-detail dl { display:grid; grid-template-columns:auto 1fr; gap:4px 12px; margin:10px 0; }
.cf-detail dt { color:var(--cf-secondary); }
.cf-detail dd { margin:0; }
.cf-sect { font-size:11px; font-weight:600; color:var(--cf-secondary); text-transform:uppercase;
  letter-spacing:.04em; margin:14px 0 5px; }
.cf-formula { white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,Menlo,monospace;
  font-size:12px; background:var(--cf-muted); border:1px solid var(--cf-border); border-radius:8px;
  padding:8px 10px; }
.cf-vars { font-size:12px; }
.cf-vars td, .cf-vars th { padding:5px 6px; }
.cf-vars thead th { position:static; cursor:default; }
</style>
'''

PAGE_JS = r'''
<script>
(function () {
  const PAGE = 100;
  let network = "PRONET", view = "form", page = 0, sortKey = null, sortDir = 1, selected = null;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g,
    (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const fmt = (n) => n.toLocaleString();
  const net = () => CF_DATA.networks[network] || {records: [], logic: {}};
  const logicOf = (f) => (net().logic || {})[f] || {label: "", redcap: "", readable: "", vars: []};
  const labelOf = (f) => logicOf(f).label;
  const blank = (v) => (v === "" || v == null ? "blank" : v);

  if (CF_DATA.recruitment_available) $("cf-rec-wrap").hidden = false;

  const COLS = {
    form:     {title: "Form",        get: (r) => r.form},
    field:    {title: "Field",       get: (r) => r.field},
    meaning:  {title: "Field meaning", get: (r) => labelOf(r.field)},
    p:        {title: "Participant", get: (r) => r.p},
    site:     {title: "Site",        get: (r) => r.site},
    tp:       {title: "Visit",       get: (r) => r.tp},
    stored:   {title: "Stored",      get: (r) => r.stored},
    expected: {title: "Expected",    get: (r) => r.expected},
    inputs:   {title: "Input values", get: (r) => Object.keys(r.inputs || {}).length},
    action:   {title: "Action",      get: (r) => r.action},
  };
  const ORDER = {
    form:        ["form", "field", "meaning", "p", "site", "tp", "stored", "expected", "inputs", "action"],
    participant: ["p", "site", "tp", "form", "field", "meaning", "stored", "expected", "inputs", "action"],
  };
  const GROUP = {form: ["form", "field", "meaning"], participant: ["p", "site", "tp"]};

  function options(sel, values, allLabel) {
    const keep = sel.value;
    sel.innerHTML = `<option value="">${allLabel}</option>` +
      values.map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join("");
    sel.value = values.includes(keep) ? keep : "";
  }

  function fillFilters() {
    const rs = net().records;
    options($("cf-site"), [...new Set(rs.map((r) => r.site))].sort(), "All sites");
    options($("cf-form"), [...new Set(rs.map((r) => r.form))].sort(), "All forms");
    fillFields();
  }

  function fillFields() {
    const form = $("cf-form").value;
    const rs = net().records.filter((r) => !form || r.form === form);
    options($("cf-field"), [...new Set(rs.map((r) => r.field))].sort(), "All fields");
  }

  function filtered(ignoreForm) {
    const site = $("cf-site").value;
    const form = ignoreForm ? "" : $("cf-form").value;
    const field = ignoreForm ? "" : $("cf-field").value;
    const q = $("cf-search").value.trim().toLowerCase();
    const rec = CF_DATA.recruitment_available && $("cf-rec").checked;
    return net().records.filter((r) =>
      (!site || r.site === site) && (!form || r.form === form) &&
      (!field || r.field === field) && (!rec || r.rec) &&
      (!q || (r.p + " " + r.form + " " + r.field + " " + labelOf(r.field)).toLowerCase().includes(q)));
  }

  function sorted(list) {
    const keys = sortKey ? [sortKey] : [];
    keys.push(...ORDER[view].slice(0, 6));
    const cmp = (a, b) => {
      for (const k of keys) {
        const x = COLS[k].get(a), y = COLS[k].get(b);
        const c = (typeof x === "number" && typeof y === "number")
          ? x - y : String(x).localeCompare(String(y), undefined, {numeric: true});
        if (c) return k === sortKey ? c * sortDir : c;
      }
      return 0;
    };
    return list.slice().sort(cmp);
  }

  function cell(k, r, repeat) {
    const cls = repeat ? " cf-repeat" : "";
    switch (k) {
      case "form": return `<td class="cf-nowrap${cls}">${esc(r.form)}</td>`;
      case "field": return `<td class="cf-mono cf-nowrap${cls}">${esc(r.field)}</td>`;
      case "meaning": return `<td class="cf-meaning cf-dim${cls}">${esc(labelOf(r.field))}</td>`;
      case "p": return `<td class="cf-nowrap${cls}">${esc(r.p)}${r.cohort && !repeat ? `<span class="cf-badge">${esc(r.cohort)}</span>` : ""}</td>`;
      case "site": return `<td class="cf-nowrap${cls}">${esc(r.site)}</td>`;
      case "tp": return `<td class="cf-nowrap${cls}">${esc(r.tp)}</td>`;
      case "stored": return `<td class="cf-mono cf-stored">${esc(blank(r.stored))}</td>`;
      case "expected": return `<td class="cf-mono cf-expected">${esc(blank(r.expected))}</td>`;
      case "inputs": {
        const lines = Object.entries(r.inputs || {}).map(([v, val]) => {
          const meaning = (logicOf(r.field).vars || []).find((x) => x[0] === v);
          return `<span title="${esc(meaning ? meaning[1] : "")}">${esc(v)} = ${esc(blank(val))}</span>`;
        });
        return `<td class="cf-mono cf-inputs cf-pre">${lines.join("\n")}</td>`;
      }
      case "action": return `<td class="cf-action-cell">${esc(r.action)}</td>`;
    }
  }

  function detail(r) {
    const lg = logicOf(r.field);
    let vars = lg.vars || [];
    if (!vars.length) vars = Object.keys(r.inputs || {}).map((v) => [v, ""]);
    const varRows = vars.map(([v, m]) => `<tr><td class="cf-mono">${esc(v)}</td><td>${esc(m)}</td>
      <td class="cf-mono">${esc((r.inputs || {})[v] !== undefined ? blank(r.inputs[v]) : "")}</td></tr>`).join("");
    $("cf-detail").innerHTML = `
      <h3>${esc(r.field)}</h3>
      <div class="cf-dim">${esc(lg.label)}</div>
      <dl>
        <dt>Participant</dt><dd>${esc(r.p)}${r.cohort ? ` <span class="cf-badge">${esc(r.cohort)}</span>` : ""}</dd>
        <dt>Site</dt><dd>${esc(r.site)}</dd>
        <dt>Visit</dt><dd>${esc(r.tp)}</dd>
        <dt>Form</dt><dd>${esc(r.form)}</dd>
        <dt>Stored</dt><dd class="cf-mono cf-stored">${esc(blank(r.stored))}</dd>
        <dt>Expected</dt><dd class="cf-mono cf-expected">${esc(blank(r.expected))}</dd>
        ${r.type ? `<dt>Mismatch</dt><dd>${esc(r.type)}</dd>` : ""}
        <dt>Action</dt><dd>${esc(r.action)}</dd>
        ${r.days ? `<dt>Open for</dt><dd>${esc(r.days)} day(s)</dd>` : ""}
      </dl>
      ${lg.redcap ? `<div class="cf-sect">REDCap formula</div><div class="cf-formula">${esc(lg.redcap)}</div>` : ""}
      ${lg.readable ? `<div class="cf-sect">Formula with labels</div><div class="cf-formula">${esc(lg.readable)}</div>` : ""}
      ${vars.length ? `<div class="cf-sect">Variables in this formula</div>
        <table class="cf-table cf-vars"><thead><tr><th>Variable</th><th>Meaning</th><th>Value</th></tr></thead>
        <tbody>${varRows}</tbody></table>` : ""}`;
  }

  const FORM_BARS = 12;

  function bars(entries, total, opts) {
    const max = entries.length ? entries[0][1] : 1;
    return entries.map(([label, n]) => `<div class="cf-bar-row${opts.click ? " clickable" : ""}${
        label === opts.active ? " active" : ""}" ${opts.click ? `data-form="${esc(label)}"` : ""}
        title="${esc(label)}: ${fmt(n)} (${Math.round(100 * n / (total || 1))}%)">
      <span class="cf-bar-label">${esc(label)}</span>
      <span class="cf-bar-track"><span class="cf-bar${opts.alt ? " alt" : ""}" style="display:block;width:${(100 * n / max).toFixed(1)}%"></span></span>
      <span class="cf-bar-num">${fmt(n)}</span></div>`).join("");
  }

  function countBy(list, key) {
    const c = new Map();
    for (const r of list) { const k = key(r) || "Unspecified"; c.set(k, (c.get(k) || 0) + 1); }
    return [...c.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  }

  // Charts follow the network / site / search / recruited filters.
  // Clicking a form bar picks that form (and filters the table);
  // clicking it again goes back to all forms.
  function renderCharts() {
    const base = filtered(true);
    const form = $("cf-form").value;
    const forms = countBy(base, (r) => r.form);
    $("cf-chart-forms").innerHTML = `<h4>Mismatches by form</h4>
      <div class="cf-hint">Click a form to see its top mismatch types and filter the table.</div>
      ${forms.length ? bars(forms.slice(0, FORM_BARS), base.length, {click: true, active: form}) : '<div class="cf-hint">No data.</div>'}
      ${forms.length > FORM_BARS ? `<div class="cf-more-note">+ ${fmt(forms.length - FORM_BARS)} more forms (${fmt(
        forms.slice(FORM_BARS).reduce((a, x) => a + x[1], 0))} mismatches); pick one from the form filter.</div>` : ""}`;
    const inForm = form ? base.filter((r) => r.form === form) : base;
    const types = countBy(inForm, (r) => r.type);
    $("cf-chart-types").innerHTML = `<h4>Top 5 mismatch types — ${esc(form || "all forms")}</h4>
      <div class="cf-hint">${fmt(inForm.length)} mismatches${types.length > 5 ? `, ${fmt(types.length)} types in total` : ""}.</div>
      ${types.length ? bars(types.slice(0, 5), inForm.length, {alt: true}) : '<div class="cf-hint">No data.</div>'}`;
  }

  function render() {
    renderCharts();
    const list = sorted(filtered());
    $("cf-tiles").innerHTML =
      `<div class="cf-tile"><b>${fmt(list.length)}</b><span>open mismatches</span></div>` +
      `<div class="cf-tile"><b>${fmt(new Set(list.map((r) => r.p)).size)}</b><span>participants</span></div>` +
      `<div class="cf-tile"><b>${fmt(new Set(list.map((r) => r.field)).size)}</b><span>calculated fields</span></div>`;

    const cols = ORDER[view];
    $("cf-table").tHead.innerHTML = "<tr>" + cols.map((k) =>
      `<th data-key="${k}" class="${k === sortKey ? "sorted" : ""}">${COLS[k].title}` +
      `${k === sortKey ? (sortDir > 0 ? " ▲" : " ▼") : ""}</th>`).join("") + "</tr>";

    const pages = Math.max(1, Math.ceil(list.length / PAGE));
    page = Math.min(page, pages - 1);
    const rows = list.slice(page * PAGE, (page + 1) * PAGE);
    const group = GROUP[view];
    // Grouping columns are left blank when they repeat the row above,
    // so each form/field (or participant/visit) reads as one block.
    let prev = null;
    $("cf-table").tBodies[0].innerHTML = rows.map((r, i) => {
      const same = !sortKey && prev && group.every((k) => COLS[k].get(prev) === COLS[k].get(r));
      const newGroup = !sortKey && prev && COLS[group[0]].get(prev) !== COLS[group[0]].get(r);
      prev = r;
      return `<tr data-i="${page * PAGE + i}" class="${newGroup ? "cf-new-group" : ""}${r === selected ? " selected" : ""}">` +
        cols.map((k) => cell(k, r, same && group.includes(k))).join("") + "</tr>";
    }).join("") || `<tr><td colspan="${cols.length}" class="cf-dim">No open mismatches for this selection.</td></tr>`;

    $("cf-pager").innerHTML = list.length > PAGE
      ? `<span>Rows ${fmt(page * PAGE + 1)}–${fmt(Math.min(list.length, (page + 1) * PAGE))} of ${fmt(list.length)}</span>
         <span><button type="button" data-step="-1" ${page ? "" : "disabled"}>Previous</button>
         <button type="button" data-step="1" ${page < pages - 1 ? "" : "disabled"}>Next</button></span>`
      : "";
    render.list = list;
  }

  function reset() { page = 0; render(); }

  $("cf-table").tHead.addEventListener("click", (e) => {
    const th = e.target.closest("th"); if (!th) return;
    const k = th.dataset.key;
    if (sortKey === k) { if (sortDir > 0) sortDir = -1; else { sortKey = null; sortDir = 1; } }
    else { sortKey = k; sortDir = 1; }
    reset();
  });
  $("cf-table").tBodies[0].addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-i]"); if (!tr) return;
    selected = render.list[+tr.dataset.i];
    document.querySelectorAll("#cf-table tbody tr.selected").forEach((x) => x.classList.remove("selected"));
    tr.classList.add("selected");
    detail(selected);
  });
  $("cf-chart-forms").addEventListener("click", (e) => {
    const row = e.target.closest("[data-form]"); if (!row) return;
    const f = row.dataset.form;
    $("cf-form").value = $("cf-form").value === f ? "" : f;
    fillFields(); reset();
  });
  $("cf-pager").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-step]"); if (!b) return;
    page += +b.dataset.step; render();
    document.querySelector(".cf-table-wrap").scrollTop = 0;
  });
  document.querySelectorAll("#cf-networks button").forEach((b) => b.onclick = () => {
    document.querySelectorAll("#cf-networks button").forEach((x) => x.classList.toggle("selected", x === b));
    network = b.dataset.network; selected = null;
    $("cf-detail").innerHTML = '<p class="note">Click a row to see the formula, the variables it uses with their meanings, and this participant’s values.</p>';
    fillFilters(); reset();
  });
  document.querySelectorAll("#cf-views button").forEach((b) => b.onclick = () => {
    document.querySelectorAll("#cf-views button").forEach((x) => x.classList.toggle("selected", x === b));
    view = b.dataset.view; sortKey = null; sortDir = 1; reset();
  });
  $("cf-form").onchange = () => { fillFields(); reset(); };
  ["cf-site", "cf-field", "cf-rec"].forEach((id) => $(id).onchange = reset);
  $("cf-search").oninput = reset;
  fillFilters();
  render();
})();
</script>
'''