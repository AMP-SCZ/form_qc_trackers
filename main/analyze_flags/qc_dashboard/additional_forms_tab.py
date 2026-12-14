import json
import re

from analyze_flags.qc_dashboard import participant_qc_tab as participant_module

def _script_json(value):
    text = json.dumps(value, ensure_ascii=True)
    for old, new in (
        ("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"),
        ("\u2028", "\\u2028"), ("\u2029", "\\u2029"),
    ):
        text = text.replace(old, new)
    return text


def _read_additional(workbooks, dashboard):
    result = {}
    for network, path in workbooks.items():
        # read_network_views returns two lists: (outstanding, manually
        # resolved). This tab shows outstanding flags only.
        people, _resolved = participant_module.read_network_views(
            path, dashboard, network, include_additional=True
        )
        output = []
        for person in people:
            visits = []
            for visit in person["timepoints"]:
                forms = [
                    form for form in visit["forms"]
                    if dashboard.normalize_form_name(form["name"])
                    in dashboard.ADDITIONAL_FORM_KEYS
                ]
                if forms:
                    visits.append({
                        "name": visit["name"],
                        "count": sum(form["count"] for form in forms),
                        "form_count": len(forms),
                        "forms": forms,
                    })
            if visits:
                output.append({
                    "id": person["id"],
                    "site": person["site"],
                    "total": sum(v["count"] for v in visits),
                    "timepoint_count": len(visits),
                    "form_count": len({
                        f["name"] for v in visits for f in v["forms"]
                    }),
                    "timepoints": visits,
                })
        result[network.upper()] = output
    return result


def build_page(workbooks, dashboard):
    
    payload = {
        "records": _read_additional(workbooks, dashboard),
        "sites": {
            "PRONET": [name for name, _ in participant_module.PRONET_SITES],
            "PRESCIENT": [name for name, _ in participant_module.PRESCIENT_SITES],
        },
    }
    return PAGE_HTML.replace(
        "/*__ADDITIONAL_FORMS_DATA__*/", _script_json(payload)
    )


def add_tab(portal_html, workbooks, dashboard):
    if 'id="portal-additional-forms"' in portal_html:
        raise ValueError("Additional Forms tab already inserted")

    nav_pattern = (
        r'(<button\b[^>]*data-target=["\']portal-participants["\']'
        r'[^>]*>[\s\S]*?</button>)'
    )
    found = list(re.finditer(nav_pattern, portal_html, re.IGNORECASE))
    if len(found) != 1:
        raise ValueError("Cannot locate Participant QC Review navigation button")

    button = (
        '<button type="button" '
        'data-target="portal-additional-forms">Additional Forms</button>'
    )
    pos = found[0].end()
    portal_html = portal_html[:pos] + "\n" + button + portal_html[pos:]

    page = (
        '<div id="portal-additional-forms" class="portal-page" hidden>\n'
        + build_page(workbooks, dashboard)
        + "\n</div>"
    )
    end_pattern = (
        r'(</div>\s*<div\s+id=["\']tip["\']\s+'
        r'role=["\']tooltip["\']\s*></div>)'
    )
    ends = list(re.finditer(end_pattern, portal_html, re.IGNORECASE))
    if len(ends) != 1:
        raise ValueError("Cannot locate portal closing wrapper")
    pos = ends[0].start()
    return portal_html[:pos] + page + "\n" + portal_html[pos:]


PAGE_HTML = r'''
<section class="card af-section">
  <h2>Additional Forms</h2>
  <p class="note">Outstanding QC flags from the 17 Additional Forms,
    organized by participant, timepoint and form.</p>
  <section class="af-chart-card">
    <h3>Flag entries by form</h3>
    <p class="af-help">Each bar represents a form. Segments show flags by network. Select a bar to inspect its flags below.</p>
    <div class="af-legend"><span><i class="af-dot af-pronet"></i> ProNET</span><span><i class="af-dot af-prescient"></i> PRESCIENT</span></div>
    <div id="af-chart" class="af-chart"></div>
  </section>
  <section class="af-form-search-card">
    <label for="af-form-search"><strong>Search Additional Forms</strong></label>
    <input id="af-form-search" type="search" placeholder="Search by form name...">
    <div id="af-form-results" class="af-form-results"></div>
    <p id="af-selected-form" class="af-selected-form">All Additional Forms</p>
    <button type="button" id="af-clear-form" class="af-clear-form">Clear form selection</button>
  </section>
  <div class="af-toolbar">
    <div class="af-networks">
      <button type="button" data-network="PRONET" class="selected">ProNET</button>
      <button type="button" data-network="PRESCIENT">PRESCIENT</button>
    </div>
    <select id="af-site" aria-label="Filter participants by site"></select>
    <input id="af-search" type="search" placeholder="Search participant ID...">
    <select id="af-sort" aria-label="Sort participants">
      <option value="flags">Most flags</option>
      <option value="forms">Most forms</option>
      <option value="id">Participant ID</option>
    </select>
  </div>
  <div id="af-summary" class="af-summary"></div>
  <p id="af-count" class="note"></p>
  <div id="af-list"></div>
  <div id="af-pagination" class="af-pagination"></div>
</section>

<style>
.af-section {
  --af-border: var(--border, #dce3eb);
  --af-surface: var(--surface, #fff);
  --af-muted: var(--plane, #f5f7fa);
  --af-text: var(--ink, #263247);
  --af-secondary: #64748b;
  --af-blue: #2563eb;
  color: var(--af-text);
}
.af-chart-card, .af-form-search-card { border:1px solid var(--af-border); border-radius:11px; padding:18px; margin:18px 0; background:var(--af-surface); }
.af-chart-card h3 { margin:0 0 5px; font-size:16px; }
.af-help { color:var(--af-secondary); font-size:13px; margin:0 0 14px; }
.af-legend { display:flex; gap:18px; font-size:12px; color:var(--af-secondary); margin-bottom:12px; }
.af-legend span { display:flex; align-items:center; gap:6px; }
.af-dot { width:10px; height:10px; border-radius:3px; display:inline-block; }
.af-pronet { background:#3977d5; } .af-prescient { background:#e87545; }
.af-chart { display:flex; flex-direction:column; gap:7px; }
.af-chart-row { display:grid; grid-template-columns:minmax(150px, 34%) minmax(90px, 1fr) 110px; gap:12px; align-items:center; width:100%; border:0; background:transparent; color:var(--af-text); padding:4px 0; text-align:left; cursor:pointer; font:inherit; }
.af-chart-row:hover .af-chart-name, .af-chart-row.selected .af-chart-name { color:var(--af-blue); font-weight:700; }
.af-chart-name { font-size:12px; overflow-wrap:anywhere; }
.af-bar-track { height:17px; background:var(--af-muted); border-radius:3px; overflow:hidden; display:flex; }
.af-bar-pronet { background:#3977d5; height:100%; }
.af-bar-prescient { background:#e87545; height:100%; }
.af-chart-total { font-size:11px; color:var(--af-secondary); text-align:right; white-space:nowrap; }
.af-form-search-card label { display:block; margin-bottom:9px; }
#af-form-search { width:100%; box-sizing:border-box; padding:10px 12px; border:1px solid var(--af-border); border-radius:8px; background:var(--af-surface); color:var(--af-text); font:inherit; }
.af-form-results { display:flex; flex-wrap:wrap; gap:7px; margin-top:10px; }
.af-form-result { border:1px solid var(--af-border); border-radius:7px; background:var(--af-muted); color:var(--af-text); padding:7px 10px; cursor:pointer; font:inherit; font-size:12px; }
.af-form-result.selected { border-color:var(--af-blue); color:var(--af-blue); font-weight:700; }
.af-selected-form { margin:12px 0 0; font-size:13px; font-weight:600; }
.af-clear-form { margin-top:8px; border:0; padding:0; background:transparent; color:var(--af-blue); cursor:pointer; font:inherit; font-size:12px; }
.af-toolbar { display:flex; flex-wrap:wrap; align-items:center; gap:12px; margin:20px 0; }
.af-networks { display:flex; gap:5px; }
.af-toolbar button, .af-toolbar input, .af-toolbar select, .af-pagination button {
  font:inherit; padding:10px 12px; border:1px solid var(--af-border);
  border-radius:8px; background:var(--af-surface); color:var(--af-text);
}
.af-toolbar button, .af-pagination button { cursor:pointer; }
.af-toolbar button.selected { background:var(--af-blue); color:white; border-color:var(--af-blue); }
#af-search { flex:1; min-width:180px; }
#af-site { max-width:245px; }
.af-summary { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin:20px 0; }
.af-stat { border:1px solid var(--af-border); border-radius:10px; padding:15px; background:var(--af-surface); }
.af-stat-label { color:var(--af-secondary); font-size:12px; margin-bottom:7px; }
.af-stat-value { font-size:23px; font-weight:700; }
.af-participant { border:1px solid var(--af-border); border-radius:11px; margin:11px 0; background:var(--af-surface); overflow:hidden; }
.af-participant > summary { cursor:pointer; padding:16px; }
.af-heading, .af-visit-title { display:flex; justify-content:space-between; align-items:center; gap:12px; }
.af-participant-id { font-weight:700; overflow-wrap:anywhere; }
.af-meta, .af-visit-count { font-size:12px; color:var(--af-secondary); text-align:right; }
.af-inner { padding:12px; border-top:1px solid var(--af-border); background:var(--af-muted); }
.af-timepoint { background:var(--af-surface); border:1px solid var(--af-border); border-radius:9px; margin-bottom:10px; overflow:hidden; }
.af-timepoint > summary { cursor:pointer; padding:14px; }
.af-chips { display:flex; flex-wrap:wrap; gap:7px; margin-top:9px; }
.af-chip { font-size:12px; background:var(--af-muted); border:1px solid var(--af-border); border-radius:6px; padding:5px 8px; }
.af-visit-content { padding:10px; border-top:1px solid var(--af-border); }
.af-form { border:1px solid var(--af-border); border-radius:8px; margin:8px 0; background:var(--af-surface); overflow:hidden; }
.af-form > summary { cursor:pointer; padding:13px; font-size:13px; font-weight:600; overflow-wrap:anywhere; }
.af-flags { padding:4px 14px 12px; border-top:1px solid var(--af-border); }
.af-flag { padding:14px 0; border-bottom:1px solid var(--af-border); }
.af-flag:last-child { border-bottom:none; }
.af-field-grid { display:grid; grid-template-columns:minmax(125px,1fr) minmax(0,2fr); gap:14px; margin-bottom:10px; }
.af-label { display:block; font-size:10px; font-weight:700; letter-spacing:.07em; text-transform:uppercase; color:var(--af-secondary); margin-bottom:5px; }
.af-variable { font-size:12px; font-weight:600; overflow-wrap:anywhere; }
.af-translation { font-size:13px; line-height:1.5; font-weight:500; overflow-wrap:anywhere; }
.af-unavailable { color:var(--af-secondary); font-size:12px; font-style:italic; }
.af-flag-message { background:var(--af-muted); border-radius:7px; padding:11px 12px; }
.af-issue-text { font-size:13px; line-height:1.55; white-space:pre-wrap; overflow-wrap:anywhere; }
.af-pagination { display:flex; align-items:center; justify-content:center; gap:12px; margin-top:18px; }
.af-pagination button:disabled { opacity:.4; cursor:default; }
@media (max-width:650px) {
  .af-summary { grid-template-columns:1fr; }
  .af-field-grid { grid-template-columns:1fr; }
  .af-heading, .af-visit-title { align-items:flex-start; }
}
</style>

<script>
(function () {
  "use strict";
  const payload = /*__ADDITIONAL_FORMS_DATA__*/;
  const data = payload.records || {};
  const sites = payload.sites || {};
  const root = document.getElementById("portal-additional-forms");
  if (!root) return;

  const participantSearch = root.querySelector("#af-search");
  const formSearch = root.querySelector("#af-form-search");
  const formResults = root.querySelector("#af-form-results");
  const selectedFormLabel = root.querySelector("#af-selected-form");
  const clearFormButton = root.querySelector("#af-clear-form");
  const chart = root.querySelector("#af-chart");
  const siteSelect = root.querySelector("#af-site");
  const sort = root.querySelector("#af-sort");
  const summary = root.querySelector("#af-summary");
  const count = root.querySelector("#af-count");
  const list = root.querySelector("#af-list");
  const pagination = root.querySelector("#af-pagination");
  let network = "PRONET";
  let selectedForm = "";
  let page = 0;
  const pageSize = 50;

  function el(tag, cls, value) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (value !== undefined) node.textContent = String(value);
    return node;
  }
  function allPeople() {
    return [...(data.PRONET || []).map(p => ({...p, network:"PRONET"})),
            ...(data.PRESCIENT || []).map(p => ({...p, network:"PRESCIENT"}))];
  }
  function aggregateForms() {
    const totals = new Map();
    allPeople().forEach(person => person.timepoints.forEach(visit => visit.forms.forEach(form => {
      const key = form.name;
      if (!totals.has(key)) totals.set(key, {name:key, PRONET:0, PRESCIENT:0, total:0});
      const item = totals.get(key);
      item[person.network] += Number(form.count || 0);
      item.total += Number(form.count || 0);
    })));
    return [...totals.values()].sort((a,b) => b.total-a.total || a.name.localeCompare(b.name));
  }
  const formTotals = aggregateForms();

  function populateSites() {
    siteSelect.replaceChildren();
    const all = el("option", "", "All Sites"); all.value = ""; siteSelect.append(all);
    (sites[network] || []).forEach(name => { const o=el("option","",name); o.value=name; siteSelect.append(o); });
    if ((data[network] || []).some(p => p.site === "Unmapped")) {
      const o=el("option","","Unmapped (prefix not configured)"); o.value="Unmapped"; siteSelect.append(o);
    }
    siteSelect.value = "";
  }
  function selectForm(name) {
    selectedForm = name;
    page = 0;
    selectedFormLabel.textContent = name ? "Showing flags for: " + name : "All Additional Forms";
    renderChart(); renderFormResults(); renderParticipants();
  }
  function renderChart() {
    chart.replaceChildren();
    const q = formSearch.value.trim().toLowerCase();
    const matches = formTotals.filter(f => !q || f.name.toLowerCase().includes(q));
    const max = Math.max(1, ...matches.map(f => f.total));
    if (!matches.length) { chart.append(el("p","af-help","No forms match your search.")); return; }
    matches.forEach(f => {
      const row = el("button", "af-chart-row" + (selectedForm === f.name ? " selected" : ""));
      row.type = "button"; row.title = f.name + ": ProNET " + f.PRONET + ", PRESCIENT " + f.PRESCIENT;
      row.append(el("span","af-chart-name",f.name));
      const track = el("span","af-bar-track");
      const blue = el("span","af-bar-pronet"); blue.style.width = (100*f.PRONET/max) + "%";
      const orange = el("span","af-bar-prescient"); orange.style.width = (100*f.PRESCIENT/max) + "%";
      track.append(blue,orange); row.append(track);
      row.append(el("span","af-chart-total",f.total.toLocaleString() + " flags"));
      row.addEventListener("click", () => { selectForm(selectedForm === f.name ? "" : f.name); });
      chart.append(row);
    });
  }
  function renderFormResults() {
    formResults.replaceChildren();
    const q = formSearch.value.trim().toLowerCase();
    const matches = formTotals.filter(f => !q || f.name.toLowerCase().includes(q)).slice(0,30);
    matches.forEach(f => {
      const b=el("button","af-form-result" + (selectedForm===f.name ? " selected":""),f.name + " (" + f.total + ")");
      b.type="button"; b.addEventListener("click",()=>{ formSearch.value=f.name; selectForm(f.name); });
      formResults.append(b);
    });
    if (!matches.length) formResults.append(el("span","af-help","No matching forms found."));
  }
  function buildParticipantBody(person, visits) {
    const body = el("div","af-inner");
    visits.forEach(visit => {
      const visitCard=el("details","af-timepoint"), visitHeader=el("summary"), title=el("div","af-visit-title");
      title.append(el("strong","",visit.name),el("span","af-visit-count",visit.count+" flags | "+visit.forms.length+" forms"));
      visitHeader.append(title);
      const chips=el("div","af-chips");
      visit.forms.forEach(f=>chips.append(el("span","af-chip",f.name+": "+f.count)));
      visitHeader.append(chips); visitCard.append(visitHeader);
      const content=el("div","af-visit-content");
      visit.forms.forEach(form=>{
        const formCard=el("details","af-form"), flags=el("div","af-flags");
        formCard.append(el("summary","",form.name+" — "+form.count+" flags"));
        form.flags.forEach(flag=>{
          const flagCard=el("div","af-flag"), grid=el("div","af-field-grid"), variable=el("div"), translation=el("div");
          variable.append(el("span","af-label","Variable"),el("div","af-variable",flag.variable||"Not specified"));
          translation.append(el("span","af-label","Question / Translation"),el("div",flag.translation?"af-translation":"af-unavailable",flag.translation||"Description unavailable in tracker"));
          grid.append(variable,translation); flagCard.append(grid);
          const message=el("div","af-flag-message");
          message.append(el("span","af-label","QC Flag"),el("div","af-issue-text",flag.message||"No flag message supplied"));
          flagCard.append(message); flags.append(flagCard);
        });
        formCard.append(flags); content.append(formCard);
      });
      visitCard.append(content); body.append(visitCard);
    });
    return body;
  }
  function renderParticipants() {
    const all=data[network]||[], site=siteSelect.value, siteScoped=all.filter(p=>!site||p.site===site);
    const q=participantSearch.value.trim().toLowerCase();
    const records=siteScoped.map(person=>{
      const visits=person.timepoints.map(v=>({...v,forms:v.forms.filter(f=>!selectedForm||f.name===selectedForm)})).filter(v=>v.forms.length);
      return {...person,timepoints:visits,total:visits.reduce((n,v)=>n+v.count,0),timepoint_count:visits.length,form_count:new Set(visits.flatMap(v=>v.forms.map(f=>f.name))).size};
    }).filter(p=>p.timepoints.length && p.id.toLowerCase().includes(q));
    records.sort((a,b)=>sort.value==="id"?a.id.localeCompare(b.id):sort.value==="forms"?b.form_count-a.form_count||b.total-a.total:b.total-a.total||b.form_count-a.form_count);
    const pages=Math.max(1,Math.ceil(records.length/pageSize)); page=Math.max(0,Math.min(page,pages-1));
    const totalFlags=siteScoped.reduce((n,p)=>n+p.timepoints.reduce((m,v)=>m+v.forms.filter(f=>!selectedForm||f.name===selectedForm).reduce((k,f)=>k+f.count,0),0),0);
    const peopleWithFlags=siteScoped.filter(p=>p.timepoints.some(v=>v.forms.some(f=>!selectedForm||f.name===selectedForm))).length;
    const affectedForms=new Set(siteScoped.flatMap(p=>p.timepoints.flatMap(v=>v.forms.filter(f=>!selectedForm||f.name===selectedForm).map(f=>f.name)))).size;
    summary.replaceChildren();
    [["Participants with flags",peopleWithFlags],["Outstanding review flags",totalFlags],["Additional Forms affected",affectedForms]].forEach(([label,value])=>{const card=el("div","af-stat");card.append(el("div","af-stat-label",label),el("div","af-stat-value",value.toLocaleString()));summary.append(card);});
    count.textContent=records.length.toLocaleString()+" matching participants in "+network+(selectedForm?" for "+selectedForm:"");
    list.replaceChildren();
    records.slice(page*pageSize,(page+1)*pageSize).forEach(person=>{
      const card=el("details","af-participant"),header=el("summary"),heading=el("div","af-heading");
      heading.append(el("span","af-participant-id",person.id),el("span","af-meta",person.total+" flags | "+person.timepoint_count+" timepoints | "+person.site));
      header.append(heading); card.append(header);
      let built=false; card.addEventListener("toggle",()=>{if(card.open&&!built){built=true;card.append(buildParticipantBody(person,person.timepoints));}});
      list.append(card);
    });
    if(!records.length) list.append(el("p","note",selectedForm?"No flags for this form match the current network, site and participant filters.":"No Additional Form flags match this selection."));
    pagination.replaceChildren();
    const prev=el("button","","Previous");prev.disabled=page===0;prev.addEventListener("click",()=>{page--;renderParticipants();});
    const next=el("button","","Next");next.disabled=page>=pages-1;next.addEventListener("click",()=>{page++;renderParticipants();});
    pagination.append(prev,el("span","","Page "+(page+1)+" of "+pages),next);
  }
  root.querySelectorAll(".af-networks button").forEach(button=>button.addEventListener("click",()=>{
    network=button.dataset.network;page=0;participantSearch.value="";
    root.querySelectorAll(".af-networks button").forEach(item=>item.classList.toggle("selected",item===button));
    populateSites();renderParticipants();
  }));
  siteSelect.addEventListener("change",()=>{page=0;renderParticipants();});
  participantSearch.addEventListener("input",()=>{page=0;renderParticipants();});
  sort.addEventListener("change",()=>{page=0;renderParticipants();});
  formSearch.addEventListener("input",()=>{renderChart();renderFormResults();});
  clearFormButton.addEventListener("click",()=>{formSearch.value="";selectForm("");});
  populateSites();renderChart();renderFormResults();renderParticipants();
})();
</script>
'''


