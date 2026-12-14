"""Participant QC Review tab for the FormQC Analytics Portal.

Network -> Site -> Participant -> Timepoint -> Form -> QC flags.

Uses current V2 trackers. ProNET SCID flags carry a priority badge
(Very high / High / Medium / Low / Unknown) from flag_categories.xlsx
and are listed most important first. No SCID flags are hidden.

Each flag also carries a hidden ID ("key"), used later to attach
site comments and network resolutions to that exact flag.

SECURITY: Generated HTML contains participant-level QC data.
Store and share only in an approved, access-controlled location.
"""

from collections import defaultdict
from pathlib import Path
import hashlib
import json
import re

from analyze_flags.qc_dashboard import flag_categories


PARTICIPANT_COLUMNS = (
    "Participant", "participant", "Participant ID",
    "participant_id", "Participant_ID", "subject", "Subject",
    "subject_id", "Subject ID", "subjectkey", "subject_key",
    "record_id", "Record ID",
)

TIMEPOINT_COLUMNS = (
    "Timepoint", "timepoint", "Time Point", "time_point",
    "Visit", "visit", "Event", "event", "redcap_event_name",
)

# Cohort (CHR / HC), shown as a badge after the participant ID.
COHORT_COLUMNS = ("Cohort", "cohort")


def cohort_label(value):
    """Tidy a tracker cohort value: "CHR", "HC", or "" if unknown."""
    text = clean(value).upper()
    if text in ("", "NAN", "NONE"):
        return ""
    if "CHR" in text:
        return "CHR"
    if text in ("HC", "HEALTHY CONTROL", "HEALTHY CONTROLS", "CONTROL"):
        return "HC"
    return text


TRANSLATION_COLUMNS = (
    "Translations", "translations", "Translation", "translation",
)

# ==============================================
# SITE PREFIXES - FILL IN THE MISSING VALUES
# ==============================================

# Format: (site name, two-letter participant ID prefix)
# MT and NL are confirmed. Other prefixes are placeholders.
# An empty prefix means participants remain Unmapped.

PRONET_SITES = [
    ("Beth Israel", "BI"),
    ("Calgary", "CA"),
    ("Cambridge", "CM"),
    ("Georgia", "GA"),
    ("Hartford", "HA"),
    ("King's College, UK", "KC"),
    ("Madrid, Spain", "MA"),
    ("Montreal, Canada", "MT"),
    ("Mt. Sinai", "SI"),
    ("Munich, Germany", "MU"),
    ("Northwell", "NL"),
    ("Northwestern", "NN"),
    ("Ohio", "OH"),
    ("Oregon", "OR"),
    ("Pavia, Italy", "PV"),
    ("Pittsburgh", "PI"),
    ("Seoul, South Korea", "SL"),
    ("Shanghai, China", "SH"),
    ("Temple", "TE"),
    ("UC Irvine", "IR"),
    ("UCLA", "LA"),
    ("UCSD", "SD"),
    ("UCSF", "SF"),
    ("UNC", "NC"),
    ("University of Pennsylvania", "PA"),
    ("University of Rochester", "UR"),
    ("Washington University", "WU"),
    ("Yale", "YA"),
]

# Add PRESCIENT site names and verified prefixes here.
PRESCIENT_SITES = [
    ("Birmingham, UK", "BM"),
    ("Cologne, Germany", "CG"),
    ("Copenhagen, Denmark", "CP"),
    ("Gwangju, South Korea", "GW"),
    ("Hong Kong", "HK"),
    ("Jena, Germany", "JE"),
    ("Lausanne, Switzerland", "LS"),
    ("Melbourne, Australia", "ME"),
    ("Santiago, Chile", "ST"),
    ("Singapore", "SG"),
]


def clean(value):
    value = "" if value is None else str(value).strip()
    return "" if value.lower() in {"nan", "none", "nat"} else value


def timepoint_sort(value):
    value = clean(value).lower()

    if value in {"baseline", "bl", "screening/baseline"}:
        return (0, 0, value)

    match = re.search(
        r"(?:month|mth|visit|week|timepoint)\s*[-_ ]*(\d+)",
        value,
    )

    return (
        (1, int(match.group(1)), value)
        if match else (2, 0, value)
    )


def parse_translations(value):
    result = {}

    for item in clean(value).split("|"):
        if "=" not in item:
            continue

        variable, description = item.split("=", 1)
        variable = variable.strip().lower()
        description = description.strip()

        if re.fullmatch(r"[a-z][a-z0-9_]*", variable) and description:
            result[variable] = description

    return result


# ==============================================
# FLAG ID
# ==============================================

def flag_key(network, subject, timepoint, form, flag_text):
    """Give one QC flag its own short ID, like a name tag.

    Why: when a site saves a comment, we need to know exactly which
    flag the comment belongs to. A participant's row in the tracker
    can hold several flags, so the participant name alone is not enough.

    How: we combine five details that together describe one flag:
        network      (PRONET or PRESCIENT)
        subject      (participant ID)
        timepoint    (for example, baseline)
        form         (for example, cbc_with_differential)
        flag_text    ("variable : message", as the QC pipeline writes it)

    The same five details always give the same ID, every time the
    dashboard is built. If anything changes (for example, a number in
    the flag message), the ID changes too, because it is a new issue.
    """
    # Put the five details together into one line of text.
    # "\x1f" is an invisible separator character. We use it instead of
    # a space or "|" because those can appear inside flag messages.
    combined = "\x1f".join([
        network.upper(), subject, timepoint, form, flag_text,
    ])

    # Turn that text into a short code (24 letters and numbers).
    # It contains no readable participant information.
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:24]


# ==============================================
# SITE IDENTIFICATION
# ==============================================

def site_config(network):
    return (
        PRONET_SITES
        if network.upper() == "PRONET"
        else PRESCIENT_SITES
    )


def validate_site_config(network):
    prefixes = {}

    for name, prefix in site_config(network):
        if not prefix:
            continue

        prefix = prefix.upper().strip()

        if not re.fullmatch(r"[A-Z]{2}", prefix):
            raise ValueError(
                f"Invalid two-letter prefix for {name}: {prefix}"
            )

        if prefix in prefixes:
            raise ValueError(
                f"Prefix {prefix} assigned to two sites"
            )

        prefixes[prefix] = name

    return prefixes


def site_for_subject(subject, network):
    """Use confirmed two-letter prefixes only."""
    prefix = clean(subject).upper()[:2]

    return validate_site_config(network).get(
        prefix, "Unmapped"
    )


# ==============================================
# READ AND GROUP QC FLAGS
# ==============================================

def resolution_masks(frame, dashboard):
    """Split tracker rows into automatically and manually resolved.

    automatic: the flag disappeared from the data (Date Resolved or
               Currently Resolved filled in) -> hidden from the review.
    manual:    "Manually Resolved" filled in (for example "Y") and not
               automatically resolved -> shown in the "Manually
               resolved" view, so it can be checked and unticked.
    Everything else is outstanding, exactly as before.
    """
    def filled(candidates):
        column = dashboard.first_present(frame.columns, candidates)
        if column is None:
            return frame.index.to_series().map(lambda _: False)
        values = frame[column].astype(str).str.strip().str.lower()
        return ~values.isin(dashboard.FALSY)

    automatic = (
        filled(dashboard.DATE_RESOLVED_COLUMNS)
        | filled(dashboard.CURRENTLY_RESOLVED_COLUMNS)
    )
    manual = filled(dashboard.MANUALLY_RESOLVED_COLUMNS) & ~automatic
    return automatic, manual


def read_network(path, dashboard, network):
    """Outstanding flags only (kept for anything that calls it)."""
    return read_network_views(path, dashboard, network)[0]


def read_network_views(path, dashboard, network, include_additional=False):
    """
    Return two lists, each:
      Participant -> Timepoint -> Form -> Individual flags.

      1. outstanding flags (the normal review, same counts as before)
      2. manually resolved flags (the "Manually resolved" view)

    include_additional:
      True  (default) keep every form, as before. The Additional Forms
            tab calls it this way and picks out its 17 forms itself.
      False leave out the Additional Forms (dashboard.ADDITIONAL_FORM_KEYS).

    ProNET SCID: only Important flags retained.
    All totals are calculated after filtering.
    """

    # Forms to leave out when include_additional is False.
    skipped_forms = (
        set() if include_additional
        else set(getattr(dashboard, "ADDITIONAL_FORM_KEYS", ()))
    )

    prefixes = validate_site_config(network)

    grouped = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    grouped_manual = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    # Participant ID -> cohort (CHR / HC), from the tracker's Cohort column.
    cohorts = {}

    found_main = False

    # ProNET SCID flags per category (printed when the page is built).
    category_counts = defaultdict(int)

    for sheet_name, frame in dashboard.read_tables(str(path)):

        if sheet_name and not dashboard.is_main_report_sheet(
            sheet_name
        ):
            continue

        form_col = dashboard.first_present(
            frame.columns, dashboard.FORM_COLUMNS
        )

        flags_col = dashboard.first_present(
            frame.columns, dashboard.FLAGS_COLUMNS
        )

        if form_col is None or flags_col is None:
            continue

        if not sheet_name:
            report_col = dashboard.first_present(
                frame.columns, dashboard.REPORTS_COLUMNS
            )

            if report_col is not None:
                frame = frame[
                    dashboard.main_report_row_mask(
                        frame[report_col]
                    )
                ]

        found_main = True

        subject_col = dashboard.first_present(
            frame.columns, PARTICIPANT_COLUMNS
        )

        time_col = dashboard.first_present(
            frame.columns, TIMEPOINT_COLUMNS
        )

        translation_col = dashboard.first_present(
            frame.columns, TRANSLATION_COLUMNS
        )

        cohort_col = dashboard.first_present(
            frame.columns, COHORT_COLUMNS
        )

        if subject_col is None or time_col is None:
            raise ValueError(
                f"{Path(path).name}: missing subject/timepoint column: "
                f"{list(frame.columns)}"
            )

        # Hide automatically resolved rows. Keep manually resolved rows,
        # remembering which ones they are.
        automatic, manual = resolution_masks(frame, dashboard)
        frame = frame.loc[~automatic].assign(
            _manually_resolved=manual[~automatic].values
        )

        for row in frame.to_dict("records"):
            is_manual = bool(row.pop("_manually_resolved", False))
            target = grouped_manual if is_manual else grouped

            subject = clean(row.get(subject_col, ""))

            if not subject:
                continue

            # Remember the participant's cohort (CHR / HC).
            if cohort_col and not cohorts.get(subject):
                cohorts[subject] = cohort_label(row.get(cohort_col, ""))

            # The real timepoint and form, exactly as written in the
            # tracker. We use these for the flag ID, because that is
            # what the QC pipeline sees.
            raw_timepoint = clean(row.get(time_col, ""))
            raw_form = clean(row.get(form_col, ""))

            # Friendly labels for the screen. If the tracker cell is
            # empty, show a clear label instead of a blank space.
            timepoint = raw_timepoint or "Unspecified timepoint"
            form = raw_form or "Unspecified form"

            # Leave out Additional Forms if asked (include_additional=False).
            if (skipped_forms
                    and dashboard.normalize_form_name(form) in skipped_forms):
                continue

            # Split the "Flags" cell into separate flags (original line).
            flags = dashboard.explode_specific_flags(
                clean(row.get(flags_col, ""))
            )

            if not flags:
                continue

            translations = parse_translations(
                row.get(translation_col, "")
                if translation_col else ""
            )

            is_scid = (
                network.upper() == "PRONET"
                and dashboard.normalize_form_name(form)
                in dashboard.SCID_FORM_KEYS
            )

            # Go through each flag in this row, one at a time.
            for variable, message, template in flags:

                variable = clean(variable)
                message = clean(message)

                # ProNET SCID only: look up the flag's priority in
                # flag_categories.xlsx (shown as a badge; nothing hidden).
                category = ""
                if is_scid:
                    category = flag_categories.category(variable, message)
                    if not is_manual:
                        category_counts[category] += 1

                # Every flag that was not skipped above (from every
                # form) is added here. NOTE: this line must stay at
                # the same indentation as "if is_scid:", not inside it.
                target[subject][timepoint][form].append({
                    # The flag's ID (name tag), used to attach
                    # comments and resolutions to this exact flag.
                    # It is built from "variable : message", the same
                    # format the QC pipeline uses for each flag.
                    "key": flag_key(
                        network, subject,
                        raw_timepoint, raw_form,
                        f"{variable} : {message}",
                    ),
                    "variable": variable,
                    "translation": translations.get(
                        variable.lower(), ""
                    ),
                    "message": message,
                    # True if "Manually Resolved" is filled in the tracker.
                    "manual": is_manual,
                    # SCID priority (Very high / High / Medium / Low /
                    # Unknown), "" for other forms.
                    "category": category,
                })

    if not found_main:
        raise ValueError(
            f"{Path(path).name}: no usable Main Report found"
        )

    if category_counts:
        summary = ", ".join(
            f"{name} {category_counts[name]:,}"
            for name in flag_categories.CATEGORIES
            if category_counts.get(name))
        print(f"[flag categories] {network} outstanding SCID flags: "
              f"{summary}")

    outstanding = summarise_participants(grouped, prefixes)
    manual = summarise_participants(grouped_manual, prefixes)
    for participant in outstanding + manual:
        participant["cohort"] = cohorts.get(participant["id"], "")
    return outstanding, manual


def summarise_participants(grouped, prefixes):
    """Turn grouped flags into the participant list the page shows."""
    output = []

    for subject, timepoints in grouped.items():
        visits = []

        for timepoint, forms in timepoints.items():

            form_items = [
                {
                    "name": form,
                    "count": len(flags),
                    # Most important first (Very high ... Low, then
                    # Unknown). Flags without a priority keep their order.
                    "flags": sorted(
                        flags,
                        key=lambda flag: (
                            flag_categories.rank(flag["category"])
                            if flag.get("category") else 0
                        ),
                    ),
                }
                for form, flags in forms.items()
                if flags
            ]

            form_items.sort(
                key=lambda x: (
                    -x["count"], x["name"].lower()
                )
            )

            if form_items:
                visits.append({
                    "name": timepoint,
                    "count": sum(
                        f["count"] for f in form_items
                    ),
                    "form_count": len(form_items),
                    "forms": form_items,
                })

        if not visits:
            continue

        visits.sort(
            key=lambda x: timepoint_sort(x["name"])
        )

        output.append({
            "id": subject,
            "site": prefixes.get(
                subject.upper()[:2], "Unmapped"
            ),
            "total": sum(
                v["count"] for v in visits
            ),
            "timepoint_count": len(visits),
            "form_count": len({
                f["name"]
                for v in visits
                for f in v["forms"]
            }),
            "timepoints": visits,
        })

    output.sort(
        key=lambda p: (
            -p["total"],
            -p["form_count"],
            p["id"],
        )
    )

    return output


# ==============================================
# BUILD PARTICIPANT PAGE
# ==============================================

def mark_recruited(records, resolved_records, recruited):
    """Add "recruited": True/False to every participant.

    recruited is a set of recruited participant IDs (from the forms
    database), or None if it could not be loaded.
    """
    if recruited is None:
        return
    recruited = {str(s).strip().upper() for s in recruited}
    for lists in (records, resolved_records):
        for network, participants in lists.items():
            for participant in participants:
                participant["recruited"] = (
                    participant["id"].strip().upper() in recruited
                )

    # A quick sanity line in the console when the dashboard is built.
    for network, participants in records.items():
        found = sum(1 for p in participants if p.get("recruited"))
        print(f"[recruitment] {network}: {found:,} of "
              f"{len(participants):,} participants with outstanding "
              "flags are recruited.")


def mark_status(records, resolved_records, statuses):
    """Add "status": "Active" or "Inactive" to every participant
    (from forms_derived.participant_visit_status).

    Active = month_24 is "Expected". statuses is {participant ID:
    status}, or None if it could not be loaded. Participants not in
    that table (for example, not recruited) are "Inactive".
    """
    if statuses is None:
        return
    for lists in (records, resolved_records):
        for network, participants in lists.items():
            for participant in participants:
                participant["status"] = statuses.get(
                    participant["id"].strip().upper(), "Inactive")

    # A quick sanity line in the console when the dashboard is built.
    for network, participants in records.items():
        counts = {}
        for participant in participants:
            counts[participant["status"]] = (
                counts.get(participant["status"], 0) + 1)
        summary = ", ".join(f"{name} {counts[name]:,}"
                            for name in sorted(counts))
        print(f"[study status] {network} participants with outstanding "
              f"flags: {summary}")


def build_page(workbooks, dashboard, recruited=None, statuses=None):
    records = {}
    resolved_records = {}
    for network, path in workbooks.items():
        records[network], resolved_records[network] = (
            read_network_views(path, dashboard, network)
        )

    mark_recruited(records, resolved_records, recruited)
    mark_status(records, resolved_records, statuses)

    payload = json.dumps(
        {
            "records": records,
            "resolved_records": resolved_records,
            # True when the recruited list could be loaded, so the
            # "Recruited participants only" checkbox can be shown.
            "recruitment_available": recruited is not None,
            # True when study statuses could be loaded, so the badges
            # and the "Study status" filter can be shown.
            "status_available": statuses is not None,
            "sites": {
                "PRONET": [
                    name for name, _ in PRONET_SITES
                ],
                "PRESCIENT": [
                    name for name, _ in PRESCIENT_SITES
                ],
            },
        },
        ensure_ascii=True,
    )

    for old, new in (
        ("<", "\\u003c"),
        (">", "\\u003e"),
        ("&", "\\u0026"),
        ("\u2028", "\\u2028"),
        ("\u2029", "\\u2029"),
    ):
        payload = payload.replace(old, new)

    marker = "/*__PARTICIPANT_DATA__*/"

    if PAGE_HTML.count(marker) != 1:
        raise ValueError(
            "Participant data placeholder missing or repeated"
        )

    return PAGE_HTML.replace(marker, payload)


def add_tab(portal_html, workbooks, dashboard, recruited=None,
            statuses=None):
    """Insert new tab without changing existing portal tabs.

    recruited: optional set of recruited participant IDs. When given,
    the tab gets a "Recruited participants only" checkbox.
    statuses: optional {participant ID: Active/Inactive}.
    When given, each participant gets a status badge and the tab gets
    a "Study status" filter.
    """

    if 'id="portal-participants"' in portal_html:
        raise ValueError(
            "Participant QC Review tab already inserted"
        )

    nav_pattern = (
        r'(<button\b[^>]*'
        r'data-target=["\']portal-prescient["\']'
        r'[^>]*>[\s\S]*?</button>)'
    )

    matches = list(
        re.finditer(
            nav_pattern, portal_html, re.IGNORECASE
        )
    )

    if len(matches) != 1:
        raise ValueError(
            "Cannot locate PRESCIENT portal navigation button"
        )

    button = (
        '<button type="button" '
        'data-target="portal-participants">'
        'Participant QC Review</button>'
    )

    position = matches[0].end()

    portal_html = (
        portal_html[:position]
        + "\n"
        + button
        + portal_html[position:]
    )

    page = (
        '<div id="portal-participants" '
        'class="portal-page" hidden>\n'
        + build_page(workbooks, dashboard, recruited, statuses)
        + '\n</div>'
    )

    end_pattern = (
        r'(</div>\s*'
        r'<div\s+id=["\']tip["\']\s+'
        r'role=["\']tooltip["\']\s*></div>)'
    )

    ends = list(
        re.finditer(
            end_pattern, portal_html, re.IGNORECASE
        )
    )

    if len(ends) != 1:
        raise ValueError(
            "Cannot locate portal closing wrapper"
        )

    position = ends[0].start()

    return (
        portal_html[:position]
        + page
        + "\n"
        + portal_html[position:]
    )


# ==============================================
# HTML / CSS / JAVASCRIPT
# ==============================================

PAGE_HTML = r'''
<section class="card pqc-section">
  <h2>Participant QC Review</h2>

  <p class="note">
    Flags by participant, timepoint and form. Switch between
    outstanding and manually resolved flags with the second dropdown.
    Use the form filter to review only the forms you know (for example
    all PSYCHS forms); the page address then remembers that choice, so
    it can be bookmarked. ProNET SCID flags show their priority, most
    important first.
  </p>

  <div class="pqc-toolbar">

    <div class="pqc-networks">
      <button type="button"
              data-network="PRONET"
              class="selected">ProNET</button>

      <button type="button"
              data-network="PRESCIENT">PRESCIENT</button>
    </div>

    <select id="pqc-site"
            aria-label="Filter participants by site">
    </select>

    <select id="pqc-form"
            aria-label="Show only flags on these forms">
    </select>

    <select id="pqc-view"
            aria-label="Which flags to show">
      <option value="open">Outstanding flags</option>
      <option value="resolved">Manually resolved</option>
    </select>

    <input id="pqc-search"
           type="search"
           placeholder="Search participant ID...">

    <select id="pqc-sort">
      <option value="flags">Most flags</option>
      <option value="forms">Most forms</option>
      <option value="id">Participant ID</option>
    </select>

  </div>

  <div id="pqc-summary" class="pqc-summary"></div>
  <p id="pqc-count" class="note"></p>
  <div id="pqc-list"></div>
  <div id="pqc-pagination" class="pqc-pagination"></div>
</section>

<style>
.pqc-section {
  --pqc-border: var(--border, #dce3eb);
  --pqc-surface: var(--surface, #fff);
  --pqc-muted: var(--plane, #f5f7fa);
  --pqc-text: var(--ink, #263247);
  --pqc-secondary: #64748b;
  --pqc-blue: #2563eb;
  color: var(--pqc-text);
}

.pqc-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
  margin: 20px 0;
}

.pqc-networks {
  display: flex;
  gap: 5px;
}

.pqc-toolbar button,
.pqc-toolbar input,
.pqc-toolbar select,
.pqc-pagination button {
  font: inherit;
  padding: 10px 12px;
  border: 1px solid var(--pqc-border);
  border-radius: 8px;
  background: var(--pqc-surface);
  color: var(--pqc-text);
}

.pqc-toolbar button,
.pqc-pagination button {
  cursor: pointer;
}

.pqc-toolbar button.selected {
  background: var(--pqc-blue);
  color: white;
  border-color: var(--pqc-blue);
}

#pqc-search {
  flex: 1;
  min-width: 180px;
}

.pqc-toggle {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 13px;
  cursor: pointer;
  white-space: nowrap;
}

.pqc-toggle input {
  width: 16px;
  height: 16px;
  margin: 0;
  accent-color: var(--pqc-blue);
  cursor: pointer;
}

#pqc-site {
  max-width: 245px;
}

#pqc-form {
  max-width: 260px;
}

.pqc-summary {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 20px 0;
}

.pqc-stat {
  border: 1px solid var(--pqc-border);
  border-radius: 10px;
  padding: 15px;
  background: var(--pqc-surface);
}

.pqc-stat-label {
  color: var(--pqc-secondary);
  font-size: 12px;
  margin-bottom: 7px;
}

.pqc-stat-value {
  font-size: 23px;
  font-weight: 700;
}

.pqc-participant {
  border: 1px solid var(--pqc-border);
  border-radius: 11px;
  margin: 11px 0;
  background: var(--pqc-surface);
  overflow: hidden;
}

.pqc-participant > summary {
  cursor: pointer;
  padding: 16px;
}

.pqc-heading {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}

.pqc-participant-id {
  font-weight: 700;
  overflow-wrap: anywhere;
}

/* Study status badge next to the participant ID */
.pqc-id-line {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.pqc-status {
  font-size: 11px;
  font-weight: 600;
  padding: 2px 9px;
  border-radius: 999px;
  border: 1px solid transparent;
  white-space: nowrap;
}

.pqc-status-active {
  background: rgba(34, 160, 90, 0.14);
  color: #1d8a4e;
  border-color: rgba(34, 160, 90, 0.35);
}

.pqc-status-inactive {
  background: rgba(120, 120, 130, 0.15);
  color: #6b6b75;
  border-color: rgba(120, 120, 130, 0.35);
}

@media (prefers-color-scheme: dark) {
  .pqc-status-active   { color: #6fd59b; }
  .pqc-status-inactive { color: #b4b4bd; }
}

/* Cohort badge (CHR / HC) right after the participant ID */
.pqc-cohort {
  font-size: 11px;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 6px;
  border: 1px solid var(--pqc-border);
  background: var(--pqc-muted);
  color: var(--pqc-secondary);
  white-space: nowrap;
  letter-spacing: 0.02em;
}

/* Form tabs inside a timepoint: one click shows that form's flags */
.pqc-chip-button {
  font: inherit;
  font-size: 12px;
  color: inherit;
  cursor: pointer;
}
.pqc-chip-button:hover { border-color: var(--pqc-secondary); }
.pqc-chip-button.selected {
  color: #fff;
  background: #2f6fde;
  border-color: #2f6fde;
  font-weight: 600;
}

.pqc-form-panel { padding-top: 4px; }
.pqc-form-panel[hidden] { display: none; }

.pqc-meta {
  font-size: 12px;
  color: var(--pqc-secondary);
  text-align: right;
}

.pqc-inner {
  padding: 12px;
  border-top: 1px solid var(--pqc-border);
  background: var(--pqc-muted);
}

.pqc-timepoint {
  background: var(--pqc-surface);
  border: 1px solid var(--pqc-border);
  border-radius: 9px;
  margin-bottom: 10px;
  overflow: hidden;
}

.pqc-timepoint > summary {
  cursor: pointer;
  padding: 14px;
}

.pqc-visit-title {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  align-items: center;
}

.pqc-visit-count {
  color: var(--pqc-secondary);
  font-size: 12px;
}

.pqc-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin-top: 9px;
}

.pqc-chip {
  font-size: 12px;
  background: var(--pqc-muted);
  border: 1px solid var(--pqc-border);
  border-radius: 6px;
  padding: 5px 8px;
}

.pqc-visit-content {
  padding: 10px;
  border-top: 1px solid var(--pqc-border);
}

.pqc-form {
  border: 1px solid var(--pqc-border);
  border-radius: 8px;
  margin: 8px 0;
  background: var(--pqc-surface);
  overflow: hidden;
}

.pqc-form > summary {
  cursor: pointer;
  padding: 13px;
  font-size: 13px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.pqc-flags {
  padding: 4px 14px 12px;
  border-top: 1px solid var(--pqc-border);
}

/* Inside a form tab: no extra box around the flags */
.pqc-flags.pqc-flags-tab {
  padding: 0 2px;
  border-top: none;
}

.pqc-flag {
  padding: 14px 0;
  border-bottom: 1px solid var(--pqc-border);
}

.pqc-flag:last-child {
  border-bottom: none;
}

.pqc-field-grid {
  display: grid;
  grid-template-columns: minmax(125px,1fr) minmax(0,2fr);
  gap: 14px;
  margin-bottom: 10px;
}

.pqc-label {
  display: block;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: .07em;
  text-transform: uppercase;
  color: var(--pqc-secondary);
  margin-bottom: 5px;
}

.pqc-variable {
  font-size: 12px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.pqc-translation {
  font-size: 13px;
  line-height: 1.5;
  font-weight: 500;
  overflow-wrap: anywhere;
}

.pqc-unavailable {
  color: var(--pqc-secondary);
  font-size: 12px;
  font-style: italic;
}

/* SCID priority badge, next to "QC FLAG" */
.pqc-flag-label-line {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 5px;
}
.pqc-flag-label-line .pqc-label { margin-bottom: 0; }
.pqc-cat {
  font-size: 11px;
  font-weight: 600;
  padding: 1px 9px;
  border-radius: 999px;
  border: 1px solid transparent;
  white-space: nowrap;
}
.pqc-cat-veryhigh {
  background: #b91c1c;
  color: #fff;
  border-color: #b91c1c;
}
.pqc-cat-high {
  background: rgba(220, 38, 38, 0.12);
  color: #b91c1c;
  border-color: rgba(220, 38, 38, 0.35);
}
.pqc-cat-medium {
  background: rgba(217, 119, 6, 0.13);
  color: #a15c07;
  border-color: rgba(217, 119, 6, 0.38);
}
.pqc-cat-low {
  background: rgba(37, 99, 235, 0.10);
  color: #1d4ed8;
  border-color: rgba(37, 99, 235, 0.32);
}
.pqc-cat-unknown {
  background: transparent;
  color: var(--pqc-secondary);
  border: 1px dashed var(--pqc-secondary);
}
@media (prefers-color-scheme: dark) {
  .pqc-cat-high   { color: #fca5a5; }
  .pqc-cat-medium { color: #fcd34d; }
  .pqc-cat-low    { color: #93c5fd; }
}

.pqc-flag-message {
  background: var(--pqc-muted);
  border-radius: 7px;
  padding: 11px 12px;
}

.pqc-issue-text {
  font-size: 13px;
  line-height: 1.55;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.pqc-pagination {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 12px;
  margin-top: 18px;
}

.pqc-pagination button:disabled {
  opacity: .4;
  cursor: default;
}

/* ---- Comments and review (only shown when the review server is running) ---- */

#pqc-name {
  min-width: 160px;
}

.pqc-review {
  margin-top: 10px;
}

.pqc-review-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 18px;
}

.pqc-review button.pqc-link {
  background: var(--pqc-surface);
  border: 1px solid var(--pqc-blue);
  border-radius: 999px;
  padding: 4px 12px;
  color: var(--pqc-blue);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}

.pqc-review button.pqc-link:hover,
.pqc-review button.pqc-link[aria-expanded="true"] {
  background: var(--pqc-blue);
  color: white;
}

.pqc-saved {
  font-size: 12px;
  font-weight: 600;
  color: #15803d;
}

.pqc-panel {
  margin-top: 8px;
  padding: 11px 12px;
  border: 1px solid var(--pqc-border);
  border-radius: 7px;
  background: var(--pqc-surface);
}

.pqc-site-note {
  margin-bottom: 9px;
  padding: 9px 12px;
  border-left: 3px solid var(--pqc-blue);
  border-radius: 0 6px 6px 0;
  background: var(--pqc-muted);
}

.pqc-hint {
  font-size: 12px;
  color: var(--pqc-secondary);
  margin-bottom: 7px;
  line-height: 1.45;
}

.pqc-review textarea {
  width: 100%;
  min-height: 70px;
  box-sizing: border-box;
  resize: vertical;
  font: inherit;
  font-size: 13px;
  line-height: 1.5;
  padding: 8px 10px;
  border: 1px solid var(--pqc-border);
  border-radius: 6px;
  background: var(--pqc-surface);
  color: var(--pqc-text);
}

.pqc-review-text {
  font-size: 13px;
  line-height: 1.55;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.pqc-review-empty {
  margin-bottom: 7px;
  font-size: 12px;
  font-style: italic;
  color: var(--pqc-secondary);
}

.pqc-review-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  margin-top: 9px;
}

.pqc-review button {
  font: inherit;
  font-size: 13px;
  padding: 7px 12px;
  border-radius: 7px;
  border: 1px solid var(--pqc-blue);
  background: var(--pqc-blue);
  color: white;
  cursor: pointer;
}

.pqc-resolve {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}

.pqc-resolve input {
  width: 16px;
  height: 16px;
  margin: 0;
  accent-color: var(--pqc-blue);
  cursor: pointer;
}

.pqc-review button:disabled {
  opacity: .5;
  cursor: default;
}

.pqc-review button:focus-visible,
.pqc-review textarea:focus-visible,
.pqc-resolve input:focus-visible {
  outline: 2px solid var(--pqc-blue);
  outline-offset: 2px;
}

.pqc-review-status {
  font-size: 12px;
  color: var(--pqc-secondary);
}

.pqc-review-error {
  color: #b91c1c;
}

.pqc-flag-resolved {
  border-left: 3px solid #16a34a;
  padding-left: 12px;
  background: rgba(22, 163, 74, .05);
}

.pqc-pending {
  font-size: 12px;
  font-weight: 600;
  color: #b45309;
  margin-bottom: 7px;
}

.pqc-ok {
  font-size: 12px;
  font-weight: 600;
  color: #15803d;
  margin-bottom: 7px;
}

@media (max-width:650px) {
  .pqc-summary {
    grid-template-columns: 1fr;
  }

  .pqc-field-grid {
    grid-template-columns: 1fr;
  }

  .pqc-heading,
  .pqc-visit-title {
    align-items: flex-start;
  }
}
</style>

<script>
(function () {
  "use strict";

  const payload = /*__PARTICIPANT_DATA__*/;
  const data = payload.records;
  // Manually resolved flags (shown in the "Manually resolved" view).
  const resolvedData = payload.resolved_records || {};
  const siteDirectory = payload.sites;
  // True when the recruited list was loaded from the forms database.
  const recruitmentAvailable = Boolean(payload.recruitment_available);
  // True when study statuses (Active / Inactive) were loaded.
  const statusAvailable = Boolean(payload.status_available);

  const root = document.getElementById(
    "portal-participants"
  );

  if (!root) return;

  const search = root.querySelector("#pqc-search");
  const siteSelect = root.querySelector("#pqc-site");
  const viewSelect = root.querySelector("#pqc-view");
  const formSelect = root.querySelector("#pqc-form");
  const sort = root.querySelector("#pqc-sort");
  const summary = root.querySelector("#pqc-summary");
  const count = root.querySelector("#pqc-count");
  const list = root.querySelector("#pqc-list");
  const pagination = root.querySelector("#pqc-pagination");

  // SCID priority badges (from flag_categories.xlsx).
  const CATEGORY_BADGES = {
    "Very high": { text: "Very high priority", css: "pqc-cat-veryhigh",
                   title: "Very high priority (\"Important - High priority\" in the Excel)" },
    "High": { text: "High priority", css: "pqc-cat-high",
              title: "High priority (\"Important - Medium priority\" in the Excel)" },
    "Medium": { text: "Medium priority", css: "pqc-cat-medium",
                title: "Medium priority (\"Would be nice\" in the Excel)" },
    "Low": { text: "Low priority", css: "pqc-cat-low",
             title: "Low priority (\"Not important\" in the Excel)" },
    "Unknown": { text: "Unknown", css: "pqc-cat-unknown",
                 title: "Not in flag_categories.xlsx yet" },
  };

  let network = "PRONET";
  let page = 0;
  const pageSize = 50;

  // "Recruited participants only" checkbox (only when the list loaded).
  let recruitedOnly = null;

  // "Study status" dropdown (only when statuses loaded).
  let statusSelect = null;

  // ------------------------------------------------------------
  // COMMENTS AND REVIEW
  //
  // These features only switch on when the page is opened through
  // the review server (review_server.py). If the HTML file is opened
  // directly, the server cannot be reached, and the page works
  // exactly as before, with no comment boxes.
  // ------------------------------------------------------------

  let reviewsEnabled = false;   // true once saved comments are loaded
  let reviews = {};             // saved comments, by flag ID
  let nameInput = null;         // "Your name" box, added when enabled

  function formatDate(value) {
    if (!value) return "";
    const date = new Date(value);
    return isNaN(date) ? value : date.toLocaleString();
  }

  function reviewerName() {
    return nameInput ? nameInput.value.trim() : "";
  }

  // Send one action (comment, resolve, unresolve) to the server.
  // The server answers with the flag's updated record.
  function sendReview(key, action, body) {
    return fetch(
      "api/reviews/" + encodeURIComponent(key) + "/" + action,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }
    ).then(response => {
      if (!response.ok) {
        throw new Error("the server replied " + response.status);
      }
      return response.json();
    });
  }

  // Load all saved comments, then redraw the list with them.
  function loadReviews() {
    fetch("api/reviews", { cache: "no-store" })
      .then(response => {
        if (!response.ok) throw new Error(response.status);
        return response.json();
      })
      .then(result => {
        reviews = result.reviews || {};
        reviewsEnabled = true;
        addNameField();
        addCommentsView();
        render();
      })
      .catch(() => {
        // Opened as a plain file, or server not running:
        // leave the page exactly as it is.
      });
  }

  // Adds "Site comments to review" to the view dropdown: outstanding
  // flags where a site saved an explanation that has not been
  // resolved yet, so the network can read it and tick "Manually
  // resolved" (or add a network comment).
  function addCommentsView() {
    if (viewSelect.querySelector('option[value="comments"]')) return;
    const option = el("option", "", "Site comments to review");
    option.value = "comments";
    viewSelect.append(option);
  }

  // Is this flag waiting for the network: site explanation saved,
  // not (yet) manually resolved on the website?
  function awaitingNetwork(flag) {
    const review = reviews[flag.key];
    if (!review || !review.site_comment) return false;
    const decided = Boolean(review.decision_at || review.resolved_at);
    return !(decided && review.resolved);
  }

  // A copy of the participant list with only the flags that pass
  // keep(flag); counts are recalculated, empty forms/visits dropped.
  function keepFlags(participants, keep) {
    const result = [];
    participants.forEach(p => {
      const visits = [];
      p.timepoints.forEach(v => {
        const forms = [];
        v.forms.forEach(f => {
          const flags = f.flags.filter(keep);
          if (flags.length) {
            forms.push(Object.assign({}, f, {
              flags: flags, count: flags.length }));
          }
        });
        if (forms.length) {
          visits.push(Object.assign({}, v, {
            forms: forms,
            form_count: forms.length,
            count: forms.reduce((n, f) => n + f.count, 0),
          }));
        }
      });
      if (visits.length) {
        result.push(Object.assign({}, p, {
          timepoints: visits,
          timepoint_count: visits.length,
          total: visits.reduce((n, v) => n + v.count, 0),
          form_count: new Set(
            visits.flatMap(v => v.forms.map(f => f.name))).size,
        }));
      }
    });
    return result;
  }

  // ------------------------------------------------------------
  // FORM FILTER
  //
  // "All forms", a few groups that cover every part of a form
  // (PSYCHS, SCID, ...), then every single form. Picking one keeps
  // only the flags on those forms: participants without them drop
  // out and all counts and sorting follow the filter.
  // The choice is written to the page address (#pqc=NETWORK:choice)
  // so it can be bookmarked or shared, and remembered in this browser.
  // ------------------------------------------------------------

  const FORM_GROUPS = [
    ["PSYCHS (all PSYCHS forms)", /psychs/i],
    ["SCID (all SCID forms)", /scid/i],
    ["Blood / CBC", /blood|cbc/i],
    ["SOFAS", /sofas/i],
    ["Global Functioning (GF Role / Social)", /global_functioning|gf_?role|gf_?social|gfr|gfs/i],
    ["C-SSRS", /cssrs/i],
    ["Medication / Pharmaceutical", /pharm|medication/i],
    ["Conversion", /conversion/i],
  ];

  function formsInNetwork() {
    const names = new Set();
    [data[network] || [], resolvedData[network] || []].forEach(list =>
      list.forEach(p => p.timepoints.forEach(v =>
        v.forms.forEach(f => names.add(f.name)))));
    return [...names].sort((a, b) => a.localeCompare(b));
  }

  function populateForms(wanted) {
    const keep = wanted !== undefined ? wanted : formSelect.value;
    formSelect.replaceChildren();
    const all = el("option", "", "All forms");
    all.value = "";
    formSelect.append(all);

    const names = formsInNetwork();

    const groups = el("optgroup");
    groups.label = "Form groups";
    FORM_GROUPS.forEach(([label, pattern]) => {
      const n = names.filter(name => pattern.test(name)).length;
      if (n < 1) return;
      const option = el("option", "", label + " — " + n +
        (n === 1 ? " form" : " forms"));
      option.value = "g:" + label;
      groups.append(option);
    });
    if (groups.children.length) formSelect.append(groups);

    const single = el("optgroup");
    single.label = "Single forms";
    names.forEach(name => {
      const option = el("option", "", name);
      option.value = "f:" + name;
      single.append(option);
    });
    formSelect.append(single);

    formSelect.value = [...formSelect.options].some(o => o.value === keep)
      ? keep : "";
  }

  // Does form `name` pass the current form filter?
  function formMatches(name) {
    const choice = formSelect.value;
    if (!choice) return true;
    if (choice.startsWith("f:")) return name === choice.slice(2);
    const group = FORM_GROUPS.find(g => "g:" + g[0] === choice);
    return group ? group[1].test(name) : true;
  }

  // A copy of the participant list with only the forms that pass the
  // form filter; counts recalculated, empty visits/participants dropped.
  function keepForms(participants) {
    if (!formSelect.value) return participants;
    const result = [];
    participants.forEach(p => {
      const visits = [];
      p.timepoints.forEach(v => {
        const forms = v.forms.filter(f => formMatches(f.name));
        if (forms.length) {
          visits.push(Object.assign({}, v, {
            forms: forms,
            form_count: forms.length,
            count: forms.reduce((n, f) => n + f.count, 0),
          }));
        }
      });
      if (visits.length) {
        result.push(Object.assign({}, p, {
          timepoints: visits,
          timepoint_count: visits.length,
          total: visits.reduce((n, v) => n + v.count, 0),
          form_count: new Set(
            visits.flatMap(v => v.forms.map(f => f.name))).size,
        }));
      }
    });
    return result;
  }

  const FORM_STORE = "pqc-form-choice";

  function rememberForm() {
    const value = network + ":" + formSelect.value;
    try { localStorage.setItem(FORM_STORE, value); } catch (error) {}
    try {
      const url = location.pathname + location.search +
        (formSelect.value ? "#pqc=" + encodeURIComponent(value) : "");
      history.replaceState(null, "", url);
    } catch (error) {}
  }

  // From the page address first, otherwise from this browser.
  function savedFormChoice() {
    const match = /[#&]pqc=([^&]*)/.exec(location.hash || "");
    if (match) {
      try { return { value: decodeURIComponent(match[1]), fromLink: true }; }
      catch (error) {}
    }
    try {
      const stored = localStorage.getItem(FORM_STORE);
      if (stored) return { value: stored, fromLink: false };
    } catch (error) {}
    return null;
  }

  // Adds a "Your name" box to the toolbar, so saved comments and
  // decisions record who made them.
  function addNameField() {
    if (nameInput) return;
    nameInput = el("input");
    nameInput.id = "pqc-name";
    nameInput.type = "text";
    nameInput.maxLength = 100;
    nameInput.placeholder = "Your name";
    nameInput.title = "Saved with your comments and decisions";
    nameInput.setAttribute("aria-label", "Your name");
    root.querySelector(".pqc-toolbar").append(nameInput);
  }

  // A small button that opens and closes a panel below it.
  // Used so comment boxes only appear when someone needs them.
  // buildContent() is only called the first time the panel opens,
  // so the page does not create thousands of hidden text boxes.
  function makeToggle(text, buildContent) {
    const button = el("button", "pqc-link", text);
    button.type = "button";
    button.setAttribute("aria-expanded", "false");

    const panel = el("div", "pqc-panel");
    panel.hidden = true;
    let built = false;

    button.addEventListener("click", () => {
      if (!built) {
        panel.append(buildContent());
        built = true;
      }
      panel.hidden = !panel.hidden;
      button.setAttribute("aria-expanded", String(!panel.hidden));
      if (!panel.hidden) {
        const box = panel.querySelector("textarea");
        if (box) box.focus();
      }
    });

    return { button: button, panel: panel };
  }

  function savedLine(prefix, by, at) {
    return "\u2713 " + prefix +
      (by ? " by " + by : "") +
      (at ? " on " + formatDate(at) : "");
  }

  // A text box with a Save button, used for both the site
  // explanation and the network QC comment.
  //   options.hint         short help text (optional)
  //   options.placeholder  grey example text inside the box
  //   options.button       text on the Save button
  //   options.action       which save to send to the server
  //   options.field        which saved field holds the text
  //   onSaved(record)      called after a successful save
  function commentEditor(flag, details, options, onSaved) {
    const review = reviews[flag.key] || {};
    const block = el("div", "pqc-comment");

    if (options.hint) {
      block.append(el("div", "pqc-hint", options.hint));
    }

    const textarea = el("textarea");
    textarea.maxLength = 2000;
    textarea.value = review[options.field] || "";
    textarea.placeholder = options.placeholder;
    textarea.setAttribute("aria-label", options.button);
    block.append(textarea);

    const actions = el("div", "pqc-review-actions");
    const saveButton = el("button", "", options.button);
    saveButton.type = "button";
    const status = el("span", "pqc-review-status");

    saveButton.addEventListener("click", () => {
      const text = textarea.value.trim();
      if (!text) {
        status.className = "pqc-review-status pqc-review-error";
        status.textContent = "Write something first.";
        return;
      }
      saveButton.disabled = true;
      status.className = "pqc-review-status";
      status.textContent = "Saving...";
      sendReview(flag.key, options.action, {
        comment: text,
        name: reviewerName(),
        details: details,
      })
        .then(record => {
          reviews[flag.key] = record;
          status.textContent = "Saved.";
          onSaved(record);
        })
        .catch(error => {
          status.className = "pqc-review-status pqc-review-error";
          status.textContent =
            "Not saved: " + error.message +
            ". Your text is still here. Try again.";
        })
        .finally(() => {
          saveButton.disabled = false;
        });
    });

    actions.append(saveButton, status);
    block.append(actions);
    return block;
  }

  // Builds the small comment / review area under one QC flag.
  //   One site selected  -> site view: "Add an explanation" link,
  //                         which opens the explanation box.
  //   All Sites          -> network view: the site's explanation
  //                         (if any), the "Manually resolved" checkbox
  //                         and an "Add network comment" link.
  function buildReviewBox(flag, details) {
    const review = reviews[flag.key] || {};
    const box = el("div", "pqc-review");
    const siteView = siteSelect.value !== "";

    function redraw() {
      box.replaceWith(buildReviewBox(flag, details));
    }

    // Is this flag manually resolved right now? The latest website
    // decision wins; if the website never decided, use the tracker.
    const websiteDecided = Boolean(review.decision_at || review.resolved_at);
    const resolvedNow = websiteDecided
      ? Boolean(review.resolved)
      : Boolean(flag.manual);

    if (flag.manual && resolvedNow) {
      box.append(el(
        "div", "pqc-ok",
        websiteDecided
          ? savedLine("Manually resolved", review.resolved_by,
                      review.resolved_at)
          : "\u2713 Manually resolved (Y in the tracker)"
      ));
    } else if (!flag.manual && resolvedNow) {
      box.append(el(
        "div", "pqc-ok",
        savedLine("Manually resolved", review.resolved_by,
                  review.resolved_at) +
        ". The tracker shows Y after the next QC run."
      ));
    } else if (flag.manual && !resolvedNow) {
      box.append(el(
        "div", "pqc-pending",
        "Unticked" +
        (review.decision_at ? " on " + formatDate(review.decision_at) : "") +
        ". This flag becomes outstanding again after the next QC run."
      ));
    }

    if (siteView) {
      // ---------- SITE VIEW ----------
      const row = el("div", "pqc-review-row");
      const saved = el("span", "pqc-saved");
      const toggle = makeToggle("", () => commentEditor(flag, details, {
        hint:
          "If this value is correct and should stay as it is, " +
          "explain why here. If it is a mistake, please fix it " +
          "in REDCap instead.",
        placeholder:
          "For example: Checked against the source document. " +
          "The value is correct.",
        button: "Save explanation",
        action: "comment",
        field: "site_comment",
      }, showState));

      function showState(record) {
        const hasText = Boolean(record.site_comment);
        saved.textContent = hasText
          ? savedLine("Explanation saved",
                      record.comment_by, record.comment_at)
          : "";
        saved.hidden = !hasText;
        toggle.button.textContent = hasText
          ? "Edit explanation"
          : "+ Add an explanation";
      }
      showState(review);

      row.append(toggle.button, saved);
      box.append(row, toggle.panel);
      return box;
    }

    // ---------- NETWORK VIEW (All Sites) ----------

    // The site's explanation, if there is one (read-only here).
    if (review.site_comment) {
      const note = el("div", "pqc-site-note");
      note.append(
        el("span", "pqc-label", "Site explanation"),
        el("div", "pqc-review-text", review.site_comment),
        el("div", "pqc-review-status",
           "Written" +
           (review.comment_by ? " by " + review.comment_by : "") +
           (review.comment_at ? " on " + formatDate(review.comment_at) : ""))
      );
      box.append(note);
    } else {
      box.append(el(
        "div", "pqc-review-empty", "No explanation from the site yet."
      ));
    }

    // One line of actions: checkbox + network comment link.
    const row = el("div", "pqc-review-row");

    const label = el("label", "pqc-resolve");
    const checkbox = el("input");
    checkbox.type = "checkbox";
    checkbox.checked = resolvedNow;
    label.append(checkbox, el("span", "", "Manually resolved"));

    const toggle = makeToggle("", () => commentEditor(flag, details, {
      hint: "",
      placeholder:
        "For example: Explanation accepted. Or: Please check the " +
        "date in REDCap.",
      button: "Save network comment",
      action: "network_comment",
      field: "network_comment",
    }, showState));
    const saved = el("span", "pqc-saved");
    const status = el("span", "pqc-review-status");

    function showState(record) {
      const hasText = Boolean(record.network_comment);
      saved.textContent = hasText
        ? savedLine("Network comment saved",
                    record.network_comment_by, record.network_comment_at)
        : "";
      saved.hidden = !hasText;
      toggle.button.textContent = hasText
        ? "Edit network comment"
        : "+ Add network comment";
    }
    showState(review);

    checkbox.addEventListener("change", () => {
      const resolving = checkbox.checked;

      // Ask once before resolving, to prevent accidental clicks.
      if (resolving && !window.confirm(
        "Mark this flag as manually resolved? Only do this if the " +
        "value is correct and should not be changed."
      )) {
        checkbox.checked = false;
        return;
      }

      checkbox.disabled = true;
      status.className = "pqc-review-status";
      status.textContent = "Saving...";
      sendReview(
        flag.key,
        resolving ? "resolve" : "unresolve",
        { name: reviewerName(), details: details }
      )
        .then(record => {
          reviews[flag.key] = record;
          redraw();
        })
        .catch(error => {
          // Not saved: put the checkbox back the way it was.
          checkbox.checked = !resolving;
          checkbox.disabled = false;
          status.className = "pqc-review-status pqc-review-error";
          status.textContent =
            "Not saved: " + error.message + ". Try again.";
        });
    });

    row.append(label, toggle.button, saved, status);
    box.append(row, toggle.panel);
    return box;
  }

  function el(tag, className, value) {
    const node = document.createElement(tag);

    if (className) {
      node.className = className;
    }

    if (value !== undefined) {
      node.textContent = String(value);
    }

    return node;
  }

  function populateSites() {
    siteSelect.replaceChildren();

    const allOption = el("option", "", "All Sites");
    allOption.value = "";
    siteSelect.append(allOption);

    (siteDirectory[network] || []).forEach(name => {
      const option = el("option", "", name);
      option.value = name;
      siteSelect.append(option);
    });

    if ((data[network] || []).concat(resolvedData[network] || []).some(
      p => p.site === "Unmapped"
    )) {
      const option = el(
        "option",
        "",
        "Unmapped (prefix not configured)"
      );

      option.value = "Unmapped";
      siteSelect.append(option);
    }

    siteSelect.value = "";
  }

  function render() {
    const showResolved = viewSelect.value === "resolved";
    const showComments = viewSelect.value === "comments";
    const all = keepForms(showComments
      ? keepFlags(data[network] || [], awaitingNetwork)
      : (showResolved ? resolvedData : data)[network] || []);
    const selectedSite = siteSelect.value;

    const scoped = all.filter(p =>
      (!selectedSite || p.site === selectedSite) &&
      (!recruitedOnly || !recruitedOnly.checked || p.recruited) &&
      (!statusSelect || !statusSelect.value ||
        (p.status || "Inactive") === statusSelect.value)
    );

    const query = search.value.trim().toLowerCase();

    const records = scoped.filter(p =>
      p.id.toLowerCase().includes(query)
    );

    records.sort((a, b) =>
      sort.value === "id"
        ? a.id.localeCompare(b.id)
        : sort.value === "forms"
          ? b.form_count - a.form_count || b.total - a.total
          : b.total - a.total || b.form_count - a.form_count
    );

    const pages = Math.max(
      1,
      Math.ceil(records.length / pageSize)
    );

    page = Math.max(
      0,
      Math.min(page, pages - 1)
    );

    const totalFlags = scoped.reduce(
      (sum, p) => sum + p.total,
      0
    );

    const uniqueForms = new Set(
      scoped.flatMap(p =>
        p.timepoints.flatMap(v =>
          v.forms.map(f => f.name)
        )
      )
    ).size;

    summary.replaceChildren();

    [
      ["Participants with flags", scoped.length],
      [showComments ? "Site comments to review"
        : showResolved ? "Manually resolved flags"
        : "Outstanding review flags", totalFlags],
      ["Affected forms", uniqueForms],
    ].forEach(([label, value]) => {
      const card = el("div", "pqc-stat");

      card.append(
        el("div", "pqc-stat-label", label),
        el(
          "div",
          "pqc-stat-value",
          value.toLocaleString()
        )
      );

      summary.append(card);
    });

    count.textContent =
      records.length.toLocaleString() +
      " matching participants";

    list.replaceChildren();

    records.slice(
      page * pageSize,
      (page + 1) * pageSize
    ).forEach(p => {

      // PARTICIPANT
      const participantCard = el(
        "details", "pqc-participant"
      );

      const participantHeader = el("summary");
      const heading = el("div", "pqc-heading");

      // Participant ID, with the study status badge next to it.
      const idLine = el("div", "pqc-id-line");
      idLine.append(el("span", "pqc-participant-id", p.id));
      if (p.cohort) {
        const cohortBadge = el("span", "pqc-cohort", p.cohort);
        cohortBadge.title = {
          CHR: "Clinical high risk",
          HC: "Healthy control",
        }[p.cohort] || "Cohort";
        idLine.append(cohortBadge);
      }
      if (statusAvailable) {
        const status = p.status || "Inactive";
        const badge = el(
          "span",
          "pqc-status pqc-status-" + status.toLowerCase(),
          status
        );
        badge.title = {
          Active: "Month 24 visit is still expected",
          Inactive: "No month 24 visit expected (done, missed, " +
            "withdrawn, or not in the visit status table)",
        }[status] || "";
        idLine.append(badge);
      }

      heading.append(
        idLine,
        el(
          "span",
          "pqc-meta",
          p.total + " flags | " +
          p.timepoint_count + " timepoints"
        )
      );

      participantHeader.append(heading);
      participantCard.append(participantHeader);

      // The participant's timepoints, forms and flags are only built
      // when the participant is opened. This keeps the page light and
      // scrolling smooth, especially in All Sites.
      let participantBuilt = false;
      participantCard.addEventListener("toggle", () => {
        if (participantCard.open && !participantBuilt) {
          participantBuilt = true;
          participantCard.append(buildParticipantBody(p));
        }
      });

      list.append(participantCard);
    });


    // Builds everything inside one participant: timepoints, forms
    // and individual QC flags (with the comment area, if enabled).
    function buildParticipantBody(p) {
      const participantBody = el(
        "div", "pqc-inner"
      );

      // TIMEPOINTS
      p.timepoints.forEach(visit => {
        const visitCard = el(
          "details", "pqc-timepoint"
        );

        const visitHeader = el("summary");
        const title = el("div", "pqc-visit-title");

        title.append(
          el("strong", "", visit.name),
          el(
            "span",
            "pqc-visit-count",
            visit.count + " flags | " +
            visit.form_count + " forms"
          )
        );

        visitHeader.append(title);

        // The form buttons in the timepoint header ARE the tabs:
        // click one and that form's flags show right below it.
        const chips = el("div", "pqc-chips");
        chips.setAttribute("role", "tablist");
        const tabs = [];
        const panels = [];
        let selectedForm = -1;

        function showForm(index) {
          selectedForm = index;
          tabs.forEach((tab, i) => {
            const on = i === index;
            tab.classList.toggle("selected", on);
            tab.setAttribute("aria-selected", on ? "true" : "false");
            panels[i].hidden = !on;
          });
        }

        visit.forms.forEach((f, index) => {
          const chip = el(
            "button", "pqc-chip pqc-chip-button",
            f.name + ": " + f.count
          );
          chip.type = "button";
          chip.setAttribute("role", "tab");
          chip.title = "Show the " + f.count +
            (f.count === 1 ? " flag" : " flags") + " on " + f.name;
          chip.addEventListener("click", event => {
            event.preventDefault();   // the button, not the timepoint, decides
            event.stopPropagation();
            visitCard.open = true;
            showForm(index);
          });
          chips.append(chip);
          tabs.push(chip);
        });

        visitHeader.append(chips);
        visitCard.append(visitHeader);

        // Opening the timepoint by its title shows the first form (the
        // one with the most flags); closing it clears the highlight.
        visitCard.addEventListener("toggle", () => {
          if (visitCard.open) {
            if (selectedForm < 0) showForm(0);
          } else {
            selectedForm = -1;
            tabs.forEach(tab => {
              tab.classList.remove("selected");
              tab.setAttribute("aria-selected", "false");
            });
          }
        });

        const content = el(
          "div", "pqc-visit-content"
        );

        // FORMS: one panel of flags per form; only the selected one shows.
        visit.forms.forEach((f, index) => {
          const formCard = el("div", "pqc-form-panel");
          formCard.setAttribute("role", "tabpanel");
          formCard.hidden = true;
          panels.push(formCard);

          const flags = el("div", "pqc-flags pqc-flags-tab");

          // INDIVIDUAL QC FLAGS
          f.flags.forEach(flag => {
            const flagCard = el(
              "div", flag.manual ? "pqc-flag pqc-flag-resolved" : "pqc-flag"
            );
            const grid = el("div", "pqc-field-grid");

            const variable = el("div");

            variable.append(
              el("span", "pqc-label", "Variable"),
              el(
                "div",
                "pqc-variable",
                flag.variable || "Not specified"
              )
            );

            const translation = el("div");

            translation.append(
              el(
                "span",
                "pqc-label",
                "Question / Translation"
              ),
              el(
                "div",
                flag.translation
                  ? "pqc-translation"
                  : "pqc-unavailable",
                flag.translation ||
                  "Description unavailable in tracker"
              )
            );

            grid.append(variable, translation);
            flagCard.append(grid);

            const message = el(
              "div", "pqc-flag-message"
            );

            // "QC FLAG" label, with the SCID priority badge beside it.
            const labelLine = el("div", "pqc-flag-label-line");
            labelLine.append(el("span", "pqc-label", "QC Flag"));
            if (flag.category) {
              const cat = CATEGORY_BADGES[flag.category] ||
                CATEGORY_BADGES.Unknown;
              const badge = el("span", "pqc-cat " + cat.css, cat.text);
              badge.title = cat.title;
              labelLine.append(badge);
            }

            message.append(
              labelLine,
              el(
                "div",
                "pqc-issue-text",
                flag.message
              )
            );

            flagCard.append(message);

            // COMMENT / REVIEW AREA (only when the server is running)
            if (reviewsEnabled && flag.key) {
              flagCard.append(buildReviewBox(flag, {
                network: network,
                site: p.site,
                participant: p.id,
                timepoint: visit.name,
                form: f.name,
                variable: flag.variable,
                message: flag.message,
              }));
            }

            flags.append(flagCard);
          });

          formCard.append(flags);
          content.append(formCard);
        });

        visitCard.append(content);
        participantBody.append(visitCard);
      });

      return participantBody;
    }

    if (!records.length) {
      list.append(
        el(
          "p",
          "note",
          showComments
            ? "No site comments waiting for review in this selection."
            : showResolved
              ? "No manually resolved flags for this selection."
              : "No participants match this selection."
        )
      );
    }

    // PAGINATION
    pagination.replaceChildren();

    const previous = el("button", "", "Previous");
    previous.disabled = page === 0;

    previous.addEventListener("click", () => {
      page--;
      render();
    });

    const next = el("button", "", "Next");
    next.disabled = page >= pages - 1;

    next.addEventListener("click", () => {
      page++;
      render();
    });

    pagination.append(
      previous,
      el(
        "span",
        "",
        "Page " + (page + 1) + " of " + pages
      ),
      next
    );
  }

  // NETWORK SWITCH
  root.querySelectorAll(
    ".pqc-networks button"
  ).forEach(button => {
    button.addEventListener("click", () => {
      network = button.dataset.network;
      page = 0;
      search.value = "";

      root.querySelectorAll(
        ".pqc-networks button"
      ).forEach(b =>
        b.classList.toggle(
          "selected", b === button
        )
      );

      populateSites();
      populateForms();
      rememberForm();
      render();
    });
  });

  formSelect.addEventListener("change", () => {
    page = 0;
    rememberForm();
    render();
  });

  siteSelect.addEventListener("change", () => {
    page = 0;
    render();
  });

  viewSelect.addEventListener("change", () => {
    page = 0;
    render();
  });

  // Add the "Recruited participants only" checkbox to the toolbar.
  if (recruitmentAvailable) {
    const label = el("label", "pqc-toggle");
    recruitedOnly = el("input");
    recruitedOnly.type = "checkbox";
    label.append(recruitedOnly, el("span", "", "Recruited participants only"));
    root.querySelector(".pqc-toolbar").insertBefore(label, search);
    recruitedOnly.addEventListener("change", () => {
      page = 0;
      render();
    });
  }

  // Add the "Study status" dropdown to the toolbar.
  if (statusAvailable) {
    statusSelect = el("select");
    statusSelect.id = "pqc-status";
    statusSelect.setAttribute("aria-label", "Filter participants by study status");
    [
      ["", "All"],
      ["Active", "Active"],
      ["Inactive", "Inactive"],
    ].forEach(([value, text]) => {
      const option = el("option", "", text);
      option.value = value;
      statusSelect.append(option);
    });
    root.querySelector(".pqc-toolbar").insertBefore(statusSelect, search);
    statusSelect.addEventListener("change", () => {
      page = 0;
      render();
    });
  }

  search.addEventListener("input", () => {
    page = 0;
    render();
  });

  sort.addEventListener("change", () => {
    page = 0;
    render();
  });

  populateSites();

  // Restore the form filter from the page address or this browser.
  // A link with #pqc=... also opens this tab straight away.
  const saved = savedFormChoice();
  if (saved) {
    const cut = saved.value.indexOf(":");
    const savedNetwork = cut > 0 ? saved.value.slice(0, cut) : "";
    if (data[savedNetwork] || resolvedData[savedNetwork]) {
      network = savedNetwork;
      root.querySelectorAll(".pqc-networks button").forEach(b =>
        b.classList.toggle("selected", b.dataset.network === network));
      populateSites();
    }
    populateForms(cut > 0 ? saved.value.slice(cut + 1) : "");
    if (saved.fromLink) {
      // Wait until the portal's tab buttons are set up.
      const openTab = () => {
        const tab = document.querySelector(
          '.portal-nav button[data-target="portal-participants"]');
        if (tab) tab.click();
      };
      if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", openTab);
      } else {
        openTab();
      }
    }
  } else {
    populateForms("");
  }
  render();        // draw the page exactly as before
  loadReviews();   // then add saved comments, if the server is running

})();
</script>
'''