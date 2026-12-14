"""Everything about "recruited participants" for the FormQC portal.

1. recruited_subjects()
   Which participants are recruited, from the forms database
   (forms_derived.recruitment_status, column "recruited"). Uses the QC
   pipeline's own connection (utils/db_loader.py), so no extra login is
   needed. The database address is read from QC_DB_URI or
   <dependencies_path>/qc_db_uri.txt. READ-ONLY: one SELECT query.

2. Participant QC Review tab
   participant_qc_tab.py uses the list for its "Recruited participants
   only" checkbox.

3. Overview (first) page
   The overview bar charts are calculated in Python when the portal is
   built, so the page holds two versions of that part:
       all participants   (shown by default, exactly as before)
       recruited only     (shown when the checkbox is ticked)
   The recruited version is made by running the SAME flag distribution
   dashboard on copies of the trackers that keep only recruited
   participants' Main Report rows, so both use the same calculations.
   What switches: the tiles, "Flag entries by form", "Flag types within
   the top forms" and the SCID section. What does not: the trend chart
   and the additional checks (Immigration, Floating Form Gaps).

4. study_statuses()
   Active / Inactive for each participant, from
   forms_derived.participant_visit_status (READ-ONLY: one SELECT).
   Active = month_24 is "Expected"; everyone else is Inactive.
   Used by the Participant QC Review tab for its badges and its
   "Study status" filter.

If anything here goes wrong, a warning is printed and the portal is
built as before, without the recruited checkboxes or status badges.
"""

import sys
from pathlib import Path

import pandas as pd

# Make "utils.db_loader" importable however the dashboard is started.
_MAIN_DIR = Path(__file__).resolve().parents[2]      # .../main
if str(_MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_MAIN_DIR))

from analyze_flags.qc_dashboard.participant_qc_tab import (  # noqa: E402
    PARTICIPANT_COLUMNS,
    clean,
)

RECRUITED_QUERY = """
    SELECT subject_id
    FROM forms_derived.recruitment_status
    WHERE recruited
"""


def recruited_subjects():
    """Return the set of recruited participant IDs, or None if unavailable."""
    try:
        from utils.db_loader import _connect   # the pipeline's own connection

        connection = _connect()
        try:
            cursor = connection.cursor()
            cursor.execute(RECRUITED_QUERY)
            subjects = {
                str(row[0]).strip().upper()
                for row in cursor.fetchall()
                if row[0]
            }
        finally:
            connection.close()

        print(f"[recruitment] {len(subjects):,} recruited participants "
              "loaded from the forms database.")
        return subjects

    except Exception as error:   # never stop the dashboard because of this
        print(
            "[recruitment] WARNING: could not load recruited participants "
            f"({type(error).__name__}: {error}). The dashboard is built "
            "without the 'Recruited participants only' option."
        )
        return None


# ==============================================
# OVERVIEW PAGE: RECRUITED-ONLY VERSION + CHECKBOX
# ==============================================

MAIN_REPORT = "Main Report"
CONTENT_START = '<div class="tiles">'
CONTENT_END = '</div>\n<div id="tip" role="tooltip"></div>'


# ==============================================
# 1. TRACKER COPIES WITH RECRUITED PARTICIPANTS ONLY
# ==============================================

# ----------------------------------------------------------------------
# STUDY STATUS (Active / Inactive)
# ----------------------------------------------------------------------
# From forms_derived.participant_visit_status (one row per recruited
# participant, one column per visit).
#
#   Active   = the month_24 visit is "Expected" (still to come)
#   Inactive = everything else: month 24 done, missed, withdrawn,
#              "SH, HK and ST", or the participant is not in the table

STATUS_QUERY = """
    SELECT subject_id, month_24
    FROM forms_derived.participant_visit_status
"""


def study_status(month_24_value):
    """"Active" if month_24 is "Expected", otherwise "Inactive"."""
    if str(month_24_value or "").strip().lower() == "expected":
        return "Active"
    return "Inactive"


def study_statuses():
    """Return {participant ID: "Active"/"Inactive"}, or None if unavailable.

    Participants missing from the table are treated as Inactive by the
    Participant QC Review tab.
    """
    try:
        from utils.db_loader import _connect   # the pipeline's own connection

        connection = _connect()
        try:
            cursor = connection.cursor()
            cursor.execute(STATUS_QUERY)
            statuses = {
                str(subject).strip().upper(): study_status(month_24)
                for subject, month_24 in cursor.fetchall()
                if subject
            }
        finally:
            connection.close()

        active = sum(1 for s in statuses.values() if s == "Active")
        print(f"[study status] {len(statuses):,} participants loaded: "
              f"{active:,} Active (month 24 Expected), "
              f"{len(statuses) - active:,} Inactive.")
        return statuses

    except Exception as error:   # never stop the dashboard because of this
        print(
            "[study status] WARNING: could not load participant visit "
            f"status ({type(error).__name__}: {error}). The dashboard is "
            "built without the Active/Inactive badges and filter."
        )
        return None


def recruited_workbooks(current, recruited, folder):
    """Copy each tracker's Main Report, keeping recruited participants only.

    current    {network: path to the downloaded tracker}
    recruited  set of recruited participant IDs
    folder     temporary folder for the copies

    Returns {network: path to the copy}.
    """
    recruited = {str(s).strip().upper() for s in recruited}
    copies = {}
    for network, path in current.items():
        sheets = pd.read_excel(
            path, sheet_name=None, dtype=str, keep_default_na=False)
        main = next(
            (frame for name, frame in sheets.items()
             if str(name).strip().casefold() == MAIN_REPORT.casefold()),
            None,
        )
        if main is None:
            raise ValueError(f"{network}: no Main Report sheet")

        subject_col = next(
            (c for c in PARTICIPANT_COLUMNS if c in main.columns), None)
        if subject_col is None:
            raise ValueError(f"{network}: no participant column")

        keep = main[subject_col].map(
            lambda s: clean(s).upper() in recruited)
        copy_path = Path(folder) / f"{network}_recruited_only.xlsx"
        main[keep].to_excel(copy_path, sheet_name=MAIN_REPORT, index=False)
        print(f"[recruitment] {network}: {int(keep.sum()):,} of "
              f"{len(main):,} Main Report rows are recruited participants.")
        copies[network] = str(copy_path)
    return copies


# ==============================================
# 2. THE RECRUITED VERSION OF THE OVERVIEW
# ==============================================

def build_recruited_overview(original, current, recruited, folder,
                             extra_args=()):
    """Run the flag distribution dashboard on recruited-only copies.

    Must be called while original.render_html is the ORIGINAL function
    (before run_qc_portal wraps it). Returns the page as text.

    extra_args: the same additional-check arguments the normal overview
    uses (Immigration, Floating Form Gaps), so those sections still
    appear (unfiltered) when the checkbox is ticked.
    """
    copies = recruited_workbooks(current, recruited, folder)
    out = Path(folder) / "recruited_overview.html"
    original.main([
        "--pronet", copies["PRONET"],
        "--prescient", copies["PRESCIENT"],
        *extra_args,
        "--open-only",
        "--no-csv",
        "--out", str(out),
        "--title", "Recruited participants",
    ])
    return out.read_text(encoding="utf-8")


def overview_content(page):
    """The part of a flag distribution page that the checkbox switches:
    from the tiles down to the end of the sections."""
    start = page.find(CONTENT_START)
    end = page.rfind(CONTENT_END)
    if start == -1 or end == -1 or end < start:
        raise ValueError("Overview page layout not recognised")
    return start, end


# ==============================================
# 3. PUT BOTH VERSIONS ON THE PAGE, WITH THE CHECKBOX
# ==============================================

TOGGLE_HTML = """
<div class="rq-toggle-bar">
  <label class="rq-toggle">
    <input type="checkbox" id="rq-recruited-only">
    <span>Recruited participants only</span>
  </label>
  <span class="rq-toggle-note">
    Applies to the tiles and the flag charts below. The trend chart and
    the additional checks show all participants.
  </span>
</div>
"""

TOGGLE_STYLE = """
<style>
.rq-toggle-bar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px;
  margin: 22px 0 4px;
}
.rq-toggle {
  display: inline-flex; align-items: center; gap: 8px;
  font-weight: 600; cursor: pointer;
}
.rq-toggle input {
  width: 16px; height: 16px; margin: 0; cursor: pointer;
  accent-color: var(--series-1);
}
.rq-toggle-note { color: var(--ink-2); font-size: 12px; }
</style>
"""

TOGGLE_SCRIPT = """
<script>
(function () {
  var box = document.getElementById("rq-recruited-only");
  if (!box) return;
  box.addEventListener("change", function () {
    document.querySelectorAll(".rq-version").forEach(function (part) {
      part.hidden = (part.dataset.version === "recruited") !== box.checked;
    });
  });
})();
</script>
"""


def add_recruited_toggle(page, recruited_page):
    """Return page with both versions of the overview and the checkbox."""
    start, end = overview_content(page)
    r_start, r_end = overview_content(recruited_page)

    everyone = page[start:end]
    recruited_only = recruited_page[r_start:r_end]
    # Keep element IDs unique on the page.
    recruited_only = recruited_only.replace(
        'id="scid-outcome-flags"', 'id="scid-outcome-flags-recruited"')

    switched = (
        TOGGLE_HTML
        + '<div class="rq-version" data-version="all">\n'
        + everyone
        + '\n</div>\n'
        + '<div class="rq-version" data-version="recruited" hidden>\n'
        + recruited_only
        + '\n</div>\n'
    )
    page = page[:start] + switched + page[end:]
    return page.replace("</body>", TOGGLE_STYLE + TOGGLE_SCRIPT + "</body>", 1)


def safe_recruited_overview(original, current, recruited, folder,
                            extra_args=()):
    """build_recruited_overview, but never stops the portal.

    Returns the recruited page text, or None (with a warning)."""
    if recruited is None:
        return None
    try:
        return build_recruited_overview(
            original, current, recruited, folder, extra_args)
    except (Exception, SystemExit) as error:
        print(
            "[recruitment] WARNING: could not build the recruited "
            f"version of the overview ({type(error).__name__}: {error}). "
            "The overview is shown as before, without the checkbox."
        )
        return None


def safe_add_recruited_toggle(page, recruited_page):
    """add_recruited_toggle, but returns the page unchanged on any problem."""
    if recruited_page is None:
        return page
    try:
        return add_recruited_toggle(page, recruited_page)
    except Exception as error:
        print(
            "[recruitment] WARNING: could not add the checkbox "
            f"({type(error).__name__}: {error}). Overview shown as before."
        )
        return page