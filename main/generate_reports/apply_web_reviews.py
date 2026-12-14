"""Copy website comments and decisions into the QC pipeline's records.

What this does
--------------
The review website (review_server.py) saves site explanations, network
comments and "Manually resolved" ticks in reviews.json. This step copies
them into the pipeline's master record (combined_qc_flags.parquet) just
before the Excel trackers are built, so they appear in the trackers:

    Website                     Tracker column
    -------                     --------------
    Site explanation       ->   Site Comments
    Network QC comment     ->   Network Comments
    Manually resolved      ->   Manually Resolved = "Y"

Where it runs
-------------
Inside run_qc.py, called from generate_reports_main.py, between:
    1. CalculateResolvedErrors  (compares runs, reads Excel edits)
    2. CreateTrackers           (builds the trackers and uploads them)

Safety rules
------------
* Only reads reviews.json. The review server stays its only writer.
* Only copies what changed on the website since the last run. It
  remembers what it already copied (web_reviews_applied.json, kept next
  to the master record). So later edits made directly in Excel are not
  overwritten by old website values.
* Unticking "Manually resolved" on the website removes the "Y" at the
  next run, whoever wrote it (the dashboard's "Manually resolved" view
  shows every manually resolved flag, so that is where to undo one).
  Only NEW website decisions are applied, so an old untick can never
  remove a "Y" typed in Excel later.
* Each flag is changed on its own. Other flags in the same tracker row
  are not touched.
* If something goes wrong, it prints a warning and the pipeline
  continues normally. Nothing is lost: website changes stay saved and
  are copied on the next run.

Check without changing anything (from the project root)
-------------------------------------------------------
    python -m main.generate_reports.apply_web_reviews --dry-run

This prints what WOULD be copied, using the master record named in
config.json. It writes nothing.
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# The flag ID and the flag-splitting rule come from the dashboard code,
# so both sides always build the ID the same way.
_MAIN_DIR = Path(__file__).resolve().parents[1]      # .../main
if str(_MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_MAIN_DIR))

from analyze_flags.qc_dashboard.canonicalize import split_entry  # noqa: E402
from analyze_flags.qc_dashboard.participant_qc_tab import (  # noqa: E402
    clean,
    flag_key,
)


# Where the review website keeps its files (same setting as the server).
REVIEW_DIR = Path(
    os.environ.get("FORMQC_REVIEW_DIR", "/data/predict1/formqc/review_data")
)
REVIEWS_FILE = REVIEW_DIR / "reviews.json"

# What the website writes into "Manually Resolved", same as reviewers.
RESOLVED_VALUE = "Y"

# Master-record columns this step may change.
SITE_COMMENT_COLUMN = "site_comments"
NETWORK_COMMENT_COLUMN = "comments"
RESOLVED_COLUMN = "manually_resolved"


# ==============================================
# SMALL FILE HELPERS
# ==============================================

def read_json(path, default):
    if not Path(path).exists():
        return default
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json_safely(path, data):
    """Write to a temporary file first, then swap it in all at once."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_website_reviews():
    """All saved website reviews: {flag ID: record}."""
    content = read_json(REVIEWS_FILE, {"reviews": {}})
    return content.get("reviews", {})


def decision_time(record):
    """When "Manually resolved" was last ticked or unticked."""
    return record.get("decision_at") or record.get("resolved_at") or ""


# ==============================================
# THE MAIN STEP
# ==============================================

def apply_reviews(current_df, reviews, applied):
    """Copy new website changes into the master record.

    current_df  the master record (one row per flag)
    reviews     website reviews, {flag ID: record}
    applied     what earlier runs already copied, {flag ID: {...}}

    Returns (updated master record, updated "applied" memory, summary,
    list of website reviews whose flag is not in this run's records).
    """
    df = current_df.copy()
    for column in (SITE_COMMENT_COLUMN, NETWORK_COMMENT_COLUMN,
                   RESOLVED_COLUMN):
        if column not in df.columns:
            df[column] = ""
        df[column] = df[column].fillna("").astype(str)

    summary = {
        "site_comments": 0,
        "network_comments": 0,
        "resolved": 0,
        "unresolved": 0,
        "rows_changed": 0,
        "not_in_this_run": 0,
    }
    if not reviews:
        return df, applied, summary, []

    # 1. Only compute IDs for participants that have website reviews.
    #    (Much faster than computing an ID for every flag.)
    wanted = set()
    everyone = False
    for record in reviews.values():
        network = clean(record.get("network", "")).upper()
        participant = clean(record.get("participant", ""))
        if network and participant:
            wanted.add((network, participant))
        else:
            everyone = True   # missing details: check every flag

    networks = df["network"].fillna("").astype(str).str.strip().str.upper()
    subjects = df["subject"].fillna("").astype(str).str.strip()
    if everyone:
        candidates = df.index
    else:
        pairs = list(zip(networks, subjects))
        candidates = df.index[[pair in wanted for pair in pairs]]

    # 2. Flag ID -> row(s) in the master record.
    rows_for_flag = {}
    for index in candidates:
        row = df.loc[index]
        variable, message = split_entry(str(row["error_message"]))
        if not variable:
            continue
        key = flag_key(
            networks[index],
            subjects[index],
            clean(row["displayed_timepoint"]),
            clean(row["displayed_form"]),
            f"{clean(variable)} : {clean(message)}",
        )
        rows_for_flag.setdefault(key, []).append(index)

    # 3. Copy what is new for each reviewed flag.
    changed_rows = set()
    not_found = []

    for key, record in reviews.items():
        rows = rows_for_flag.get(key)
        if not rows:
            not_found.append((key, record))
            continue

        memory = dict(applied.get(key, {}))

        # A website change counts as new if its time OR its value differs
        # from what was copied last time (two changes can happen within
        # the same second).

        # Site explanation -> Site Comments
        comment_at = record.get("comment_at", "")
        site_text = record.get("site_comment", "")
        if comment_at and (
                comment_at != memory.get("site_comment_at")
                or site_text != memory.get("site_comment")):
            df.loc[rows, SITE_COMMENT_COLUMN] = site_text
            memory["site_comment_at"] = comment_at
            memory["site_comment"] = site_text
            summary["site_comments"] += 1
            changed_rows.update(rows)

        # Network QC comment -> Network Comments
        network_at = record.get("network_comment_at", "")
        network_text = record.get("network_comment", "")
        if network_at and (
                network_at != memory.get("network_comment_at")
                or network_text != memory.get("network_comment")):
            df.loc[rows, NETWORK_COMMENT_COLUMN] = network_text
            memory["network_comment_at"] = network_at
            memory["network_comment"] = network_text
            summary["network_comments"] += 1
            changed_rows.update(rows)

        # Manually resolved -> "Y" (or removed, if unticked)
        decided_at = decision_time(record)
        is_resolved = bool(record.get("resolved"))
        if decided_at and (
                decided_at != memory.get("decision_at")
                or is_resolved != memory.get("resolved")):
            if is_resolved:
                df.loc[rows, RESOLVED_COLUMN] = RESOLVED_VALUE
                summary["resolved"] += 1
            else:
                # A new untick on the website removes the "Y", whoever
                # wrote it (the dashboard shows every manually resolved
                # flag, so unticking there is a real decision).
                df.loc[rows, RESOLVED_COLUMN] = ""
                summary["unresolved"] += 1
            changed_rows.update(rows)
            memory["decision_at"] = decided_at
            memory["resolved"] = is_resolved

        applied[key] = memory

    summary["rows_changed"] = len(changed_rows)
    summary["not_in_this_run"] = len(not_found)
    return df, applied, summary, not_found


def write_not_found_report(path, not_found):
    """List website reviews whose flag is not in this run's records."""
    columns = ["flag_key", "network", "participant", "timepoint", "form",
               "variable", "message", "site_comment", "network_comment",
               "resolved"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for key, record in not_found:
            writer.writerow([key] + [record.get(c, "") for c in columns[1:]])


def print_summary(summary, not_found_path=None):
    print("[apply_web_reviews] Copied from the review website:")
    print(f"  Site explanations   -> Site Comments:      {summary['site_comments']}  (new, edited or cleared)")
    print(f"  Network comments    -> Network Comments:   {summary['network_comments']}  (new, edited or cleared)")
    print(f"  Manually resolved   -> 'Y':                {summary['resolved']}")
    print(f"  Unticked on the website ('Y' removed):     {summary['unresolved']}")
    print(f"  Master-record rows changed:                {summary['rows_changed']}")
    if summary["not_in_this_run"]:
        print(f"  Not in this run's flags (kept, retried next run): "
              f"{summary['not_in_this_run']}")
        if not_found_path:
            print(f"    listed in {not_found_path}")


# ==============================================
# CALLED FROM THE PIPELINE
# ==============================================

def apply_to_pipeline(calc_resolved):
    """Run this step inside run_qc.py (see generate_reports_main.py).

    calc_resolved is the pipeline's CalculateResolvedErrors object. We use
    its own read/write functions for the master record, so the file is
    read and written exactly the way the pipeline already does it.
    """
    try:
        outputs = Path(f"{calc_resolved.output_path}combined_outputs")
        applied_path = outputs / "web_reviews_applied.json"
        not_found_path = outputs / "web_reviews_not_in_this_run.csv"

        reviews = load_website_reviews()
        if not reviews:
            print("[apply_web_reviews] No website reviews yet. Nothing to copy.")
            return

        applied = read_json(applied_path, {})
        current = calc_resolved._read_current()
        updated, applied, summary, not_found = apply_reviews(
            current, reviews, applied)

        if summary["rows_changed"]:
            calc_resolved._write_current(updated)
        write_json_safely(applied_path, applied)
        write_not_found_report(not_found_path, not_found)
        print_summary(summary, not_found_path)

    except Exception as error:   # never stop the pipeline because of this
        print(
            "[apply_web_reviews] WARNING: website comments and decisions "
            f"were NOT copied this run ({type(error).__name__}: {error}). "
            "The trackers are built as usual. Nothing is lost: website "
            "changes stay saved and will be copied on the next run."
        )


# ==============================================
# DRY RUN (changes nothing)
# ==============================================

def dry_run():
    """Show what would be copied, without writing anything."""
    import pandas as pd

    config_path = _MAIN_DIR.parent / "config.json"
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    output_path = config["paths"]["output_path"]
    if config.get("testing_enabled") == "True":
        output_path += "testing/"
    outputs = Path(f"{output_path}combined_outputs")
    current_path = outputs / "current_output" / "combined_qc_flags.parquet"

    print(f"Website reviews: {REVIEWS_FILE}")
    print(f"Master record:   {current_path}")
    print(f"  (last updated {datetime.fromtimestamp(os.path.getmtime(current_path)):%Y-%m-%d %H:%M})")
    print()

    reviews = load_website_reviews()
    applied = read_json(outputs / "web_reviews_applied.json", {})
    current = pd.read_parquet(current_path)
    _, _, summary, _ = apply_reviews(current, reviews, applied)
    print(f"Website reviews saved: {len(reviews)}")
    print_summary(summary)
    print()
    print("DRY RUN: nothing was written.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", required=True,
                        help="Show what would be copied; write nothing.")
    parser.parse_args()
    dry_run()