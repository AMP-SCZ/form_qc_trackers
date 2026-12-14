"""Check that dashboard flag IDs match the QC pipeline's own records.

READ-ONLY: this script changes nothing. It only reads two files and
prints counts.

Why
---
Saved comments are attached to flag IDs shown on the dashboard. Later,
the Excel sync step will find each flag in the pipeline's records
(combined_qc_flags.parquet) by computing the same ID there. This script
measures how many dashboard IDs can be found that way, and for the
ones that cannot, explains why.

How to run (from the folder that contains "analyze_flags")
-----------------------------------------------------------
    python -m analyze_flags.qc_dashboard.check_flag_ids \\
        --portal  analyze_flags/qc_dashboard/formqc_portal.html \\
        --parquet /path/to/current_output/combined_qc_flags.parquet

What is printed is safe to share: counts, timepoint and form names, and
message TEMPLATES (dates, numbers and IDs replaced by placeholders such
as <date>, <num>, <id>). No participant IDs or actual values.
"""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime

import pandas as pd

from analyze_flags.qc_dashboard.canonicalize import (
    canonicalize_message,
    split_entry,
)
from analyze_flags.qc_dashboard.participant_qc_tab import clean, flag_key


PAYLOAD_START = "const payload = "

REASONS = {
    "A": "Participant not in pipeline records at all",
    "B": "Participant found, but not at this timepoint + form",
    "B2": "Timepoint or form spelled differently",
    "C1": "Same check, but values in the message changed",
    "C2": "Same variable, but message worded differently",
    "D": "Participant/timepoint/form found, but not this variable",
    "E": "Only spacing or capital letters differ",
}


def loose(text):
    """Lower-case and collapse spaces, for 'almost the same' comparisons."""
    return re.sub(r"\s+", " ", clean(text)).casefold()


def modified(path):
    return datetime.fromtimestamp(os.path.getmtime(path)).strftime(
        "%Y-%m-%d %H:%M"
    )


# ==============================================
# 1. FLAGS ON THE DASHBOARD
# ==============================================

def dashboard_flags(portal_path):
    """Read every flag (with its details) from the dashboard page.

    Returns {network: [dict per flag]}.
    """
    with open(portal_path, encoding="utf-8") as handle:
        page = handle.read()

    start = page.find(PAYLOAD_START)
    if start == -1:
        raise SystemExit(
            "Could not find the participant data in the dashboard page. "
            "Was it generated with the updated participant_qc_tab.py?"
        )
    start += len(PAYLOAD_START)
    payload, _ = json.JSONDecoder().raw_decode(page[start:])

    result = {}
    for network, participants in payload["records"].items():
        flags = []
        for participant in participants:
            for visit in participant["timepoints"]:
                for form in visit["forms"]:
                    for flag in form["flags"]:
                        if not flag.get("key"):
                            continue
                        flags.append({
                            "key": flag["key"],
                            "subject": participant["id"],
                            "timepoint": visit["name"],
                            "form": form["name"],
                            "variable": flag.get("variable", ""),
                            "message": flag.get("message", ""),
                        })
        result[network.upper()] = flags
    return result


# ==============================================
# 2. THE PIPELINE'S RECORDS
# ==============================================

class PipelineRecords:
    """The pipeline's flags, organised for quick look-ups."""

    def __init__(self, parquet_path):
        columns = [
            "network", "subject", "displayed_timepoint",
            "displayed_form", "error_message",
        ]
        frame = pd.read_parquet(parquet_path, columns=columns)

        self.keys = defaultdict(set)          # network -> flag IDs
        self.subjects = defaultdict(set)      # network -> participants
        # (network, subject, timepoint, form) -> {variable: [messages]}
        self.by_place = defaultdict(lambda: defaultdict(list))
        # same, but with loosely-compared timepoint and form
        self.loose_places = defaultdict(set)  # (network, subject) -> {(tp, form)}

        for row in frame.itertuples(index=False):
            variable, message = split_entry(str(row.error_message))
            if not variable:
                continue
            network = clean(row.network).upper()
            subject = clean(row.subject)
            timepoint = clean(row.displayed_timepoint)
            form = clean(row.displayed_form)
            variable = clean(variable)
            message = clean(message)

            self.keys[network].add(flag_key(
                network, subject, timepoint, form,
                f"{variable} : {message}",
            ))
            self.subjects[network].add(subject)
            self.by_place[(network, subject, timepoint, form)][
                variable].append(message)
            self.loose_places[(network, subject)].add(
                (loose(timepoint), loose(form), timepoint, form)
            )

    def reason(self, network, flag):
        """Why can this dashboard flag not be found? Returns (code, extra)."""
        subject = flag["subject"]
        if subject not in self.subjects[network]:
            return "A", None

        place = (network, subject, flag["timepoint"], flag["form"])
        if place not in self.by_place:
            for tp_loose, form_loose, tp, form in self.loose_places[
                    (network, subject)]:
                if (tp_loose == loose(flag["timepoint"])
                        and form_loose == loose(flag["form"])):
                    return "B2", (
                        f'dashboard "{flag["timepoint"]}" / "{flag["form"]}"'
                        f'  vs  pipeline "{tp}" / "{form}"'
                    )
            return "B", None

        messages = self.by_place[place].get(flag["variable"])
        if not messages:
            return "D", None

        if any(loose(m) == loose(flag["message"]) for m in messages):
            return "E", None

        dash_template = canonicalize_message(flag["variable"], flag["message"])
        pipe_templates = [
            canonicalize_message(flag["variable"], m) for m in messages
        ]
        if dash_template in pipe_templates:
            return "C1", None

        return "C2", (
            f"dashboard: {dash_template}\n"
            f"      pipeline:  {pipe_templates[0]}"
        )


# ==============================================
# 3. COMPARE AND EXPLAIN
# ==============================================

def main():
    parser = argparse.ArgumentParser(
        description="Check dashboard flag IDs against pipeline records."
    )
    parser.add_argument("--portal", required=True,
                        help="Path to formqc_portal.html")
    parser.add_argument("--parquet", required=True,
                        help="Path to current_output/combined_qc_flags.parquet")
    args = parser.parse_args()

    print(f"Dashboard page last updated:   {modified(args.portal)}")
    print(f"Pipeline records last updated: {modified(args.parquet)}")
    print()
    print("Reading dashboard...")
    on_dashboard = dashboard_flags(args.portal)
    print("Reading pipeline records (this can take a minute)...")
    records = PipelineRecords(args.parquet)
    print()

    all_good = True
    for network, flags in on_dashboard.items():
        total = len(flags)
        duplicates = sum(
            count - 1
            for count in Counter(f["key"] for f in flags).values()
            if count > 1
        )
        missing = [f for f in flags if f["key"] not in records.keys[network]]
        found = total - len(missing)
        percent = 100.0 * found / total if total else 100.0

        print("=" * 60)
        print(network)
        print("=" * 60)
        print(f"  Flags on dashboard:          {total:,}")
        print(f"  Found in pipeline records:   {found:,} ({percent:.2f}%)")
        print(f"  Not found:                   {len(missing):,}")
        print(f"  Duplicate IDs on dashboard:  {duplicates:,}")

        if missing:
            reasons = Counter()
            examples = defaultdict(Counter)
            missing_by_form = Counter()
            for flag in missing:
                code, extra = records.reason(network, flag)
                reasons[code] += 1
                missing_by_form[flag["form"]] += 1
                if extra:
                    examples[code][extra] += 1

            print()
            print("  Why they were not found:")
            for code, count in reasons.most_common():
                print(f"    {code:<3} {REASONS[code]:<55} {count:,}")

            print()
            print("  Forms with the most unmatched flags:")
            for form, count in missing_by_form.most_common(8):
                print(f"    {count:>6,}  {form}")

            for code in ("B2", "C2"):
                if examples[code]:
                    print()
                    print(f"  Most common examples for {code} "
                          f"({REASONS[code]}):")
                    for text, count in examples[code].most_common(5):
                        print(f"    [{count:,}x] {text}")
        print()

        if percent < 99.0 or duplicates:
            all_good = False

    if all_good:
        print("RESULT: IDs match. Safe to build the Excel sync.")
    else:
        print("RESULT: Some IDs do not match. Send this whole output.")


if __name__ == "__main__":
    main()