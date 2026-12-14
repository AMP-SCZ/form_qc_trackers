"""Standalone calculated-field report (not part of the QC pipeline).

Runs the same calculated-field check as the pipeline, but:
  * shows ALL mismatches, including the "0 vs blank" ones the tracker hides
  * writes nothing to the trackers, the parquet or the pipeline output folders
  * saves two Excel files next to this script:
        calc_fields_all_flags_PRONET.xlsx
        calc_fields_all_flags_PRESCIENT.xlsx
    each with a Summary tab and one tab per form.

Put this file in the repo's  main/  folder (next to qc_forms/, utils/ ...)
and run:
    python calc_fields_all_flags.py
"""

import copy
import inspect
import json
import os
import re
import sys
from collections import Counter
from decimal import Decimal
from types import SimpleNamespace

import pandas as pd

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(1, HERE)

from utils.utils import Utils  # noqa: E402
from qc_forms.qc_types.calc_field_checks import (  # noqa: E402
    CalcFieldChecks,
    _display,
    _is_blank,
    _is_number,
)
from process_variables.transform_calculated_fields import (  # noqa: E402
    normalize_calculation_input,
)

# Keep the fields the pipeline excludes (MRI session date pieces + any in
# config excluded_fields)? True = keep them out, False = check them too.
KEEP_EXCLUSIONS = True

# Only participants the tracker includes (same rules as the pipeline:
# leaves out negative screens, not-included and withdrawn participants).
# False = everyone in the data, screen failures included.
TRACKER_PARTICIPANTS_ONLY = True

ILLEGAL_EXCEL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
MAX_CELL = 32000


# ---------------------------------------------------------------------------
# Data loading: same visit files the pipeline uses
def load_visit(qc, network, tp):
    csv_path = (f'{qc.comb_csv_path}AMPSCZ-combined-redcap_'
                f'{tp.replace("month", "month_").replace("floating", "floating_forms")}'
                f'_{network.replace("PRONET", "ProNET")}-day1to1.csv')
    try:
        from utils.db_loader import read_combined
    except ImportError:
        read_combined = None

    if read_combined is not None:
        params = list(inspect.signature(read_combined).parameters)
        first = params[0] if params else ""
        if "network" in params and ("tp" in params or "timepoint" in params):
            key = "tp" if "tp" in params else "timepoint"
            return read_combined(network=network, **{key: tp})
        if "path" in first or "csv" in first or "file" in first:
            return read_combined(csv_path)
        raise RuntimeError(
            f"Don't know how to call read_combined{inspect.signature(read_combined)}. "
            f"Copy the read_combined(...) line from qc_forms_main.py into "
            f"load_visit() in this script.")

    return pd.read_csv(csv_path, keep_default_na=False, encoding="utf-8",
                       low_memory=False)


# ---------------------------------------------------------------------------
class AllFlagsCalcCheck(CalcFieldChecks):
    """Same check, but keeps 0-vs-blank rows and returns plain rows."""

    def __init__(self, network, form_check_info):
        super().__init__(network, form_check_info)
        self.hide_encoding_zero = False
        if not KEEP_EXCLUSIONS:
            self.excluded_fields = set()
        self.rows = []

    def _emit(self, timepoint, cohort, form, variable, record, event_data,
              stored_raw, expected, notes, dropped_decimals=False,
              keep=False):
        subject = str(record.get("subjectid", ""))
        identity = (self.network, subject, timepoint, variable)
        if identity in self._emitted:
            return
        self._emitted.add(identity)

        # Same participant rules as FormCheck.create_row_output.
        recruitment = str(record.get("recruitment_status_v2", "")).strip()
        withdrawn = str(record.get("visit_status_string", "")).strip() == "removed"
        inclusion = str(self.subject_info.get(subject, {}).get(
            "inclusion_status", "")).strip()
        reasons = []
        if withdrawn and self.config_info.get("withdrawn_enabled") is not True:
            reasons.append("withdrawn")
        if (self.config_info.get("recruited_only") is True
                and recruitment.lower() != "recruited"):
            reasons.append("not recruited")
        if inclusion.lower() != "included":
            reasons.append("not included")
        if recruitment.lower() == "negative_screen":
            reasons.append("negative screen")
        if reasons and TRACKER_PARTICIPANTS_ONLY:
            self.metrics["participant_not_in_tracker"] += 1
            return
        self.metrics["mismatched"] += 1

        catalog = self.catalog
        entry = catalog.calculations[variable]
        stored = ("" if _is_blank(stored_raw) else str(stored_raw).strip()) \
            if keep else normalize_calculation_input(stored_raw)
        inputs_text, with_missing = self._input_values(
            variable, record, event_data)
        kind, cause, action = self._classify(
            variable, stored, expected, with_missing, dropped_decimals,
            stored_raw, keep)

        stored_zero = _is_number(stored, Decimal(0))
        expected_zero = _is_number(expected, Decimal(0))
        if stored == "" and expected_zero:
            zero_blank = "Stored blank, formula 0"
        elif stored_zero and expected == "":
            zero_blank = "Stored 0, formula blank"
        else:
            zero_blank = ""
        # Would the pipeline tracker hide this row?
        hidden = bool(zero_blank) and not catalog.can_give_zero.get(
            variable, True)

        self.rows.append({
            "Subject": subject,
            "Site": subject[:2],
            "Cohort": cohort.upper(),
            "Visit": timepoint,
            "Form": form,
            "Variable": variable,
            "Label": catalog.labels.get(variable, variable),
            "Stored": _display(stored_raw),
            "Expected": _display(expected),
            "0 vs blank": zero_blank,
            "Hidden in tracker": "Yes" if hidden else "No",
            "Mismatch type": kind,
            "Likely cause": cause,
            "Action": action,
            "Inputs used": inputs_text,
            "Formula (labels)": catalog.readable.get(variable, ""),
            "REDCap formula": str(entry.get("original_calculation", "")),
            "Notes": " ".join(notes),
        })


# ---------------------------------------------------------------------------
def clean(value):
    if isinstance(value, str):
        value = ILLEGAL_EXCEL_CHARS.sub("", value)
        if len(value) > MAX_CELL:
            value = value[:MAX_CELL] + " ... (truncated)"
    return value


def sheet_name(form, used):
    name = re.sub(r"[\[\]:*?/\\]", "_", form)[:31] or "form"
    base, n = name, 2
    while name.lower() in used:
        suffix = f"_{n}"
        name = base[:31 - len(suffix)] + suffix
        n += 1
    used.add(name.lower())
    return name


WIDTHS = {"Subject": 12, "Site": 6, "Cohort": 8, "Visit": 11, "Form": 28,
          "Variable": 28, "Label": 40, "Stored": 12, "Expected": 12,
          "0 vs blank": 22, "Hidden in tracker": 10, "Mismatch type": 34,
          "Likely cause": 50, "Action": 40, "Inputs used": 60,
          "Formula (labels)": 60, "REDCap formula": 60, "Notes": 30}


def format_sheet(ws, columns):
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for i, col in enumerate(columns, start=1):
        ws.column_dimensions[get_column_letter(i)].width = WIDTHS.get(col, 18)
        ws.cell(row=1, column=i).font = Font(bold=True)
    wrap = Alignment(wrap_text=True, vertical="top")
    long_cols = [i for i, c in enumerate(columns, start=1)
                 if c in ("Label", "Likely cause", "Action", "Inputs used",
                          "Formula (labels)", "REDCap formula", "Notes")]
    for row in ws.iter_rows(min_row=2):
        for i in long_cols:
            row[i - 1].alignment = wrap


def write_excel(network, rows):
    path = os.path.join(HERE, f"calc_fields_all_flags_{network}.xlsx")
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(WIDTHS))
    df = df.map(clean) if hasattr(df, "map") else df.applymap(clean)
    df = df.sort_values(["Form", "Variable", "Subject", "Visit"],
                        kind="stable") if not df.empty else df

    summary = (df.assign(
        zero_blank=df["0 vs blank"] != "",
        hidden=df["Hidden in tracker"] == "Yes")
        .groupby("Form")
        .agg(**{"All flags": ("Variable", "size"),
                "0 vs blank": ("zero_blank", "sum"),
                "Hidden in tracker": ("hidden", "sum"),
                "Subjects": ("Subject", "nunique"),
                "Variables": ("Variable", "nunique")})
        .reset_index()) if not df.empty else pd.DataFrame(
        columns=["Form", "All flags", "0 vs blank", "Hidden in tracker",
                 "Subjects", "Variables"])
    if not summary.empty:
        in_tracker = df[df["Hidden in tracker"] == "No"]
        summary["Shown in tracker"] = summary["Form"].map(
            in_tracker["Form"].value_counts()).fillna(0).astype(int)
        summary = summary.sort_values("All flags", ascending=False)
        total = summary.drop(columns="Form").sum(numeric_only=True)
        total["Subjects"] = df["Subject"].nunique()
        total["Variables"] = df["Variable"].nunique()
        summary = pd.concat([summary, pd.DataFrame(
            [{"Form": "TOTAL", **total.to_dict()}])], ignore_index=True)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        ws = writer.sheets["Summary"]
        format_sheet(ws, list(summary.columns))
        for i in range(1, len(summary.columns) + 1):
            ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = \
                40 if i == 1 else 16

        used = {"summary"}
        for form, part in df.groupby("Form", sort=True):
            name = sheet_name(form, used)
            part.to_excel(writer, sheet_name=name, index=False)
            format_sheet(writer.sheets[name], list(part.columns))
    return path, df


# ---------------------------------------------------------------------------
DEPENDENCY_FILES = [
    "subject_info", "general_check_vars", "important_form_vars",
    "forms_per_timepoint", "converted_branching_logic",
    "excluded_branching_logic_vars", "team_report_forms",
    "grouped_variables", "variables_added_later", "variable_exclusions",
    "raw_csv_conversions", "variable_ranges",
    "earliest_latest_dates_per_tp", "missingness_domain_forms",
]


def build_form_check_info(utils, config):
    """The same inputs qc_forms_main gives every check, without importing
    qc_forms_main (which loads every other check too)."""
    info = {"cognition_csvs": {}, "config_info": config}
    for name in DEPENDENCY_FILES:
        try:
            info[name] = utils.load_dependency_json(f"{name}.json")
        except FileNotFoundError:
            info[name] = {}
            print(f"  note: {name}.json not found, using an empty one")
    # Cohort keys in both cases, as qc_forms_main does.
    schedule = info["forms_per_timepoint"]
    aliased = dict(schedule)
    for key, value in schedule.items():
        stripped = str(key).strip()
        for alias in (stripped.lower(), stripped.upper()):
            aliased.setdefault(alias, value)
    info["forms_per_timepoint"] = aliased
    return info


def main():
    utils = Utils()
    with open(os.path.join(utils.absolute_path, "config.json")) as file:
        config = json.load(file)
    qc = SimpleNamespace(comb_csv_path=config["paths"]["combined_csv_path"])

    # Private copy of the config: check on, nothing hidden. config.json on
    # disk is not touched.
    config = copy.deepcopy(config)
    settings = dict(config.get("calc_field_checks", {}) or {})
    settings["enabled"] = True
    settings["hide_blank_vs_zero_encoding"] = False
    config["calc_field_checks"] = settings
    form_check_info = build_form_check_info(utils, config)

    tp_list = utils.create_timepoint_list()
    for network in utils.pipeline_networks:
        print(f"\n=== {network} ===")
        check = AllFlagsCalcCheck(network, form_check_info)
        check.config_info = config
        for tp in tp_list:
            try:
                combined_df = load_visit(qc, network, tp)
            except FileNotFoundError:
                print(f"  {tp}: no data, skipped")
                continue
            print(f"  {tp}: {len(combined_df)} rows")
            check.collect(tp, combined_df)
        check()  # cross-visit formulas + summary printout

        path, df = write_excel(network, check.rows)
        counts = Counter(df["0 vs blank"] != "") if not df.empty else {}
        print(f"  -> {len(df)} flags "
              f"({counts.get(True, 0)} are 0 vs blank, "
              f"{(df['Hidden in tracker'] == 'Yes').sum() if not df.empty else 0}"
              f" hidden in the tracker)")
        if TRACKER_PARTICIPANTS_ONLY:
            print(f"  ({check.metrics['participant_not_in_tracker']} flags left "
                  f"out: participants the tracker does not include)")
        print(f"  saved {path}")


if __name__ == "__main__":
    main()