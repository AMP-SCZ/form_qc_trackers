"""Calculated-field check: recompute every REDCap calculated field.

For each network, every visit's combined dataframe is passed to ``collect``
(the same dataframe the other checks use, loaded from the DB by
``read_combined``). Each calculated field is recomputed from the formula in
the live data dictionary (``calc_field_checks.data_dictionary_path`` in
config.json) and compared with the stored value. Every difference becomes one
QC row routed to the "Calculated Fields" report (tab).

How a field is checked
----------------------
* Only forms that are scheduled for the subject's cohort and visit, are not
  marked missing, and have at least one real answer are checked.
* Fields hidden by branching logic are skipped.
* One step only: when a formula uses another calculated field, the stored
  value of that field is used. A mismatch therefore points at the field
  itself, not at something earlier in the chain.
* Missing codes (-3, -9, -99, 999 and the 1901/1903/1909 dates) count as
  blank, as in the study's Rule-H policy.
* Values are compared as numbers; rounding-only differences
  (stored 4.67, formula 4.6667) are ignored.
* Formulas that read other visits ([baseline_arm_1][...]) are checked after
  the network's last visit has been collected, like the ac31 PSYCHS check.

The flag text (error_message) is deliberately the same for every mismatch of
a field, because the tracker uses it to recognise the same flag from one run
to the next. Values and explanations go in separate calc_* columns.
"""

from __future__ import annotations

import html
import os
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from types import SimpleNamespace
from typing import Any

import pandas as pd

parent_dir = "/".join(os.path.realpath(__file__).split("/")[0:-3])
sys.path.insert(1, parent_dir)

from qc_forms.form_check import FormCheck
from process_variables.transform_calculated_fields import (
    BinaryNode,
    CallNode,
    FieldNode,
    LiteralNode,
    NumberNode,
    TransformCalculatedFields,
    translate_redcap_calculation,
    evaluate_converted_calculation,
    is_calculation_missing_code,
    normalize_calculation_input,
    redcap_truthy,
)
import process_variables.transform_calculated_fields as _translator
from discover_errors.calculated_field_mismatches import (
    build_safe_branching_rules,
    values_match,
)


CHECK_ID = "CALC-001"
FLAG_TEXT = "Calculated value does not match its data dictionary formula."

# Columns create_row_output and the form filters read from a row.
SYSTEM_COLUMNS = (
    "subjectid", "visit_status", "visit_status_string",
    "recruitment_status_v2", "cohort",
)
AUTO_FILL_TAGS = re.compile(
    r"@(DEFAULT|CALCTEXT|CALCDATE|NOW|TODAY|SETVALUE)\b", re.I)
NON_ANSWER_TYPES = {"calc", "descriptive", "file"}
MAX_FORMULA_CHARS = 2000
MAX_INPUTS_SHOWN = 15
MAX_TRANSLATED_VARS = 20

DD_VAR = "Variable / Field Name"
DD_FORM = "Form Name"
DD_TYPE = "Field Type"
DD_LABEL = "Field Label"
DD_CHOICES = "Choices, Calculations, OR Slider Labels"
DD_ANNOTATION = "Field Annotation"
DD_IDENTIFIER = "Identifier?"
DD_VALIDATION = "Text Validation Type OR Show Slider Number"

# Fields that never match the date-shifted export by design: they hold the
# real (unshifted) MRI date. Extra fields can be listed in config.json under
# calc_field_checks.excluded_fields.
DEFAULT_EXCLUDED_FIELDS = (
    "chrmri_session_day", "chrmri_session_month", "chrmri_session_year")

# Formulas that test for missing codes themselves (e.g. "if any count is -9,
# give 999"). They must see the raw codes, not blanks.
TESTS_MISSING_CODES = re.compile(
    r"(?:=|<>|!=)\s*['\"]?-(?:3|9|99|300|900)\b|\b999\b")

# PRESCIENT stores date-times as 2023-10-09T23:00:00+00:00; REDCap formulas
# (datediff) expect 2023-10-09 23:00.
ISO_DATETIME = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})(?::\d{2}(?:\.\d+)?)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?$")

# Values of these fields are never written to the tracker (sites see it).
SENSITIVE_NAME = re.compile(
    r"(?:_dob$|_mob$|_yob$|^chrguid_|guid|(?:^|_)(?:name|signature|email|"
    r"phone|address|barcode)(?:_|$))", re.IGNORECASE)


def _event_token(timepoint: str) -> str:
    """'month1' -> 'month_1', 'floating' -> 'floating_forms'."""
    match = re.fullmatch(r"month(\d+)", timepoint)
    if match:
        return f"month_{match.group(1)}"
    if timepoint == "floating":
        return "floating_forms"
    return timepoint


def _arm(cohort: str) -> str:
    return "2" if cohort == "hc" else "1"


def _runtime_key(reference: dict) -> str:
    variable = str(reference["variable"])
    choice = reference.get("choice")
    return variable if choice is None else f"{variable}___{choice}"


def _clean_label(text: Any) -> str:
    text = html.unescape(re.sub(r"<[^>]*>", " ", str(text or "")))
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= 80 else text[:77] + "..."


def _parse_choices(field_type: str, raw: str) -> dict[str, str]:
    if field_type == "yesno":
        return {"1": "Yes", "0": "No"}
    if field_type == "truefalse":
        return {"1": "True", "0": "False"}
    if field_type not in {"radio", "dropdown", "checkbox"}:
        return {}
    choices = {}
    for part in str(raw or "").split("|"):
        if "," in part:
            code, label = part.split(",", 1)
            choices[code.strip()] = _clean_label(label)
    return choices


def _code_text(value: Any) -> str:
    """'2.0' -> '2' so choice codes match however the value was stored."""
    text = str(value).strip()
    try:
        number = Decimal(text)
        if number.is_finite() and number == number.to_integral_value():
            return str(int(number))
    except (InvalidOperation, ValueError):
        pass
    return text


def _is_blank(value: Any) -> bool:
    return str(value).strip() in ("", "nan", "None", "NaN")


def _display(value: Any) -> str:
    return "blank" if _is_blank(value) else str(value)


def _rounding_only(stored: Any, expected: Any) -> bool:
    """True when the stored number is the formula result rounded to the
    stored number's own decimal places (4.67 vs 4.6667)."""
    try:
        stored_number = Decimal(str(stored).strip())
        expected_number = Decimal(str(expected).strip())
    except (InvalidOperation, ValueError):
        return False
    if not (stored_number.is_finite() and expected_number.is_finite()):
        return False
    exponent = stored_number.as_tuple().exponent
    if not isinstance(exponent, int) or exponent >= 0:
        return False
    half_step = Decimal(5) * Decimal(10) ** (exponent - 1)
    return abs(stored_number - expected_number) <= half_step + Decimal("1e-12")


_COMPARISONS = {"=", "<>", "!=", "<", ">", "<=", ">=", "and", "or"}


def _possible_results(node) -> set[str]:
    """What kinds of value a formula can return: 'zero', 'number' (math,
    comparison or a copied field, so possibly 0), 'sum' (sum(), which is 0
    only when every item is blank), 'blank', 'other'."""
    if isinstance(node, CallNode):
        name = node.function.lower()
        if name == "if":
            results = _possible_results(node.arguments[1])
            if len(node.arguments) > 2:
                results |= _possible_results(node.arguments[2])
            else:
                results.add("blank")
            return results
        if name in ("left", "mid", "right", "concat"):
            return {"other"}
        return {"sum"} if name == "sum" else {"number"}
    if isinstance(node, (NumberNode, LiteralNode)):
        text = str(getattr(node, "raw", getattr(node, "value", ""))).strip()
        if text == "":
            return {"blank"}
        try:
            return {"zero"} if float(text) == 0 else {"other"}
        except ValueError:
            return {"other"}
    return {"number"}


def _formula_can_give_zero(formula: str) -> bool:
    """False when a stored 0 cannot come from this formula, other than as
    a sum of blank items (encoding only, e.g. FIGS diagnosis flags)."""
    try:
        _, node = translate_redcap_calculation(formula)
    except Exception:
        return True
    return bool(_possible_results(node) & {"zero", "number"})


def _keep_codes(value: Any) -> Any:
    """Like the translator's input cleaning, but missing codes stay."""
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return value


def _missing_like(value: Any) -> bool:
    """Blank or a missing code (-3, -9, 999 ...)."""
    return _is_blank(value) or is_calculation_missing_code(value)


def _evaluate_keeping_codes(expression: str, row, event_data):
    """Evaluate a formula that tests for missing codes itself (e.g. "if any
    count is -9, give 999"). The translator normally turns missing codes into
    blanks, which would hide exactly what these formulas look for."""
    saved = (_translator._present_value,
             _translator.normalize_calculation_input)
    _translator._present_value = _keep_codes
    _translator.normalize_calculation_input = _keep_codes
    try:
        return evaluate_converted_calculation(expression, row, event_data)
    finally:
        (_translator._present_value,
         _translator.normalize_calculation_input) = saved


def _is_number(value: Any, target: Decimal | None = None) -> bool:
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        return False
    if not number.is_finite():
        return False
    return target is None or number == target


class _CalcCatalog:
    """Everything derived from the data dictionary, built once per run."""

    def __init__(self, dictionary_df: pd.DataFrame):
        self.version = dictionary_df.attrs.get("dictionary_version", "")
        self.source = dictionary_df.attrs.get("dictionary_source", "")

        all_calcs = TransformCalculatedFields(dictionary_df)()
        self.calculations = {
            variable: entry for variable, entry in all_calcs.items()
            if entry.get("status") == "converted"}
        self.not_converted = {
            variable: entry.get("error", "")
            for variable, entry in all_calcs.items()
            if entry.get("status") != "converted"}
        self.branching_rules, _ = build_safe_branching_rules(self.calculations)

        self.labels: dict[str, str] = {}
        self.choices: dict[str, dict[str, str]] = {}
        self.answer_fields: dict[str, set[str]] = defaultdict(set)
        self.identifiers: set[str] = set()
        self.date_fields: set[str] = set()
        self.datetime_fields: set[str] = set()
        for row in dictionary_df.itertuples(index=False):
            values = dict(zip(dictionary_df.columns, row))
            variable = str(values.get(DD_VAR, "")).strip()
            form = str(values.get(DD_FORM, "")).strip()
            field_type = str(values.get(DD_TYPE, "")).strip().lower()
            if not variable:
                continue
            self.labels[variable] = _clean_label(values.get(DD_LABEL, ""))
            is_choice_field = field_type in (
                "dropdown", "radio", "checkbox", "yesno", "truefalse", "calc")
            if (str(values.get(DD_IDENTIFIER, "")).strip().lower() == "y"
                    or (SENSITIVE_NAME.search(variable) and not is_choice_field)):
                self.identifiers.add(variable)
            self.choices[variable] = _parse_choices(
                field_type, values.get(DD_CHOICES, ""))
            validation = str(values.get(DD_VALIDATION, "") or "").lower()
            if validation.startswith("datetime"):
                self.datetime_fields.add(variable)
            elif validation.startswith("date"):
                self.date_fields.add(variable)
            annotation = str(values.get(DD_ANNOTATION, "") or "")
            if (field_type not in NON_ANSWER_TYPES
                    and not AUTO_FILL_TAGS.search(annotation)):
                self.answer_fields[form].add(variable)

        # Targets grouped by form; formulas that read other visits are
        # evaluated at the end of the network.
        self.targets_by_form: dict[str, list[str]] = defaultdict(list)
        self.cross_event: set[str] = set()
        self.snapshot_keys: set[str] = set()
        for variable, entry in sorted(self.calculations.items()):
            self.targets_by_form[str(entry.get("form", ""))].append(variable)
            references = list(entry.get("references", []))
            rule = self.branching_rules.get(variable)
            if rule:
                references += list(rule.get("references", []))
            explicit = [ref for ref in references if ref.get("event")]
            if explicit:
                self.cross_event.add(variable)
                self.snapshot_keys.update(_runtime_key(ref) for ref in explicit)

        self.handles_missing = {
            variable: bool(TESTS_MISSING_CODES.search(
                str(entry.get("original_calculation", ""))))
            for variable, entry in self.calculations.items()}

        self.can_give_zero = {
            variable: _formula_can_give_zero(
                str(entry.get("original_calculation", "")))
            for variable, entry in self.calculations.items()}

        self.readable = {
            variable: self._readable_formula(
                str(entry.get("original_calculation", "")))
            for variable, entry in self.calculations.items()}

    def _readable_formula(self, formula: str) -> str:
        def replace(match: re.Match) -> str:
            first, second = match.group(1), match.group(3)
            event = None
            if second and "_arm_" in first:
                event, variable = first, second
            else:
                variable = first
            choice = None
            checkbox = re.fullmatch(r"(.+)\((.+)\)", variable)
            if checkbox:
                variable, choice = checkbox.group(1), checkbox.group(2)
            text = self.labels.get(variable) or variable
            if choice is not None:
                option = self.choices.get(variable, {}).get(choice, choice)
                text += f" [{option} ticked]"
            if event:
                text += f" (at {event})"
            return f'"{text}"'

        readable = re.sub(
            r"\[([^\[\]]+)\](\[([^\[\]]+)\])?", replace, formula)
        if len(readable) > MAX_FORMULA_CHARS:
            readable = readable[:MAX_FORMULA_CHARS] + " ... (truncated)"
        return readable

    def normalize(self, key: str, value: Any,
                  keep_missing: bool = False) -> Any:
        """Missing codes -> blank (unless keep_missing); PRESCIENT ISO
        date-times -> REDCap form."""
        if keep_missing:
            value = "" if value is None or _is_blank(value) else value
        else:
            value = normalize_calculation_input(value)
        if isinstance(value, str) and "T" in value and (
                key in self.datetime_fields or key in self.date_fields):
            match = ISO_DATETIME.match(value.strip())
            if match:
                if key in self.datetime_fields:
                    return f"{match.group(1)} {match.group(2)}"
                return match.group(1)
        return value

    def meaning(self, key: str, raw: Any) -> str:
        """What a stored value means: missing code, answer choice, tick."""
        if is_calculation_missing_code(raw):
            return "missing code"
        if "___" in key:
            return "ticked" if _code_text(raw) == "1" else "not ticked"
        return self.choices.get(key, {}).get(_code_text(raw), "")


class CalcFieldChecks(FormCheck):
    """Collects each visit of one network, then returns calculated-field
    mismatch rows in the standard QC row format."""

    _catalog_cache: dict[tuple[str, str], _CalcCatalog] = {}

    def __init__(self, network: str, form_check_info: dict):
        super().__init__("screening", network, form_check_info)
        settings = self.config_info.get("calc_field_checks", {}) or {}
        self.enabled = bool(settings.get("enabled", False))
        self.report_name = str(
            settings.get("report_name", "Calculated Fields"))
        self.excluded_fields = set(DEFAULT_EXCLUDED_FIELDS) | set(
            settings.get("excluded_fields", []) or [])
        # 0 vs blank where the formula cannot give 0 (or only as a sum of
        # blank items) is two ways of writing "nothing": counted, not flagged.
        self.hide_encoding_zero = bool(
            settings.get("hide_blank_vs_zero_encoding", True))
        self.hidden_encoding_by_form: Counter = Counter()
        self.metrics: Counter = Counter()
        self.unverifiable: dict[str, set[str]] = defaultdict(set)
        self.evaluation_errors: Counter = Counter()
        self._emitted: set[tuple] = set()
        self._pending: list[tuple] = []
        self._snapshot: dict[str, dict[str, dict]] = defaultdict(dict)
        self._columns_by_event: dict[str, set[str]] = {}
        self.catalog = self._load_catalog() if self.enabled else None

    # ------------------------------------------------------------------
    # Setup
    def _load_catalog(self) -> _CalcCatalog:
        dictionary_df = self.utils.read_calc_data_dictionary()
        key = (dictionary_df.attrs.get("dictionary_source", ""),
               dictionary_df.attrs.get("dictionary_version", ""))
        cls = type(self)
        if key not in cls._catalog_cache:
            cls._catalog_cache = {key: _CalcCatalog(dictionary_df)}
            catalog = cls._catalog_cache[key]
            print(f"[calc_field_checks] {len(catalog.calculations)} calculated "
                  f"fields from {key[0]} (version {key[1] or 'unknown'}); "
                  f"{len(catalog.not_converted)} could not be translated.")
        return cls._catalog_cache[key]

    def _status_fields(self, form: str) -> set[str]:
        info = self.important_form_vars.get(form, {})
        fields = {f"{form}_complete", info.get("missing_var", ""),
                  info.get("completion_var", ""),
                  info.get("missing_spec_var", "")}
        return {field for field in fields if field}

    def _answer_columns(self, form: str, columns: list[str]) -> list[str]:
        answers = self.catalog.answer_fields.get(form, set())
        status = self._status_fields(form)
        selected = []
        for column in columns:
            base = re.sub(r"___\w+$", "", column)
            if (base in answers and base not in status
                    and not re.search(r"_missing(_\w+)?$", base)
                    and not self._is_admin_field(base)):
                selected.append(column)
        return selected

    # ------------------------------------------------------------------
    # Per visit
    def collect(self, timepoint: str, combined_df: pd.DataFrame) -> None:
        """Check one visit's dataframe. Formulas that read other visits are
        kept and checked when the check is called."""
        if not self.enabled or combined_df.empty:
            return
        catalog = self.catalog
        columns = list(combined_df.columns)
        column_set = set(columns)
        event_token = _event_token(timepoint)
        self._columns_by_event[event_token] = column_set

        # Forms of this export that have calculated fields, with the columns
        # telling whether the form was really started.
        forms = [form for form in catalog.targets_by_form
                 if any(var in column_set
                        for var in catalog.targets_by_form[form])]
        started = {}
        for form in forms:
            answer_cols = self._answer_columns(form, columns)
            if answer_cols:
                filled = combined_df[answer_cols].astype(str).apply(
                    lambda col: ~col.str.strip().isin(
                        ["", "nan", "None", "NaN"]))
                started[form] = filled.any(axis=1).to_numpy()

        # Formula inputs missing from this export make a field uncheckable.
        uncheckable = {}
        for form in forms:
            for variable in catalog.targets_by_form[form]:
                if variable not in column_set:
                    continue
                missing = sorted({
                    _runtime_key(ref)
                    for ref in catalog.calculations[variable]["references"]
                    if not ref.get("event")
                    and _runtime_key(ref) not in column_set})
                if missing:
                    uncheckable[variable] = missing
                    self.unverifiable[variable].update(missing)

        slim_columns = set(SYSTEM_COLUMNS) | catalog.snapshot_keys
        for form in forms:
            for variable in catalog.targets_by_form[form]:
                slim_columns.add(variable)
                entry = catalog.calculations[variable]
                slim_columns.update(
                    _runtime_key(ref) for ref in entry["references"])
                rule = catalog.branching_rules.get(variable)
                if rule:
                    slim_columns.update(
                        _runtime_key(ref) for ref in rule["references"])
        slim_columns = [col for col in columns if col in slim_columns]
        records = combined_df[slim_columns].to_dict("records")

        self.timepoint = timepoint
        for position, full_row in enumerate(combined_df.itertuples()):
            record = records[position]
            subject = str(record.get("subjectid", ""))
            if subject not in self.subject_info:
                continue
            cohort = str(self.subject_info[subject].get("cohort", "")).lower()
            if cohort not in ("chr", "hc"):
                continue
            event = f"{event_token}_arm_{_arm(cohort)}"
            snapshot = {key: record[key] for key in catalog.snapshot_keys
                        if key in record}
            if snapshot:
                self._snapshot[subject][event] = snapshot

            normalized = None
            scheduled = self.forms_per_tp.get(cohort, {}).get(timepoint, [])
            for form in forms:
                if form not in started or not started[form][position]:
                    continue
                if form not in scheduled or self._form_missing(full_row, form):
                    continue
                for variable in catalog.targets_by_form[form]:
                    if (variable not in column_set or variable in uncheckable
                            or variable in self.excluded_fields):
                        continue
                    if variable in catalog.cross_event:
                        self._pending.append(
                            (timepoint, subject, cohort, form, variable, record))
                        continue
                    if normalized is None:
                        normalized = {key: catalog.normalize(key, value)
                                      for key, value in record.items()}
                    self._check_field(
                        timepoint, cohort, form, variable, record, normalized,
                        {event: normalized})

    def _form_missing(self, row, form: str) -> bool:
        if form not in self.important_form_vars:
            return False
        try:
            return bool(self.check_if_missing(row, form))
        except (KeyError, AttributeError, ValueError, TypeError):
            return False

    # ------------------------------------------------------------------
    # One field
    def _check_field(self, timepoint, cohort, form, variable, record,
                     normalized, event_data) -> None:
        catalog = self.catalog
        entry = catalog.calculations[variable]
        notes = []

        rule = catalog.branching_rules.get(variable)
        if rule is not None:
            shown = evaluate_converted_calculation(
                rule["converted_calculation"], normalized, event_data)
            if shown.status == "ok" and not redcap_truthy(shown.value):
                self.metrics["hidden_by_branching"] += 1
                return
            if shown.status != "ok":
                notes.append("Branching logic could not be evaluated.")
        elif str(entry.get("branching_logic", "")).strip():
            notes.append("Branching logic uses another calculated field "
                         "and was not checked.")

        self.metrics["checked"] += 1
        keep = catalog.handles_missing.get(variable, False)
        if keep:
            result = _evaluate_keeping_codes(
                entry["converted_calculation"], self._raw_inputs(record),
                event_data)
        else:
            result = evaluate_converted_calculation(
                entry["converted_calculation"], normalized, event_data)
        if result.status != "ok":
            self.evaluation_errors[variable] += 1
            return

        stored_raw = record.get(variable, "")
        if keep:
            # The formula itself returns missing codes (999, -9 ...), so
            # compare the codes as values.
            stored = "" if _is_blank(stored_raw) else str(stored_raw).strip()
            expected = "" if _is_blank(result.value) else result.value
        else:
            stored = normalize_calculation_input(stored_raw)
            expected = normalize_calculation_input(result.value)
        if values_match(stored, expected) or _rounding_only(stored, expected):
            self.metrics["matched"] += 1
            return
        if keep and _missing_like(stored) and _missing_like(expected):
            # Both say "missing" (e.g. stored -9, formula blank or 999).
            self.metrics["matched"] += 1
            return
        if (self.hide_encoding_zero
                and {_is_number(stored, Decimal(0)), stored == ""} == {True, False}
                and {_is_number(expected, Decimal(0)), expected == ""}
                == {True, False}
                and not catalog.can_give_zero.get(variable, True)):
            self.metrics["hidden_encoding_zero"] += 1
            self.hidden_encoding_by_form[form] += 1
            return
        dropped_decimals = (
            self.network == "PRESCIENT"
            and self._matches_without_decimals(
                entry, stored, expected, normalized, event_data))
        self._emit(timepoint, cohort, form, variable, record, event_data,
                   stored_raw, expected, notes, dropped_decimals, keep)

    def _raw_inputs(self, record) -> dict:
        """The row with missing codes kept (dates still converted), built
        once per row."""
        if getattr(self, "_raw_inputs_for", None) is not record:
            self._raw_inputs_for = record
            self._raw_inputs_map = {
                key: self.catalog.normalize(key, value, keep_missing=True)
                for key, value in record.items()}
        return self._raw_inputs_map

    @staticmethod
    def _matches_without_decimals(entry, stored, expected, normalized,
                                  event_data) -> bool:
        """True when the stored value equals the formula result with the
        decimals cut off, from the result (67.5 -> 67) or from the inputs
        (36.4 C -> 36 C -> 96.8 F): PRESCIENT's conversion."""
        def whole(value):
            try:
                number = Decimal(str(value).strip())
            except (InvalidOperation, ValueError):
                return None
            if not number.is_finite():
                return None
            return number.to_integral_value(rounding="ROUND_DOWN")

        if not _is_number(stored) or not _is_number(expected):
            return False
        if whole(expected) == Decimal(str(stored).strip()):
            return True
        truncated = dict(normalized)
        for ref in entry["references"]:
            key = _runtime_key(ref)
            if ref.get("event") is None and _is_number(truncated.get(key, "")):
                truncated[key] = str(whole(truncated[key]))
        result = evaluate_converted_calculation(
            entry["converted_calculation"], truncated, event_data)
        return result.status == "ok" and values_match(
            stored, normalize_calculation_input(result.value))

    def _input_values(self, variable, record, event_data):
        """(text, keys with missing codes) for the inputs that hold a value."""
        catalog = self.catalog
        shown, with_missing, seen = [], [], set()
        for ref in catalog.calculations[variable]["references"]:
            key = _runtime_key(ref)
            event = ref.get("event")
            if (key, event) in seen:
                continue
            seen.add((key, event))
            if event:
                raw = self._snapshot_value(record, event, key)
            else:
                raw = record.get(key, "")
            if _is_blank(raw):
                continue
            if is_calculation_missing_code(raw):
                with_missing.append(f"{key} = {raw}")
            base = re.sub(r"___\w+$", "", key)
            label = catalog.labels.get(base, "")
            meaning = catalog.meaning(key if "___" in key else base, raw)
            if base in catalog.identifiers:
                raw, meaning = "(hidden: identifier)", ""
            text = f"{key}{f' @ {event}' if event else ''} = {raw}"
            if meaning:
                text += f" ({meaning})"
            if label:
                text += f" - {label}"
            shown.append(text)
        if len(shown) > MAX_INPUTS_SHOWN:
            extra = len(shown) - MAX_INPUTS_SHOWN
            shown = shown[:MAX_INPUTS_SHOWN] + [f"... and {extra} more"]
        return "\n".join(shown) or "All inputs are blank", with_missing

    def _snapshot_value(self, record, event, key):
        subject = str(record.get("subjectid", ""))
        return self._snapshot.get(subject, {}).get(event, {}).get(key, "")

    def _classify(self, variable, stored, expected, with_missing,
                  dropped_decimals=False, stored_raw="", keep=False):
        entry = self.catalog.calculations[variable]
        stored_blank, expected_blank = stored == "", expected == ""
        if stored_blank:
            kind = "Stored value is blank, formula gives a value"
        elif expected_blank:
            kind = "Stored value present, formula gives blank"
        else:
            kind = "Stored value and formula value differ"

        if keep:
            with_missing = []
        if is_calculation_missing_code(stored_raw):
            kind = "A missing code is stored instead of a calculated value"
            cause = (
                f"The field holds the missing code {stored_raw}, but its "
                f"inputs are all filled, so the formula gives a value."
                if keep else
                f"The calculated field itself holds the missing code "
                f"{stored_raw}, which no formula produces.")
            action = ("Report to the PRESCIENT data team (conversion). "
                      "Not a site fix." if self.network == "PRESCIENT" else
                      "Recalculate this field in REDCap.")
        elif with_missing and not stored_blank:
            cause = ("An input holds a missing code (e.g. -3 or -9). REDCap "
                     "calculates with it as a number; this check treats it as "
                     "missing.")
            action = "Review: check the input with the missing code."
        elif dropped_decimals:
            cause = ("PRESCIENT conversion drops decimals: the stored value "
                     "is the formula result with decimals cut off (from the "
                     "result or from an input).")
            action = ("Report to the PRESCIENT data team (conversion). "
                      "Not a site fix.")
        elif (self.network == "PRESCIENT" and expected_blank
                and _is_number(stored, Decimal(0))):
            cause = "PRESCIENT conversion writes 0 where REDCap leaves blank."
            action = ("Report to the PRESCIENT data team (conversion). "
                      "Not a site fix.")
        elif stored_blank and _is_number(expected, Decimal(0)):
            cause = ("Formula gives 0 but nothing is stored. REDCap may leave "
                     "an empty result blank.")
            action = "Low priority: confirm how REDCap saves this field first."
        elif "datediff" in entry.get("functions", ()):
            cause = ("Date-difference formula. Results can differ between "
                     "REDCap versions and with date-shifted data.")
            action = "Review: recalculate in REDCap and compare before sending."
        else:
            cause = ("Stored value is out of date: the form was saved before "
                     "an input was entered, or the formula changed later.")
            action = ("Recalculate this field in REDCap (Data Quality rule H "
                      "or the Recalculate module).")
        return kind, cause, action

    def _emit(self, timepoint, cohort, form, variable, record, event_data,
              stored_raw, expected, notes, dropped_decimals=False,
              keep=False) -> None:
        subject = str(record.get("subjectid", ""))
        identity = (self.network, subject, timepoint, variable)
        if identity in self._emitted:
            return
        self._emitted.add(identity)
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
        self.metrics[f"type: {kind}"] += 1
        if entry.get("same_event_calc_dependencies"):
            notes.append("Uses other calculated fields as stored; if those "
                         "are also flagged, fix them first.")

        label = catalog.labels.get(variable, variable)
        message = (f"{label} ({variable}): stored {_display(stored_raw)}, "
                   f"but the formula gives {_display(expected)}.")
        if with_missing:
            message += " Input with a missing code: " + ", ".join(
                with_missing) + "."

        formula = str(entry.get("original_calculation", ""))
        if len(formula) > MAX_FORMULA_CHARS:
            formula = formula[:MAX_FORMULA_CHARS] + " ... (truncated)"
        variables = [variable] + list(dict.fromkeys(
            str(ref["variable"]) for ref in entry["references"]))
        variables = variables[:MAX_TRANSLATED_VARS]

        changes = {
            "reports": [self.report_name],
            "nda_excluder": False,
            "check_id": CHECK_ID,
            "calc_variable_label": label,
            "calc_formula": formula,
            "calc_readable_formula": catalog.readable.get(variable, ""),
            "calc_inputs": inputs_text,
            "calc_stored_value": _display(stored_raw),
            "calc_expected_value": _display(expected),
            "calc_mismatch_type": kind,
            "calc_likely_cause": cause,
            "calc_action": action,
            "calc_message": message,
            "calc_notes": " ".join(notes),
            "calc_dictionary_version": catalog.version,
        }
        self.timepoint = timepoint
        row = SimpleNamespace(**{key: record.get(key, "")
                                 for key in SYSTEM_COLUMNS})
        output = self.create_row_output(
            row, [form], variables, FLAG_TEXT, changes)
        self.final_output_list.append(output)

    # ------------------------------------------------------------------
    # After the network's last visit
    def __call__(self) -> list[dict]:
        if not self.enabled:
            return []
        for timepoint, subject, cohort, form, variable, record in self._pending:
            if self._cross_event_uncheckable(variable):
                continue
            event = f"{_event_token(timepoint)}_arm_{_arm(cohort)}"
            normalized = {key: self.catalog.normalize(key, value)
                          for key, value in record.items()}
            event_data = {
                other_event: {key: self.catalog.normalize(key, value)
                              for key, value in values.items()}
                for other_event, values in self._snapshot.get(
                    subject, {}).items()}
            event_data[event] = normalized
            self._check_field(timepoint, cohort, form, variable, record,
                              normalized, event_data)
        self._pending.clear()
        self._print_summary()
        return self.final_output_list

    def _cross_event_uncheckable(self, variable: str) -> bool:
        """A formula that reads a visit whose export lacks the input column
        cannot be checked (a subject simply lacking the visit is fine:
        REDCap reads that as blank)."""
        missing = []
        for ref in self.catalog.calculations[variable]["references"]:
            event = ref.get("event")
            if not event:
                continue
            token = re.sub(r"_arm_\d+$", "", event)
            columns = self._columns_by_event.get(token)
            if columns is not None and _runtime_key(ref) not in columns:
                missing.append(_runtime_key(ref))
        if missing:
            self.unverifiable[variable].update(missing)
            return True
        return False

    def _print_summary(self) -> None:
        metrics = self.metrics
        print(f"[calc_field_checks] {self.network}: "
              f"{metrics['checked']} values checked, "
              f"{metrics['matched']} matched, "
              f"{metrics['mismatched']} flagged, "
              f"{metrics['hidden_by_branching']} hidden by branching logic.")
        for key in sorted(metrics):
            if key.startswith("type: "):
                print(f"    {key[6:]}: {metrics[key]}")
        if metrics["hidden_encoding_zero"]:
            top = ", ".join(f"{form} {count}" for form, count in
                            self.hidden_encoding_by_form.most_common(3))
            print(f"    {metrics['hidden_encoding_zero']} '0 vs blank' "
                  f"differences not flagged (formula cannot give 0): {top}")
        if self.unverifiable:
            print(f"    {len(self.unverifiable)} field(s) could not be "
                  f"checked because an input column is not in the export, "
                  f"e.g. {sorted(self.unverifiable)[:5]}")
        if self.evaluation_errors:
            print(f"    {len(self.evaluation_errors)} field(s) had formula "
                  f"evaluation errors, e.g. "
                  f"{sorted(self.evaluation_errors)[:5]}")