import os
import sys

parent_dir = "/".join(os.path.realpath(__file__).split("/")[0:-4])
sys.path.insert(1, parent_dir)

from utils.utils import Utils
from qc_forms.form_check import FormCheck


class ConversionChecks(FormCheck):
    """
    QC checks related to conversion status: forward checks (criteria
    variables that exceed thresholds without a matching `converted` flag)
    and reverse checks (subjects marked converted with no supporting
    criteria across timepoints or at the conversion timepoint).
    """

    # Pure-literal constant (never mutated — only iterated via .items()).
    # Promoted to class scope so it is not rebuilt on every per-row
    # ConversionChecks construction.
    gt_var_val_pairs = {
        "chrbprs_bprs_somc": 5,
        "chrbprs_bprs_guil": 5,
        "chrbprs_bprs_gran": 5,
        "chrbprs_bprs_susp": 5,
        "chrbprs_bprs_hall": 5,
        "chrbprs_bprs_unus": 5,
        "chrbprs_bprs_bizb": 5,
        "chrbprs_bprs_conc": 5,
    }

    def __init__(self, row, timepoint, network, form_check_info):
        super().__init__(timepoint, network, form_check_info)

        # Sourced from dependencies/conversion_criteria_thresholds.json
        # so process_variables/collect_subject_info.py can read the
        # same psychs/scid threshold spec to aggregate cross-timepoint
        # `has_psychs_criteria` / `has_scid_criteria` flags.
        criteria = self.utils.load_dependency_json(
            'conversion_criteria_thresholds.json'
        )
        self._eq_psychs_pairs = criteria['psychs']
        self._eq_scid_pairs = criteria['scid']
        self.eq_var_val_pairs = {**self._eq_psychs_pairs, **self._eq_scid_pairs}

        self.call_checks(row)

    def __call__(self):
        return self.final_output_list

    def call_checks(self, row):
        self.call_conversion_check(row)

    def call_conversion_check(self, row):
        for var, threshold in self.gt_var_val_pairs.items():
            form = self.grouped_vars["var_forms"][var]
            if not hasattr(row, var):
                continue
            var_val = getattr(row, var)
            # Missing codes (e.g. 999, -3) are numeric and would otherwise
            # satisfy `> threshold` here, producing false "conversion criteria"
            # flags for every subject with missing data on a chrbprs_* var.
            if var_val in self.utils.missing_code_set:
                continue
            if self.utils.can_be_float(var_val) and float(var_val) > threshold:
                self.conversion_criteria_check(
                    row,
                    [form],
                    [var],
                    {"reports": ["Conversion Report"]},
                )

        for var, threshold in self.eq_var_val_pairs.items():
            form = self.grouped_vars["var_forms"][var]
            if not hasattr(row, var):
                continue
            var_val = getattr(row, var)
            # Defensive: even though == against thresholds 1/3/6/8 is unlikely
            # to match a missing code, filter for consistency with the gt path.
            if var_val in self.utils.missing_code_set:
                continue
            if self.utils.can_be_float(var_val) and float(var_val) == threshold:
                self.conversion_criteria_check(
                    row,
                    [form],
                    [var],
                    {"reports": ["Conversion Report"]},
                )

        # Reverse of the per-var loops above: catches rows that ARE
        # marked converted but where no criteria variable supports it.
        self.marked_converted_no_criteria_check(row)
        # Companion check: flag converted CHR subjects whose
        # chrconv_method is set to anything other than 0 or 1.
        self.marked_converted_no_conv_tp_criteria_check(row)

    def marked_converted_no_criteria_check(self, row):
        """
        Reverse of the forward conversion check. Only runs on the
        floating row, because `chrconv_method` lives on the conversion
        form. Method semantics:
          0 → conversion determined by psychs (chrpsychs_fu_* vars)
          1 → conversion determined by scid   (chrscid_* vars)

        The supporting psychs/scid values can be filed at any
        timepoint, so cross-tp aggregation happens upstream in
        `process_variables/collect_subject_info.collect_conversion_criteria_info`,
        which stamps `has_psychs_criteria` / `has_scid_criteria` onto
        `subject_info`. This check just consults those booleans.
        """
        if self.timepoint != 'floating':
            return

        sub_info = self.subject_info.get(row.subjectid, {})
        if not sub_info.get('converted', False):
            return
        if sub_info.get("cohort", "").lower() != "chr":
            return

        if not hasattr(row, 'chrconv_method'):
            return
        method_val = getattr(row, 'chrconv_method')
        if method_val in self.utils.missing_code_set:
            return
        if not self.utils.can_be_float(method_val):
            return
        method = float(method_val)
        if method == 0:
            criteria_label = "psychs"
            has_criteria_key = 'has_psychs_criteria'
            relevant_vars = list(self._eq_psychs_pairs.keys())
        elif method == 1:
            criteria_label = "scid"
            has_criteria_key = 'has_scid_criteria'
            relevant_vars = list(self._eq_scid_pairs.keys())
        else:
            return

        # Absence of the key means process_variables hasn't been
        # re-run since collect_conversion_criteria_info was added.
        # Skip rather than default-False, which would falsely flag
        # every method 0/1 converted subject during a partial deploy.
        if has_criteria_key not in sub_info:
            return
        if sub_info[has_criteria_key]:
            return

        affected_vars = ["chrconv_method"] + relevant_vars
        error_message = (
            f"Participant is marked as converted via {criteria_label} "
            f"(chrconv_method = {method_val}), but no {criteria_label} "
            "criteria variable across any timepoint meets its threshold. "
            "Confirm the conversion marking or update the criteria values."
        )
        error_output = self.create_row_output(
            row,
            ["conversion_form"],
            affected_vars,
            error_message,
            {"reports": ["Conversion Report"]},
        )
        self.final_output_list.append(error_output)

    def marked_converted_no_conv_tp_criteria_check(self, row):
        """
        Companion to `marked_converted_no_criteria_check`. Same gating
        (floating row, converted, CHR cohort, chrconv_method present
        and numeric), but only runs when `chrconv_method` is anything
        other than 0 or 1 — i.e., the operator did not pick a
        supported psychs/scid attribution. In that case we look at
        the conversion timepoint specifically and fire only if no
        psychs OR scid criteria variable at that tp meets its
        threshold. Conv-tp-only booleans are aggregated upstream in
        `process_variables/collect_subject_info.collect_conversion_criteria_info`.
        """
        if self.timepoint != 'floating':
            return

        sub_info = self.subject_info.get(row.subjectid, {})
        if not sub_info.get('converted', False):
            return
        if sub_info.get("cohort", "").lower() != "chr":
            return

        if not hasattr(row, 'chrconv_method'):
            return
        method_val = getattr(row, 'chrconv_method')
        if method_val in self.utils.missing_code_set:
            return
        if not self.utils.can_be_float(method_val):
            return
        method = float(method_val)
        if method == 0 or method == 1:
            return

        # Absence of either key means process_variables hasn't been
        # re-run since the conv-tp-only booleans were added. Skip
        # rather than default-False, which would falsely flag every
        # non-0/1 method subject during a partial deploy.
        if ('has_psychs_criteria_at_conversion_tp' not in sub_info
                or 'has_scid_criteria_at_conversion_tp' not in sub_info):
            return
        if (sub_info['has_psychs_criteria_at_conversion_tp']
                or sub_info['has_scid_criteria_at_conversion_tp']):
            return

        criteria_vars = (list(self._eq_psychs_pairs.keys())
                         + list(self._eq_scid_pairs.keys()))
        affected_vars = ["chrconv_method"] + criteria_vars
        error_message = (
            f"Participant is marked as converted with chrconv_method = "
            f"{method_val} (not 0 or 1), and no psychs or scid criteria "
            "variable at the conversion timepoint meets its threshold. "
            "Confirm the conversion marking or update chrconv_method / "
            "the criteria values."
        )
        error_output = self.create_row_output(
            row,
            ["conversion_form"],
            affected_vars,
            error_message,
            {"reports": ["Conversion Report"]},
        )
        self.final_output_list.append(error_output)

    @FormCheck.standard_qc_check_filter
    def conversion_criteria_check(
        self,
        row,
        filtered_forms,
        all_vars,
        changed_output_vals,
        bl_filtered_vars=[],
        filter_excl_vars=True,
    ):
        # Conversion status is sourced from the conversion form's
        # `chrconv_conv` variable (filed at the floating timepoint), not
        # from `visit_status_string`. The status is collected once into
        # subject_info by process_variables/collect_subject_info.py so
        # it is available at every timepoint. Default False if the key
        # is absent (subject has no floating row, process_variables
        # hasn't been re-run since this change, etc.).
        sub_info = self.subject_info.get(row.subjectid, {})
        if not sub_info.get('converted', False):
            return (
                f"{all_vars[0]} is {getattr(row, all_vars[0])}, "
                "but participant is not marked as converted."
            )


# =============================================================================
# Conversion date and PSYCHS onset rules (Ofer Pasternak, DPACC Core3 review)
# =============================================================================
# QC checks: conversion date and PSYCHS onset dates (messages reworded to plain, polite
# language for sites; rule codes, variables and logic unchanged) (rules 1-6, 9, 10 of the DPACC Core3 converter review, Ofer Pasternak).
#
# These rules come from the manual review of the 2026 converters (network question lists, Scott Woods' and Kate's
# tables). Agreed rule: the conversion date is the PSYCHS psychosis-criterion onset (<N>c6_on), not the PSYCHS
# interview date and not the earliest severity-6 onset.
#
#   CONV-ONSET-1  conversion date is a PSYCHS interview date (same day or up to 3 days after it), but that PSYCHS
#                 dates the psychosis-criterion onset more than 1 day earlier.
#   CONV-ONSET-2  conversion date is more than 1 day from every psychosis-criterion onset in the subject's PSYCHS
#                 follow-ups (not raised when CONV-ONSET-1 already explains the gap). The two should be the same day.
#   CONV-ONSET-3  conversion determined by PSYCHS in AMP SCZ (chrconv_method = 0), but there is no completed PSYCHS
#                 follow-up, or none met the psychosis criterion (ac1 = 1 or any <N>c6_on).
#   CONV-ONSET-4  a PSYCHS onset/offset date (screening <N>a.._on/_off/d.._date, follow-up <N>c.._on/_off/d.._date) is
#                 after the interview date of the PSYCHS it was recorded in. For PRESCIENT, when exchanging day and
#                 month gives a date on or before the interview, the message says the day and month may be swapped.
#   CONV-ONSET-5  a follow-up PSYCHS dates a psychotic-level onset (<N>c6_on criterion onset or <N>c1_on6 severity-6
#                 onset) before the subject's consent date. When adding 1-3 years puts it between consent and the
#                 interview, the message says the year is probably wrong.
#   CONV-ONSET-6  a follow-up PSYCHS dates a psychotic-level onset of item N (<N>c6_on or <N>c1_on6, on or after
#                 consent) on or before an earlier PSYCHS follow-up that rated item N below 6, unless this PSYCHS says
#                 the episode ended (<N>c6_off) before that earlier interview. The onset or the earlier rating is wrong;
#                 the usual fix is the day after the earlier PSYCHS.
#                 An onset on the same day as the earlier PSYCHS is flagged only for criterion onsets (<N>c6_on).
#   CONV-ONSET-9  conversion date before consent, or on/before the baseline PSYCHS: everything collected at baseline
#                 is post-conversion. For the analysts and the sites to confirm; the date itself may be right.
#   CONV-ONSET-10 the conversion form names the visit where conversion was determined (chrconv_psychs_visit:
#                 0 baseline, 1-24 month, 25 conversion visit; asked for every method). Flagged when the method is
#                 PSYCHS in AMP SCZ (0) and there is no completed PSYCHS follow-up at that visit; or, for any method,
#                 when that visit's PSYCHS shows no psychotic-level rating (item at 6, a <N>c6_on or <N>c1_on6, or
#                 ac1 = 1), or none on the items ticked in chrconv_whichps.
#   CONV-ONSET-12 a healthy control has a conversion form saying they converted (chrconv_conv = 1). Either the
#                 conversion form was filled in error or the participant's cohort is wrong.
#   CONV-ONSET-13 a CHR participant's completed PSYCHS follow-up shows psychosis (ac1 = 1 or a criterion onset
#                 <N>c6_on) but the conversion form is missing or does not say converted (chrconv_conv != 1). One
#                 flag per subject, at the first such visit. Independent of the server-side thresholds used by
#                 ConversionChecks.
#
# Rules 1-3, 9, 10: CHR subjects (rule 12: HC subjects) with chrconv_conv = 1 (conversion form, floating); rule 13:
# CHR subjects without it. Rules 4-6: every subject with a
# completed PSYCHS. Completed PSYCHS = real interview date and the form neither ticked missing nor empty. Missing
# codes and the 1901/1903/1909 placeholder dates count as blank.
#
# Needs every PSYCHS visit of a subject at once, so it runs like Ac31PsychsChecks: QCFormsMain makes one instance per
# network, passes it each timepoint's dataframe (collect) and calls it after the network's last timepoint.
#
# Withdrawn participants (visit_status_string = removed): flags for converters (chrconv_conv = 1, any rule) always
# stay on the Conversion Report; flags for everyone else follow the usual withdrawn_enabled setting.
#
# Set "conversion_onset_checks": false in config.json to turn the check off.

import re
from types import SimpleNamespace

import pandas as pd

from qc_forms.qc_types.clinical_checks.ac31_psychs_checks import EMPTY_VALUE, _form_status

FU, SCR = "chrpsychs_fu_", "chrpsychs_scr_"
FU_DATE = re.compile(r"^chrpsychs_fu_(\d+)(c1_on3|c1_on6|c6_on|c6_off|c10_on|c14_on|d8_date|d9_date|d22_date|d23_date)$")
SCR_DATE = re.compile(r"^chrpsychs_scr_(\d+)(a1_on3|a1_on6|a6_on|a6_off|a10_on|a14_on|b5_on|b5_off|d8_date|d9_date"
                      r"|d22_date|d23_date)$")
CRITERION = re.compile(r"^chrpsychs_fu_\d+c6_on$")
PSYCHOTIC = re.compile(r"^chrpsychs_fu_\d+(c6_on|c1_on6)$")
FU_FORM, SCR_FORM, AC_FORM, CONV_FORM, CONSENT_FORM = (
    "psychs_p1p8_fu", "psychs_p1p8", "psychs_p9ac32_fu", "conversion_form", "informed_consent_run_sheet")
CONV_COLS = ("chrconv_conv", "chrconv_interview_date", "chrconv_method", "chrconv_psychs_visit")
ROW_COLS = ("visit_status_string", "recruitment_status_v2")  # read by create_row_output
INTERVIEW_TOL = 3   # rule 1: conversion date up to this many days after the PSYCHS interview
ONSET_GAP = 1       # rule 1: onset more than this many days before the conversion date
NEAREST_TOL = 1     # rule 2: allowed distance to the nearest criterion onset (Ofer: they should be the same day)
SEVERITY = re.compile(r"^chrpsychs_fu_(\d+)c1$")
WHICHPS = re.compile(r"^chrconv_whichps___(\d+)$")
ITEM = re.compile(r"^chrpsychs_fu_(\d+)[a-z]")
CONV_VISIT = {0: "baseline", 25: "conversion", **{m: f"month{m}" for m in range(1, 25)}}
VISIT_NAME = {"baseline": "baseline", "conversion": "conversion visit", "screening": "screening"}


def _visit(tp):
    return VISIT_NAME.get(tp, re.sub(r"^month(\d+)$", r"M\1", tp))


def _dates(s):
    """Text column -> dates; blanks, missing codes and placeholder dates -> NaT."""
    t = s.astype(str).str.strip()
    t = t.where((t != "") & ~t.str.match(EMPTY_VALUE))
    return pd.to_datetime(t.str[:10], format="%Y-%m-%d", errors="coerce")


def _d(x):
    return x.strftime("%Y-%m-%d")


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class ConversionOnsetChecks(FormCheck):
    """Collects one network's PSYCHS, consent and conversion data as the QC loop loads them, then applies the
    conversion-date and onset rules (see module docstring)."""

    def __init__(self, network, form_check_info):
        super().__init__("multiple_timepoints", network, form_check_info)
        self.enabled = self.config_info.get("conversion_onset_checks", True) is not False
        self.psychs = []        # long table: subject, tp, field, date (one row per onset-family value)
        self.interviews = []    # subject, tp, kind (fu/scr), interview, ac1, status columns
        self.conv = None
        self.consent = None
        self.rowinfo = {}       # subject -> row columns create_row_output reads
        self.converted = set()  # subjects with chrconv_conv = 1 (set in __call__)
        self.severity = []      # subject, tp, item, sev (follow-up item severity <N>c1)

    # ------------------------------------------------------------------ collect
    def collect(self, tp, combined_df):
        if not self.enabled:
            return
        df = combined_df.drop_duplicates("subjectid").set_index("subjectid")
        for c in ROW_COLS:
            if c in df:
                vals = df[c].astype(str).str.strip()
                for sid, v in vals[vals != ""].items():
                    self.rowinfo.setdefault(sid, {})[c] = v
        if tp == "floating":
            cols = [c for c in CONV_COLS if c in df] + [c for c in df.columns if WHICHPS.match(c)]
            self.conv = df[cols].astype(str)
        if tp == "screening" and "chric_consent_date" in df:
            self.consent = _dates(df["chric_consent_date"])
        for kind, prefix, pattern in (("fu", FU, FU_DATE), ("scr", SCR, SCR_DATE)):
            idate = prefix + "interview_date"
            if idate not in df:
                continue
            interview = _dates(df[idate])
            status = _form_status(df, prefix.rstrip("_"))
            done = interview.notna() & (status == "")
            if not done.any():
                continue
            sub = df.loc[done]
            info = pd.DataFrame({"subject": sub.index, "tp": tp, "kind": kind, "interview": interview[done].values,
                                 "ac1": sub[FU + "ac1"].map(_num).values if kind == "fu" and FU + "ac1" in sub
                                 else None,
                                 })
            self.interviews.append(info)
            sev_cols = [c for c in sub.columns if SEVERITY.match(c)] if kind == "fu" else []
            if sev_cols:
                sv = sub[sev_cols].apply(pd.to_numeric, errors="coerce").stack()
                sv = sv[(sv >= 0) & (sv <= 6)]
                self.severity.append(pd.DataFrame({
                    "subject": sv.index.get_level_values(0), "tp": tp,
                    "item": [int(SEVERITY.match(c).group(1)) for c in sv.index.get_level_values(1)],
                    "sev": sv.values}))
            date_cols = [c for c in sub.columns if pattern.match(c)]
            if date_cols:
                long = sub[date_cols].astype(str).stack()
                long = long[long.str.strip() != ""]
                if len(long):
                    vals = _dates(long)
                    long = pd.DataFrame({"subject": long.index.get_level_values(0),
                                         "field": long.index.get_level_values(1), "date": vals.values,
                                         "raw": long.values}).dropna(subset=["date"])
                    long["tp"] = tp
                    long["kind"] = kind
                    self.psychs.append(long)

    # ------------------------------------------------------------------ run
    def __call__(self):
        if not self.enabled:
            return []
        iv = (pd.concat(self.interviews, ignore_index=True) if self.interviews else
              pd.DataFrame(columns=["subject", "tp", "kind", "interview", "ac1"]))
        on = (pd.concat(self.psychs, ignore_index=True) if self.psychs else
              pd.DataFrame(columns=["subject", "field", "date", "raw", "tp", "kind"]))
        on = on.merge(iv[["subject", "tp", "kind", "interview"]], on=["subject", "tp", "kind"], how="inner")
        n0 = len(self.final_output_list)
        # converters (chrconv_conv = 1): their flags stay on the report even when the participant is withdrawn
        self.converted = (set() if self.conv is None or "chrconv_conv" not in self.conv else
                          set(self.conv.index[self.conv.chrconv_conv.map(_num) == 1]))
        self.onset_after_interview(on)
        self.psychotic_onset_before_consent(on)
        sev = (pd.concat(self.severity, ignore_index=True) if self.severity else
               pd.DataFrame(columns=["subject", "tp", "item", "sev"]))
        self.onset_contradicted(on, iv, sev)
        self.conversion_date_rules(iv, on)
        self.conversion_timeline(iv)
        self.conversion_visit(iv, on, sev)
        self.hc_converted()
        self.psychosis_not_converted(iv, on)
        print(f"[conversion_onset_checks] {self.network}: {len(self.final_output_list) - n0} flags")
        self.psychs, self.interviews, self.conv, self.consent, self.rowinfo, self.severity = [], [], None, None, {}, []
        return self.final_output_list

    # ------------------------------------------------------------------ output
    def _emit(self, sid, tp, forms, variables, message, tps, rule):
        if sid not in self.subject_info:
            return
        info = self.rowinfo.get(sid, {})
        row = SimpleNamespace(subjectid=sid, **{c: info.get(c, "") for c in ROW_COLS})
        self.timepoint = tp
        # The rule code (e.g. CONV-ONSET-4) is kept in the check_id column,
        # not in the flag text: sites only need the message.
        self.final_output_list.append(self.create_row_output(
            row, forms, variables, message,
            {"affected_timepoints": list(dict.fromkeys(tps)), "reports": ["Conversion Report"],
             "withdrawn_enabled": sid in self.converted, "check_id": rule}))

    # ------------------------------------------------------------------ rule 4
    def onset_after_interview(self, on):
        late = on[on.date > on.interview]
        for (sid, tp, kind), g in late.groupby(["subject", "tp", "kind"], sort=False):
            interview = g.interview.iloc[0]
            g = g.sort_values("field", key=lambda s: s.str.extract(r"_(\d+)[a-z]", expand=False).astype(int))
            parts, swapped = [], 0
            for f, d in zip(g.field, g.date):
                parts.append(f"{f} = {_d(d)}")
                if self.network.upper() == "PRESCIENT" and d.day <= 12 and d.day != d.month:
                    try:
                        if pd.Timestamp(d.year, d.day, d.month) <= interview:
                            swapped += 1
                    except ValueError:
                        pass
            form = FU_FORM if kind == "fu" else SCR_FORM
            msg = (f"{len(g)} onset/offset date(s) in this PSYCHS are later than its interview date "
                   f"({_d(interview)}): {'; '.join(parts)}. An onset or offset date cannot be later than the "
                   f"interview that records it, so please check these dates.")
            if swapped:
                msg += (f" For {swapped} of them, exchanging the day and month would put the date on or before "
                        f"the interview, so please check whether the date was entered as dd/mm instead of "
                        f"mm/dd (day and month swapped).")
            self._emit(sid, tp, [form], list(g.field), msg, [tp], "CONV-ONSET-4")

    # ------------------------------------------------------------------ rule 5
    def psychotic_onset_before_consent(self, on):
        if self.consent is None:
            return
        fu = on[(on.kind == "fu") & on.field.str.match(PSYCHOTIC)].copy()
        fu["consent"] = fu.subject.map(self.consent)
        early = fu[fu.consent.notna() & (fu.date < fu.consent)]
        for (sid, tp), g in early.groupby(["subject", "tp"], sort=False):
            consent, interview = g.consent.iloc[0], g.interview.iloc[0]
            parts, year_typo = [], 0
            for f, d in zip(g.field, g.date):
                parts.append(f"{f} = {_d(d)}")
                for k in range(1, 4):  # ME01932 was 3 years off
                    try:
                        dk = d.replace(year=d.year + k)
                    except ValueError:
                        continue
                    if consent <= dk <= interview:
                        year_typo += 1
                        break
            msg = (f"{len(g)} psychotic-level onset date(s) in this PSYCHS follow-up ({_d(interview)}) are earlier "
                   f"than the consent date ({_d(consent)}): {'; '.join(parts)}. The participant was not psychotic "
                   f"at screening, so please check these dates.")
            if year_typo:
                msg += (f" For {year_typo} of them, a later year would place the date between consent and this "
                        f"interview, so the year may have been mistyped.")
            self._emit(sid, tp, [FU_FORM, CONSENT_FORM], list(g.field) + ["chric_consent_date"], msg,
                       [tp, "screening"], "CONV-ONSET-5")

    # ------------------------------------------------------------------ rules 1-3
    def conversion_date_rules(self, iv, on):
        if self.conv is None or "chrconv_conv" not in self.conv:
            return
        conv = self.conv[self.conv.chrconv_conv.map(_num) == 1]
        fu_iv = iv[iv.kind == "fu"]
        crit = on[(on.kind == "fu") & on.field.str.match(CRITERION)]
        for sid, c in conv.iterrows():
            info = self.subject_info.get(sid)
            if info is None or str(info.get("cohort", "")).lower() != "chr":
                continue
            sub_iv = fu_iv[fu_iv.subject == sid].sort_values("interview")
            sub_crit = crit[crit.subject == sid]
            method = _num(c.get("chrconv_method"))
            # rule 3
            if method == 0:
                if sub_iv.empty:
                    self._emit(sid, "floating", [CONV_FORM], ["chrconv_method"],
                               "The conversion form says conversion was determined by a PSYCHS in AMP SCZ "
                               "(chrconv_method = 0), but no completed PSYCHS follow-up was found. Please add the "
                               "PSYCHS follow-up or check the method on the conversion form.", ["floating"],
                               "CONV-ONSET-3")
                elif not (sub_iv.ac1 == 1).any() and sub_crit.empty:
                    visits = ", ".join(f"{_visit(t)} {_d(d)}" for t, d in zip(sub_iv.tp, sub_iv.interview))
                    self._emit(sid, "floating", [CONV_FORM, AC_FORM, FU_FORM],
                               ["chrconv_method", FU + "ac1"],
                               "The conversion form says conversion was determined by a PSYCHS in AMP SCZ "
                               f"(chrconv_method = 0), but none of the completed PSYCHS follow-ups meets the "
                               f"psychosis criterion (ac1 = 1, or a psychosis onset date such as "
                               f"chrpsychs_fu_1c6_on). PSYCHS follow-ups: {visits}. Please check the PSYCHS or the "
                               f"method on the conversion form.",
                               ["floating"] + list(sub_iv.tp), "CONV-ONSET-3")
            conv_date = _dates(pd.Series([c.get("chrconv_interview_date", "")])).iloc[0]
            if pd.isna(conv_date) or sub_crit.empty:
                continue
            # rule 1
            flagged = False
            near = sub_iv[((conv_date - sub_iv.interview).dt.days >= 0)
                          & ((conv_date - sub_iv.interview).dt.days <= INTERVIEW_TOL)]
            for _, v in near.iterrows():
                own = sub_crit[(sub_crit.tp == v.tp) & (sub_crit.date <= v.interview)]
                if own.empty:
                    continue
                first = own.sort_values("date").iloc[0]
                gap = (conv_date - first.date).days
                if gap > ONSET_GAP:
                    same = ("is the same day as" if conv_date == v.interview
                            else f"is {(conv_date - v.interview).days} day(s) after")
                    self._emit(sid, "floating", [CONV_FORM, FU_FORM], ["chrconv_interview_date", first.field],
                               f"The conversion date ({_d(conv_date)}) {same} the {_visit(v.tp)} PSYCHS interview "
                               f"({_d(v.interview)}), but that PSYCHS dates the start of psychosis to "
                               f"{_d(first.date)} ({first.field}), {gap} days earlier. The conversion date should be "
                               f"the date psychosis began, so please check the conversion form or the PSYCHS onset "
                               f"date.",
                               ["floating", v.tp], "CONV-ONSET-1")
                    flagged = True
                    break
            if flagged:
                continue
            # rule 2
            dist = (sub_crit.date - conv_date).dt.days
            i = dist.abs().idxmin()
            if abs(dist[i]) > NEAREST_TOL:
                n = sub_crit.loc[i]
                rel = "before" if dist[i] < 0 else "after"
                others = sorted({_d(d) for d in sub_crit.date})
                self._emit(sid, "floating", [CONV_FORM, FU_FORM], ["chrconv_interview_date", n.field],
                           f"The conversion date ({_d(conv_date)}) does not match the start of psychosis in any "
                           f"PSYCHS follow-up. The closest is {n.field} = {_d(n.date)} at the {_visit(n.tp)} PSYCHS, "
                           f"{abs(dist[i])} days {rel} the conversion date (all psychosis onset dates: "
                           f"{', '.join(others)}). Please check the conversion date or the PSYCHS onset date.", ["floating", n.tp], "CONV-ONSET-2")

    # ------------------------------------------------------------------ helpers for rules 9, 10
    def _converters(self):
        if self.conv is None or "chrconv_conv" not in self.conv:
            return self.conv.iloc[0:0] if self.conv is not None else pd.DataFrame()
        conv = self.conv[self.conv.chrconv_conv.map(_num) == 1]
        keep = [sid for sid in conv.index
                if str(self.subject_info.get(sid, {}).get("cohort", "")).lower() == "chr"]
        return conv.loc[keep]

    # ------------------------------------------------------------------ rule 12
    def hc_converted(self):
        if self.conv is None or "chrconv_conv" not in self.conv:
            return
        conv = self.conv[self.conv.chrconv_conv.map(_num) == 1]
        for sid, c in conv.iterrows():
            if str(self.subject_info.get(sid, {}).get("cohort", "")).strip().lower() != "hc":
                continue
            d = _dates(pd.Series([c.get("chrconv_interview_date", "")])).iloc[0]
            when = f" (conversion date {_d(d)})" if pd.notna(d) else ""
            self._emit(sid, "floating", [CONV_FORM], ["chrconv_conv"],
                       f"This healthy control is marked as converted to psychosis on the conversion form{when}. "
                       f"Conversion applies only to CHR participants, so please check whether the conversion form "
                       f"was filled in by mistake or the cohort needs correcting.",
                       ["floating"], "CONV-ONSET-12")

    # ------------------------------------------------------------------ rule 13
    def psychosis_not_converted(self, iv, on):
        fu = iv[iv.kind == "fu"]
        ac1 = fu[fu.ac1.map(lambda v: v == 1)][["subject", "tp", "interview"]].assign(field=FU + "ac1", date=pd.NaT)
        crit = on[(on.kind == "fu") & on.field.str.match(CRITERION)][["subject", "tp", "interview", "field", "date"]]
        ev = pd.concat([ac1, crit], ignore_index=True)
        if ev.empty:
            return
        status = {} if self.conv is None or "chrconv_conv" not in self.conv else self.conv.chrconv_conv.to_dict()
        for sid, g in ev.groupby("subject", sort=False):
            if str(self.subject_info.get(sid, {}).get("cohort", "")).strip().lower() != "chr":
                continue
            raw = str(status.get(sid, "")).strip()
            if _num(raw) == 1:
                continue
            first = g.interview.min()
            g1 = g[g.interview == first]
            tp = g1.tp.iloc[0]
            onsets = g1.dropna(subset=["date"])
            onsets = onsets.assign(n=onsets.field.str.extract(ITEM, expand=False).astype(int)).sort_values(["date", "n"])
            what = []
            if (g1.field == FU + "ac1").any():
                what.append("ac1 = 1")
            what += [f"{r.field} = {_d(r.date)}" for r in onsets.itertuples()]
            later = [_visit(t) for t in dict.fromkeys(g[g.interview > first].sort_values("interview").tp)]
            form = ("there is no conversion form" if raw == "" or EMPTY_VALUE.match(raw)
                    else f"the conversion form says the participant did not convert (chrconv_conv = {raw})")
            msg = (f"The {_visit(tp)} PSYCHS ({_d(first)}) shows psychosis ({'; '.join(what)})"
                   f"{' and so do the ' + ', '.join(later) + ' PSYCHS' if later else ''}, but {form}. Please fill "
                   f"in the conversion form, or check the PSYCHS.")
            self._emit(sid, tp, [FU_FORM, CONV_FORM], list(dict.fromkeys(g1.field)) + ["chrconv_conv"], msg,
                       [tp, "floating"], "CONV-ONSET-13")

    # ------------------------------------------------------------------ rule 6
    def onset_contradicted(self, on, iv, sev):
        o = on[(on.kind == "fu") & on.field.str.match(PSYCHOTIC)].copy()
        if o.empty or sev.empty:
            return
        o["item"] = o.field.str.extract(ITEM, expand=False).astype(int)
        if self.consent is not None:
            consent = o.subject.map(self.consent)
            o = o[consent.isna() | (o.date >= consent)]  # before consent: rule 5
        offs = on[(on.kind == "fu") & on.field.str.endswith("c6_off")].copy()
        offs["item"] = offs.field.str.extract(ITEM, expand=False).astype(int)
        off = {(r.subject, r.tp, r.item): r.date for r in offs.itertuples()}
        fu = iv[iv.kind == "fu"][["subject", "tp", "interview"]]
        e = sev[sev.sev < 6].merge(fu, on=["subject", "tp"]).rename(
            columns={"tp": "tp_e", "interview": "int_e"})
        m = o.merge(e, on=["subject", "item"])
        # Same day as the earlier interview: sites often enter the previous interview date as the onset ("since the
        # last visit"), so only a criterion onset (<N>c6_on, the conversion date) is flagged then.
        m = m[((m.date < m.int_e) | ((m.date == m.int_e) & m.field.str.match(CRITERION))) & (m.int_e < m.interview)]
        m = m[[not (pd.notna(off.get((r.subject, r.tp, r.item))) and off[(r.subject, r.tp, r.item)] <= r.int_e)
               for r in m.itertuples()]]
        for (sid, tp), g in m.groupby(["subject", "tp"], sort=False):
            g = g.sort_values(["item", "int_e"]).drop_duplicates(["field"], keep="last")
            parts = [f"{r.field} = {_d(r.date)} is on or before the {_visit(r.tp_e)} PSYCHS ({_d(r.int_e)}), which "
                     f"rated item {r.item} at {int(r.sev)}" for r in g.itertuples()]
            last = g.int_e.max()
            msg = (f"Psychotic-level onset date(s) in this PSYCHS follow-up ({_d(g.interview.iloc[0])}) fall on or "
                   f"before an earlier PSYCHS that rated the same item below 6: {'; '.join(parts)}. Please check "
                   f"the onset date (often it should be the day after the {_d(last)} PSYCHS) or the earlier "
                   f"rating.")
            fields = list(g.field) + [f"{FU}{i}c1" for i in sorted(set(g.item))]
            self._emit(sid, tp, [FU_FORM], fields, msg, [tp] + list(g.tp_e), "CONV-ONSET-6")

    # ------------------------------------------------------------------ rule 9
    def conversion_timeline(self, iv):
        base = iv[(iv.kind == "fu") & (iv.tp == "baseline")].drop_duplicates("subject").set_index("subject").interview
        for sid, c in self._converters().iterrows():
            d = _dates(pd.Series([c.get("chrconv_interview_date", "")])).iloc[0]
            if pd.isna(d):
                continue
            consent = self.consent.get(sid) if self.consent is not None else None
            b = base.get(sid)
            if consent is not None and pd.notna(consent) and d < consent:
                self._emit(sid, "floating", [CONV_FORM, CONSENT_FORM], ["chrconv_interview_date", "chric_consent_date"],
                           f"The conversion date ({_d(d)}) is earlier than the consent date ({_d(consent)}), which "
                           f"would mean the participant was already psychotic when they joined. Please confirm the "
                           f"conversion date, or whether the participant met the exclusion criteria.", ["floating", "screening"], "CONV-ONSET-9")
            elif b is not None and pd.notna(b) and d <= b:
                self._emit(sid, "floating", [CONV_FORM, FU_FORM], ["chrconv_interview_date", FU + "interview_date"],
                           f"The conversion date ({_d(d)}) is "
                           f"{'the same day as' if d == b else f'{(b - d).days} days before'} the baseline PSYCHS "
                           f"({_d(b)}), so all baseline assessments would be after conversion. Please confirm the "
                           f"conversion date.", ["floating", "baseline"], "CONV-ONSET-9")

    # ------------------------------------------------------------------ rule 10
    def conversion_visit(self, iv, on, sev):
        fu = iv[iv.kind == "fu"]
        psy = on[(on.kind == "fu") & on.field.str.match(PSYCHOTIC)].copy()
        psy["item"] = psy.field.str.extract(ITEM, expand=False).astype(int)
        six = sev[sev.sev == 6]
        for sid, c in self._converters().iterrows():
            code = _num(c.get("chrconv_psychs_visit"))
            if code is None or int(code) not in CONV_VISIT:
                continue
            tp = CONV_VISIT[int(code)]
            items = sorted(int(WHICHPS.match(k).group(1)) for k, v in c.items()
                           if WHICHPS.match(k) and _num(v) == 1)
            row = fu[(fu.subject == sid) & (fu.tp == tp)]
            name = f"{_visit(tp)} PSYCHS"
            if row.empty:
                if _num(c.get("chrconv_method")) != 0:
                    continue  # SCID, phone, records...: no PSYCHS needed at that visit
                self._emit(sid, "floating", [CONV_FORM], ["chrconv_psychs_visit"],
                           f"The conversion form says conversion was determined by a PSYCHS (chrconv_method = 0) at "
                           f"the {name} (chrconv_psychs_visit = {int(code)}), but no completed PSYCHS follow-up was "
                           f"found for that visit. Please check the visit on the conversion form or add the PSYCHS.", ["floating", tp], "CONV-ONSET-10")
                continue
            pos = set(psy[(psy.subject == sid) & (psy.tp == tp)].item) | set(six[(six.subject == sid)
                                                                                  & (six.tp == tp)].item)
            ac1 = (row.ac1 == 1).any()
            when = _d(row.interview.iloc[0])
            if not pos and not ac1:
                self._emit(sid, "floating", [CONV_FORM, FU_FORM], ["chrconv_psychs_visit"],
                           f"The conversion form says conversion was seen at the {name} ({when}), but that PSYCHS has "
                           f"no item at severity 6, no psychotic-level onset date, and ac1 is not 1. Please check the "
                           f"visit on the conversion form or the PSYCHS.", ["floating", tp], "CONV-ONSET-10")
            elif items and not (pos & set(items)):
                self._emit(sid, "floating", [CONV_FORM, FU_FORM],
                           ["chrconv_psychs_visit"] + [f"chrconv_whichps___{i}" for i in items],
                           f"The conversion form names PSYCHS item(s) {', '.join(map(str, items))} at the {name} "
                           f"({when}), but that PSYCHS shows a psychotic-level rating only for item(s) "
                           f"{', '.join(map(str, sorted(pos)))}. Please check the items on the conversion form or "
                           f"the visit.",
                           ["floating", tp], "CONV-ONSET-10")