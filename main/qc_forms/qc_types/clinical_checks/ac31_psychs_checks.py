"""QC check: completed PSYCHS follow-ups whose SIPS current status (chrpsychs_fu_ac31) is blank, and what to do.

Port of the analysis script qc_ac31_inputs.py (DPACC Core3, Ofer Pasternak) into the form QC pipeline.

Trigger (stored values, as loaded from the forms DB / combined CSVs): a completed PSYCHS follow-up (form done, a
real interview date and at least one severity rating <N>c1) whose stored ac31 is blank. Left out: stored ac1 and
ac27-ac30 all 0, i.e. never SIPS CHR at that visit (CAARMS-only), where a blank ac31 is by design.

ac31 is a REDCap calc on top of ~590 calcs. Each triggered interview gets one flag with a category:
  re-save                 recalculating the calcs from the entered answers gives an ac31: nothing is missing, the
                          form's calculated fields were not saved again in REDCap;
  re-save (CAARMS-only)   recalculated ac1 and ac27-ac30 are all 0 but stored blank: blank by design once saved;
  fill                    questions of the ac31 rule (ac31_rule_fields.csv) that are shown by their branching logic
                          but blank, at this visit or at screening (every follow-up reads screening);
  fill (other visits)     no rule question is blank there, so the equations are traced down to the blank answers,
                          which are at earlier visits;
  unexplained             none of the above.
The rule list explains the flag, it does not trigger it: a blank question that leaves ac31 calculated is not
flagged. The list (575 fields: follow-up PSYCHS + SOFAS at each follow-up, screening PSYCHS + SOFAS premorbid +
SCID-5 schizotypal) comes from blanking each field in real data and recalculating (ac31_qc_rule.py).

Needs every follow-up visit of a subject at once (follow-up calcs read screening and earlier visits), so it does not
run per row. QCFormsMain makes one instance per network, passes it each timepoint's dataframe as the loop loads it
(collect), and calls it after the network's last timepoint:

    ac31_checks = Ac31PsychsChecks(network, form_check_info)
    for tp in tp_list:
        combined_df = read_combined(...)
        ac31_checks.collect(tp, combined_df)
        ...
    final_output.extend(ac31_checks())

Only the PSYCHS/SOFAS/SCID-schizotypal/FIGS columns of the PSYCHS visits are kept, so no extra DB reads are made.

Equations are read from the pipeline's data dictionary (Utils.read_data_dictionary, current_data_dictionary.csv).
It must be the REDCap dictionary from 2026-12-01 or later: that version fixed the Nd16/Nd30 bracketing and made
Nc7, e20/e22 and e2 depend on their inputs as REDCap now calculates them. With an older dictionary the
recalculation, and so the re-save / fill split, is wrong.

Equations follow REDCap: a blank or missing code (-3, -9, -99, -300, -900, 999, 1901/1903/1909 placeholder dates)
is blank; comparisons with a blank are false except `= ''`; arithmetic with a blank is blank; sum() skips blanks; a
blank compared with a date is the text "NaN" (sorts after every date).

Set "ac31_psychs_checks": false in config.json to turn the check off (its open flags are then marked resolved).
"""
import math
import operator
import os
import re
import sys
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from types import SimpleNamespace

import pandas as pd

parent_dir = "/".join(os.path.realpath(__file__).split("/")[0:-4])
sys.path.insert(1, parent_dir)

from qc_forms.form_check import FormCheck

_HERE = os.path.dirname(os.path.realpath(__file__))
RULE_CSV = os.path.join(_HERE, "ac31_rule_fields.csv")

P = "chrpsychs_fu_"
TARGET = P + "ac31"
STATUS = [P + s for s in ("ac1", "ac27", "ac28", "ac29", "ac30")]
AC31_FORM = "psychs_p9ac32_fu"
CALC_FORMS = ("psychs_p1p8_fu", "psychs_p9ac32_fu")
KEEP_PREFIXES = ("chrpsychs_", "chrsofas_", "chrschizotypal_", "chrfigs_")
ROW_COLS = ("visit_status_string", "recruitment_status_v2")
# PSYCHS follow-up visits (DB / dictionary event names) and the pipeline's timepoint names for them
VISITS = ["baseline", "month_1", "month_2", "month_3", "month_6", "month_12", "month_18", "month_24", "conversion"]
OTHER = ["screening"]  # only read (cross-visit references)
TP_OF = {v: v.replace("month_", "month") for v in VISITS + OTHER}
VISIT_OF = {tp: v for v, tp in TP_OF.items()}
LABEL = {1: "psychosis", 2: "progression", 3: "persistence", 4: "partial remission", 5: "full remission"}
MAX_LISTED = 12  # fields named in the error message; affected_variables holds them all

# ---------------------------------------------------------------------------
# Missing values and form status (same rules as the analysis' form_status.py)
# ---------------------------------------------------------------------------
EMPTY_VALUE = re.compile(r"^(-\d+(\.0+)?|999(\.0+)?|19(01|03|09)-\d\d-\d\d.*)$")
ADMIN = re.compile(r"(interview_date(_fu)?|entry_date(_fu)?|missing\w*|(redcap_users?|redacp_user|redcao_user|username)"
                   r"(_fu|_\d)?|date_added|add_date|qaqc\w*|comments?|_complete)$")
CODE_OPTION = re.compile(r"___(_\d+|19\d\d_\d\d_\d\d)$")
FLAG_SUFFIXES = ("missing", "missing_fu", "missing_fu_2", "missing_all")


def _real_value(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return False
    t = str(v).strip()
    return t != "" and not EMPTY_VALUE.match(t)


def _real(df):
    """True where a cell holds a real answer (not blank, not a missing code or placeholder date)."""
    txt = df.apply(lambda s: s.astype(str).str.strip())
    return df.notna() & (txt != "") & ~txt.apply(lambda s: s.str.match(EMPTY_VALUE))


def _form_status(df, stem):
    """Per row: "missing" when a missing checkbox is ticked, "empty" when no item holds an answer, "" when done."""
    pre = stem + "_"
    cols = [c for c in df.columns if c.startswith(pre)]
    items = [c for c in cols if not ADMIN.search(c) and "___" not in c]
    boxes = [c for c in cols if not ADMIN.search(c) and "___" in c and not CODE_OPTION.search(c)]
    out = pd.Series("", index=df.index)
    if items or boxes:
        answered = _real(df[items]).any(axis=1) if items else pd.Series(False, index=df.index)
        if boxes:
            answered |= df[boxes].apply(pd.to_numeric, errors="coerce").eq(1).any(axis=1)
        out[~answered] = "empty"
    flags = [pre + s for s in FLAG_SUFFIXES if pre + s in df]
    if flags:
        out[df[flags].apply(pd.to_numeric, errors="coerce").eq(1).any(axis=1)] = "missing"
    return out


# ---------------------------------------------------------------------------
# REDCap equation evaluation (same rules as the analysis' redcap_calc.py + calc_field_mismatch.py)
# ---------------------------------------------------------------------------
REF = re.compile(r"\[([a-z0-9_]+)(?:\(([^)]*)\))?\]")
EVENT_REF = re.compile(r"\[([a-z0-9_]+_arm_\d+)\]\[([a-z0-9_]+)\]")
ISO = re.compile(r"^(\d{4}-\d\d-\d\d)T(\d\d:\d\d):(\d\d)(\.\d+)?(Z|[+-]\d\d:?\d\d)?$")
DATETIME = re.compile(r"^\d{4}-\d\d-\d\d( \d\d:\d\d(:\d\d)?)?$")


def _nan_cmp(op):
    # REDCap compares a blank with a date as the text "NaN" ("NaN" > "2023-..."); with anything else it is false
    def f(self, o):
        return isinstance(o, str) and DATETIME.match(o) is not None and op("NaN", o)
    return f


class _Blank:
    def __eq__(self, o): return o is BLANK or o == ""
    def __ne__(self, o): return not self.__eq__(o)
    __lt__, __le__ = _nan_cmp(operator.lt), _nan_cmp(operator.le)
    __gt__, __ge__ = _nan_cmp(operator.gt), _nan_cmp(operator.ge)
    def __add__(self, o): return BLANK
    __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = __add__
    def __bool__(self): return False
    def __hash__(self): return 0
    def __repr__(self): return "BLANK"


BLANK = _Blank()


def val(v):
    """Cell -> float, date/datetime string, other string, or BLANK (blank or missing code)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return BLANK
    v = str(v).strip()
    if v == "" or EMPTY_VALUE.match(v):
        return BLANK
    m = ISO.match(v)  # PRESCIENT: 2023-10-10T11:45:00+00:00 -> 2023-10-10 11:45 (date only at midnight)
    if m:
        return m.group(1) if m.group(2) == "00:00" and m.group(3) == "00" else f"{m.group(1)} {m.group(2)}"
    if DATETIME.match(v):
        return v
    try:
        return float(v)
    except ValueError:
        return v


def IF(cond, a, b):
    return a if cond is True or (cond not in (False, BLANK, None) and bool(cond)) else b


def SUM(*xs):
    v = [x for x in xs if x is not BLANK and x != ""]
    return sum(v) if v else BLANK


def rc_round(x, n=0):
    if x is BLANK or isinstance(x, str):
        return BLANK
    return float(Decimal(str(x)).quantize(Decimal(1).scaleb(-int(n)), rounding=ROUND_HALF_UP))


def _dt(s):
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except (ValueError, TypeError):
            pass
    return None


def datediff(a, b, unit="d", fmt="ymd", signed=False):
    if a is BLANK or b is BLANK:
        return BLANK
    da, db = _dt(a), _dt(b)
    if da is None or db is None:
        return BLANK
    sec = (db - da).total_seconds()
    r = sec / {"y": 365.2425 * 86400, "M": 30.44 * 86400, "d": 86400, "h": 3600, "m": 60, "s": 1}[unit]
    return r if signed is True else abs(r)


def _s(x):
    if x is BLANK:
        return ""
    return str(int(x)) if isinstance(x, float) and x.is_integer() else str(x)


FUNCS = {"IF": IF, "SUM": SUM, "round": rc_round, "datediff": datediff, "true": True, "false": False,
         "left": lambda x, n: _s(x)[:int(n)], "right": lambda x, n: _s(x)[-int(n):],
         "mid": lambda x, s, n: _s(x)[int(s) - 1:int(s) - 1 + int(n)]}


def translate(expr):
    """REDCap equation / branching logic -> Python expression using V(field) and E(event, field)."""
    e = expr.replace("\n", " ")
    e = EVENT_REF.sub(lambda m: f"E('{m.group(1)}','{m.group(2)}')", e)
    e = REF.sub(lambda m: f"V('{m.group(1)}___{m.group(2)}')" if m.group(2) else f"V('{m.group(1)}')", e)
    e = re.sub(r"'(-?\d+(?:\.\d+)?)'", r"\1", e)
    e = re.sub(r'"(-?\d+(?:\.\d+)?)"', r"\1", e)
    e = e.replace("<>", "!=")
    e = re.sub(r"(?<![<>!=])=(?!=)", "==", e)
    e = re.sub(r"\bif\s*\(", "IF(", e, flags=re.I)
    e = re.sub(r"\bsum\s*\(", "SUM(", e, flags=re.I)
    e = re.sub(r"\bAND\b", "and", re.sub(r"\bOR\b", "or", e))
    return re.sub(r"\btrue\b", "True", e)


def refs(expr):
    """Same-event fields an expression reads (event-qualified references left out)."""
    if not isinstance(expr, str):
        return []
    return list(dict.fromkeys(f for f, _ in REF.findall(EVENT_REF.sub("", expr)) if not re.search(r"_arm_\d+$", f)))


API_COLUMNS = {"field_name": "Variable / Field Name", "form_name": "Form Name", "field_type": "Field Type",
               "field_label": "Field Label", "select_choices_or_calculations": "Choices, Calculations, OR Slider Labels",
               "branching_logic": "Branching Logic (Show field only if...)"}


def normalize_dictionary(dd):
    """REDCap dictionary (download or API metadata export) -> indexed by field, columns type/calc/branching/form/
    label, blank equations as NaN."""
    d = dd.rename(columns=API_COLUMNS)
    d = d.drop_duplicates("Variable / Field Name").set_index("Variable / Field Name")
    d = d.rename(columns={"Field Type": "type", "Choices, Calculations, OR Slider Labels": "calc",
                          "Branching Logic (Show field only if...)": "branching", "Form Name": "form",
                          "Field Label": "label"})
    for c in ("calc", "branching"):
        d[c] = d[c].where(d[c].fillna("").astype(str).str.strip() != "")
    return d


# ---------------------------------------------------------------------------
# One network's PSYCHS follow-ups, with lazily recalculated calcs per (subject, visit)
# ---------------------------------------------------------------------------
class Ac31Model:
    """Port of psychs_ac31_missing_inputs.Model + ac31_qc_rule.Engine (screening calcs taken as stored)."""

    def __init__(self, frames, dd):
        self.dd = dd
        self.rows = {v: frames.get(v, pd.DataFrame()) for v in VISITS + OTHER}
        self.cols = {v: set(df.columns) for v, df in self.rows.items()}
        self.keep = {v: [c for c in df.columns if c.startswith(KEEP_PREFIXES)] for v, df in self.rows.items()}
        self.code, self.cache, self._raw = {}, {}, {}
        calcs = [f for f in dd.index if dd.at[f, "type"] == "calc" and dd.at[f, "form"] in CALC_FORMS]
        deps = {f: [d for d in refs(dd.at[f, "calc"]) if d in calcs] for f in calcs}
        order, state = [], {}

        def go(f):  # same-visit dependency order, so one pass settles every calc
            if state.get(f) == 2:
                return
            if state.get(f) == 1:
                raise ValueError(f"cycle in PSYCHS calcs at {f}")
            state[f] = 1
            for d in deps[f]:
                go(d)
            state[f] = 2
            order.append(f)
        for f in calcs:
            go(f)
        self.calcs = order
        self.done = {}
        for v in VISITS:
            df = self.rows[v]
            c1 = [f"{P}{n}c1" for n in range(1, 16) if f"{P}{n}c1" in df]
            if df.empty or not c1 or P + "interview_date" not in df:
                self.done[v] = set()
                continue
            ok = (_form_status(df, "chrpsychs_fu") == "") & _real(df[c1]).any(axis=1) & \
                _real(df[[P + "interview_date"]]).any(axis=1)
            self.done[v] = set(df.index[ok])

    def _code(self, field, col):
        if (field, col) not in self.code:
            self.code[(field, col)] = compile(translate(self.dd.at[field, col]), field, "eval")
        return self.code[(field, col)]

    def raw(self, sid, visit):
        """The kept cells of the visit's row, as loaded (str)."""
        key = (sid, visit)
        if key not in self._raw:
            df = self.rows.get(visit)
            self._raw[key] = (dict(zip(self.keep[visit], df.loc[sid, self.keep[visit]].tolist()))
                              if df is not None and sid in df.index else {})
        return self._raw[key]

    def ev(self, field, row, col="calc", sid=None):
        def E(event, x):
            v = event.split("_arm_")[0]
            return self.recalc(sid, v).get(x, BLANK) if v in VISITS + OTHER else BLANK
        try:
            r = eval(self._code(field, col), {**FUNCS, "V": lambda x: row.get(x, BLANK), "E": E})
        except (TypeError, ZeroDivisionError, ValueError, ArithmeticError):
            r = BLANK
        r = 1.0 if r is True else 0.0 if r is False else r
        return BLANK if isinstance(r, str) and r.strip() in ("", "NaN") else r

    def shown(self, field, row, sid):
        b = self.dd.at[field, "branching"]
        return not isinstance(b, str) or self.ev(field, row, "branching", sid) not in (BLANK, 0.0)

    def recalc(self, sid, visit):
        """Values of the visit's row (val()); at follow-ups every PSYCHS fu calc is recomputed."""
        key = (sid, visit)
        if key in self.cache:
            return self.cache[key]
        row = {k: val(x) for k, x in self.raw(sid, visit).items()}
        # the row being built answers references to its own visit and stops cycles through other visits
        self.cache[key] = row
        if row and visit in VISITS:
            for f in self.calcs:
                row[f] = self.ev(f, row, sid=sid)
        return row

    def _other_done(self, sid, visit):
        """Follow another visit only if its PSYCHS was done (a follow-up also needs a real interview date)."""
        df = self.rows[visit]
        if sid not in df.index:
            return False
        stem = "chrpsychs_scr" if visit == "screening" else "chrpsychs_fu"
        one = df.loc[[sid], [c for c in df.columns if c.startswith(stem + "_")]]
        if _form_status(one, stem).iloc[0] != "":
            return False
        return visit == "screening" or (P + "interview_date" in one and
                                        bool(_real(one[[P + "interview_date"]]).iloc[0, 0]))

    def trace(self, sid, visit):
        """(visit, field) of blank entered fields, shown by branching, under the blank status items."""
        found, seen = set(), set()

        def node(v, f):
            if (v, f) in seen or f not in self.dd.index:
                return
            seen.add((v, f))
            row = self.recalc(sid, v)
            if self.dd.at[f, "type"] == "calc":
                eq = self.dd.at[f, "calc"]
                for d in refs(eq):
                    if d in self.dd.index and row.get(d, BLANK) is BLANK:
                        node(v, d)
                for e, d in EVENT_REF.findall(eq):
                    ev = e.split("_arm_")[0]
                    if ev in VISITS + OTHER and self.raw(sid, ev) and \
                            self.recalc(sid, ev).get(d, BLANK) is BLANK and self._other_done(sid, ev):
                        node(ev, d)
                return
            if self.shown(f, row, sid):
                found.add((v, f))
            else:
                for b in refs(self.dd.at[f, "branching"]):
                    if b in self.dd.index and row.get(b, BLANK) is BLANK:
                        node(v, b)

        for s in STATUS:
            if self.recalc(sid, visit).get(s, BLANK) is BLANK:
                node(visit, s)
        return found


def read_rule(path=RULE_CSV):
    """Rule fields: (follow-up fields, screening fields)."""
    rule = pd.read_csv(path)
    return (rule.loc[rule.event == "follow-up", "field"].tolist(),
            rule.loc[rule.event == "screening", "field"].tolist())


def find_blank_ac31(model, rule_fu, rule_scr):
    """One dict per completed follow-up with stored ac31 blank (CAARMS-only by design left out)."""
    out = []
    for v in VISITS:
        for sid in sorted(model.done[v]):
            raw = model.raw(sid, v)
            if val(raw.get(TARGET)) is not BLANK:
                continue
            if all(val(raw.get(s)) == 0 for s in STATUS):
                continue  # never SIPS CHR at this visit: blank by design
            row = model.recalc(sid, v)
            new = row.get(TARGET, BLANK)
            hit = []
            if new is not BLANK:
                cat = "re-save"
            elif all(row.get(s, BLANK) == 0 for s in STATUS):
                cat = "re-save (CAARMS-only)"
            else:
                hit = [(v, f) for f in rule_fu
                       if f in model.dd.index and not _real_value(raw.get(f)) and model.shown(f, row, sid)]
                if sid in model.rows["screening"].index:
                    srow, sraw = model.recalc(sid, "screening"), model.raw(sid, "screening")
                    hit += [("screening", f) for f in rule_scr
                            if f in model.dd.index and not _real_value(sraw.get(f)) and model.shown(f, srow, sid)]
                cat = "fill"
                if not hit:
                    hit = sorted(model.trace(sid, v))
                    cat = "fill (other visits)" if hit else "unexplained"
            out.append({"subject": sid, "visit": v, "category": cat, "fields": hit,
                        "interview_date": str(raw.get(P + "interview_date", ""))[:10],
                        "ac31_recalc": LABEL.get(int(new), new) if new is not BLANK else ""})
    return out


def message(r):
    def name(fv, f):
        return f.removeprefix(P) + (f" ({fv})" if fv != r["visit"] else "")
    names = [name(fv, f) for fv, f in r["fields"]]
    listed = ", ".join(names[:MAX_LISTED]) + (f" and {len(names) - MAX_LISTED} more" if len(names) > MAX_LISTED else "")
    cat = r["category"]
    if cat == "re-save":
        return ("SIPS current status is blank although every answer it needs is entered. Re-save the PSYCHS "
                f"follow-up form so REDCap recalculates it (it would be: {r['ac31_recalc']}).")
    if cat == "re-save (CAARMS-only)":
        return ("SIPS current status is blank and its inputs (ac1, ac27-ac30) are not stored. Re-save the PSYCHS "
                "follow-up form; the recalculated values show the subject did not meet SIPS CHR criteria at this "
                "visit (CAARMS-only), where a blank status is expected.")
    if cat == "fill":
        return (f"SIPS current status cannot be calculated: {len(names)} question(s) shown by the form are "
                f"unanswered: {listed}. Answer them (a missing code such as -9 also blocks the calculation) and "
                "re-save the form.")
    if cat == "fill (other visits)":
        return (f"SIPS current status cannot be calculated because answers it reads from other visits are blank: "
                f"{listed}. Answer them and re-save this visit's PSYCHS follow-up form.")
    return ("SIPS current status is blank and recalculation cannot find the missing input. Please review the PSYCHS "
            "follow-up form.")


class Ac31PsychsChecks(FormCheck):
    """Collects one network's PSYCHS visits as the QC loop loads them, then flags every completed PSYCHS follow-up
    whose stored chrpsychs_fu_ac31 is blank (see module docstring)."""

    def __init__(self, network, form_check_info, data_dictionary=None):
        super().__init__("multiple_timepoints", network, form_check_info)
        self.enabled = self.config_info.get("ac31_psychs_checks", True) is not False
        self.frames = {}
        self._dd = data_dictionary
        # (subject, timepoint, variable) of every question named in an ac31
        # flag. QCFormsMain uses it to drop "Variable is blank." flags for the
        # same question at the same visit, so a blank question is flagged once.
        self.named_fields = set()

    def collect(self, tp, combined_df):
        """Keep the PSYCHS-related columns of one timepoint's dataframe (no-op for other timepoints)."""
        visit = VISIT_OF.get(tp)
        if not self.enabled or visit is None:
            return
        cols = [c for c in combined_df.columns if c.startswith(KEEP_PREFIXES) or c in ROW_COLS]
        df = combined_df[["subjectid"] + cols].drop_duplicates("subjectid").set_index("subjectid")
        # everything as text, blanks as "" (read_combined may give numbers or NaN depending on its arguments)
        self.frames[visit] = df.astype(object).where(df.notna(), "").astype(str)

    def __call__(self):
        if not self.enabled:
            return []
        dd = normalize_dictionary(self._dd if self._dd is not None else self.utils.read_data_dictionary())
        missing = [f for f in [TARGET] + STATUS if f not in dd.index or dd.at[f, "type"] != "calc"]
        if missing:
            raise KeyError(f"[ac31_psychs_checks] data dictionary has no calc field(s) {missing}")
        if P + "e3a" in dd.index:
            print("[ac31_psychs_checks] WARNING: the data dictionary still has chrpsychs_fu_e3a (removed in the "
                  "2026-12-01 REDCap dictionary); re-save / fill categories may be wrong.")
        rule_fu, rule_scr = read_rule()
        model = Ac31Model(self.frames, dd)
        results = find_blank_ac31(model, rule_fu, rule_scr)
        counts = pd.Series([r["category"] for r in results]).value_counts().to_dict() if results else {}
        print(f"[ac31_psychs_checks] {self.network}: {len(results)} completed PSYCHS follow-ups with blank ac31 "
              f"{counts}")
        for r in results:
            self.flag(r, model)
        self.frames = {}  # free the network's data
        return self.final_output_list

    def flag(self, r, model):
        sid, visit = r["subject"], r["visit"]
        info = self.subject_info.get(sid)
        if info is None or str(info.get("cohort", "")).lower() != "chr":
            return
        src = model.rows[visit].loc[sid]
        curr_row = SimpleNamespace(subjectid=sid, **{c: src.get(c, "") for c in ROW_COLS})
        fields = list(dict.fromkeys(f for _, f in r["fields"]))
        forms = list(dict.fromkeys([AC31_FORM] + [model.dd.at[f, "form"] for f in fields]))
        tps = list(dict.fromkeys([TP_OF[visit]] + [TP_OF[fv] for fv, _ in r["fields"]]))
        self.timepoint = TP_OF[visit]  # create_row_output reads it (displayed timepoint, screening priority)
        self.final_output_list.append(self.create_row_output(
            curr_row, forms, [TARGET] + fields, message(r), {"affected_timepoints": tps}))
        for fv, f in r["fields"]:
            self.named_fields.add((sid, TP_OF[fv], f))