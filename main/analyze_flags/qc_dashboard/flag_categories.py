"""SCID flag wording and priorities, from one Excel file.

flag_categories.xlsx (first sheet, e.g. "new flag summaries") has:

    flag         the flag as the pipeline used to write it,
                 "variable : message"
    summary      the new wording for that flag's message (optional)
    importance   High priority    -> shown as Very high
                 Medium priority  -> shown as High
                 Low priority     -> shown as Medium
                 Unimportant      -> shown as Low
                 (the older labels still work: Important - High priority,
                 Important - Medium priority, Would be nice, Not important,
                 and "Very high priority")

Two things are looked up here:

  reword(variable, message)    -> the new wording (used by the QC
                                  pipeline when it creates a flag, so the
                                  trackers show the new text)
  category(variable, message)  -> Very high / High / Medium / Low /
                                  Unknown (used by the dashboard); works
                                  with the old AND the new wording

Where the Excel is read from: the dependencies folder named in
config.json, or, if it is not there, the folder of this file.

How a flag is matched
---------------------
1. Exact text (ignoring upper/lower case, extra spaces and a final ".").
2. If that fails: the same variable and the same message with the
   VALUES left out. Contradiction messages carry values, for example
   "(chrscid_a108 = , chrscid_a70 = 3, chrscid_d2 = 1)"; a new
   combination of values still matches that check.
A flag that is not in the Excel keeps its wording and is "Unknown".
"""

import json
import re
from pathlib import Path

import pandas as pd

FILE_NAME = "flag_categories.xlsx"
_HERE = Path(__file__).resolve().parent


def _category_file():
    """Dependencies folder (from config.json) first, else next to this file."""
    try:
        repo = Path(__file__).resolve().parents[3]
        config = json.loads((repo / "config.json").read_text())
        candidate = Path(config["paths"]["dependencies_path"]) / FILE_NAME
        if candidate.exists():
            return candidate
    except Exception:
        pass
    return _HERE / FILE_NAME


CATEGORY_FILE = _category_file()

VERY_HIGH = "Very high"
HIGH = "High"
MEDIUM = "Medium"
LOW = "Low"
UNKNOWN = "Unknown"

# Display order (most important first). Also the order flags are listed in.
CATEGORIES = (VERY_HIGH, HIGH, MEDIUM, LOW, UNKNOWN)

# Excel wording -> priority shown on the dashboard (each moved UP one level).
_EXCEL_NAMES = {
    # current Excel ("new flag summaries")
    "high priority": VERY_HIGH,
    "medium priority": HIGH,
    "low priority": MEDIUM,
    "unimportant": LOW,
    # older Excel
    "important - high priority": VERY_HIGH,
    "important - medium priority": HIGH,
    "would be nice": MEDIUM,
    "not important": LOW,
    # the dashboard's own names
    "very high": VERY_HIGH,
    "very high priority": VERY_HIGH,
}


def rank(category):
    """Sort position: Very high first, Unknown (or no category) last."""
    try:
        return CATEGORIES.index(category)
    except ValueError:
        return len(CATEGORIES)


def _text(value):
    """Lower case, single spaces, no final full stop."""
    text = re.sub(r"\s+", " ", str(value or "")).strip().lower()
    return text.rstrip(".").strip()


def _without_values(message):
    """The message with every "name = value" value removed."""
    return re.sub(r"=\s*[^,()]*", "=", _text(message)).strip()


def _key(variable, message):
    return f"{_text(variable)} : {_text(message)}"


def _loose_key(variable, message):
    return f"{_text(variable)} : {_without_values(message)}"


_cache = None


def _load():
    """Lookup tables, read once:
    category: {exact key: cat}, {loose key: cat}
    wording:  {exact key: summary}, {loose key: summary}
    """
    global _cache
    if _cache is not None:
        return _cache
    cat_exact, cat_loose, new_exact, new_loose = {}, {}, {}, {}

    def keep_higher(table, key, category):
        if key not in table or rank(category) < rank(table[key]):
            table[key] = category

    try:
        frame = pd.read_excel(CATEGORY_FILE, sheet_name=0, dtype=str,
                              keep_default_na=False)
        frame.columns = [str(c).strip().lower() for c in frame.columns]
        summaries = frame["summary"] if "summary" in frame else [""] * len(frame)
        unknown_names = set()
        for flag, importance, summary in zip(frame["flag"], frame["importance"],
                                             summaries):
            flag, summary = str(flag).strip(), str(summary).strip()
            if " : " not in flag:
                continue                      # empty or malformed row
            variable, message = flag.split(" : ", 1)
            if summary:
                new_exact.setdefault(_key(variable, message), summary)
                new_loose.setdefault(_loose_key(variable, message), summary)
            category = _EXCEL_NAMES.get(_text(importance))
            if category is None:
                if str(importance).strip():
                    unknown_names.add(str(importance).strip())
                continue
            # old wording and new wording both get the priority
            cat_exact.setdefault(_key(variable, message), category)
            cat_loose.setdefault(_loose_key(variable, message), category)
            if summary:
                keep_higher(cat_exact, _key(variable, summary), category)
                keep_higher(cat_loose, _loose_key(variable, summary), category)
        print(f"[flag categories] {len(frame):,} SCID flags loaded from "
              f"{CATEGORY_FILE} ({len(new_exact):,} with new wording).")
        if unknown_names:
            print("[flag categories] WARNING: unrecognised importance "
                  f"values ignored: {sorted(unknown_names)}")
    except Exception as error:   # never stop the pipeline/dashboard for this
        print(f"[flag categories] WARNING: could not read {CATEGORY_FILE} "
              f"({type(error).__name__}: {error}). SCID flags keep their "
              "wording and are shown as Unknown.")
    _cache = (cat_exact, cat_loose, new_exact, new_loose)
    return _cache


def category(variable, message):
    """Priority of one flag: Very high, High, Medium, Low or Unknown."""
    cat_exact, cat_loose, _, _ = _load()
    return (cat_exact.get(_key(variable, message))
            or cat_loose.get(_loose_key(variable, message))
            or UNKNOWN)


def reword(variable, message):
    """The new wording of a flag's message, or the message unchanged."""
    _, _, new_exact, new_loose = _load()
    return (new_exact.get(_key(variable, message))
            or new_loose.get(_loose_key(variable, message))
            or message)