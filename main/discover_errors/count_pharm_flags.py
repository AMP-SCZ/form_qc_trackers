"""
Count the 20 pharmaceutical QC flags (from the Pharmaceutical QC Flag Guide)
in the PRONET trackers: V2 first, then V1.

Usage:
    python count_pharm_flags.py
    python count_pharm_flags.py --open-only     # skip resolved rows

Output: one table with the count of each flag in V2 and V1
(Main Report + Secondary Report), plus any pharm messages that did not
match any of the 20 flags.
"""

import argparse
import re
import pandas as pd

V2_PATH = "/home/ks2243/formqc_stagingv2/testing/formatted_outputs/dropbox_files/PRONET/combined/PRONET_Output_V2.xlsx"
V1_PATH = "/home/ks2243/formqc_stagingv1/PRONET/combined/PRONET_Output.xlsx"
SHEETS = ["Main Report", "Secondary Report"]

# Guide number, short name, and a phrase that appears only in that flag's message
FLAGS = [
    (1, "Modification Date Before Latest Assessment", r"is before the latest assessment date"),
    (2, "Medication Start Date After End Date", r"ends before it starts"),
    (3, "Medication Date After Form Modification Date", r"Medication onset/offset dates cannot occur after the form modification date"),
    (4, "First-Dose Date Does Not Match Onset Date", r"portion of the first-dose datetime"),
    (5, "Possible Duplicate Medication Course", r"Possible duplicate medication course"),
    (6, "No-Medication Period Overlaps With Another Course", r"overlaps another medication course"),
    (7, "No-Medication Period Missing End Date", r"A no-medication period has no end date"),
    (8, "Ongoing Medication in Past Treatment Form", r"past pharmaceutical treatment form cannot be ongoing"),
    (9, "Ongoing Flag Conflicts With Offset Date", r"is flagged as ongoing/intermittent"),
    (10, "Current Medication Ends Before Past Form Date", r"before the past pharmaceutical treatment assessment date"),
    (11, "No Information Code (888) With Other Data Present", r"coded as no-information"),
    (12, "No Medication Code (999) With Other Data Present", r"is coded as no medication \("),
    (13, "Blinded Medication Code Still Present", r"blinded-medication code"),
    (14, "Compliance Value Out of Range", r"Medication compliance is out of range"),
    (15, "Invalid Negative Frequency Code", r"Medication frequency is negative"),
    (16, "Acute Injection Course Longer Than Two Weeks", r"An acute-injection medication course"),
    (17, "Combination Medication Dose Missing '+' Separator", r"does not record both component doses"),
    (18, "Medication Dose Exceeds Clinical-Use Cutoff", r"exceeds the clinical-use cutoff"),
    (19, "Lifetime AP Exposure Inconsistent With Past Treatment", r"is reported on lifetime_ap_exposure_screen"),
    (20, "Past Treatment Date >20 Days After Current", r"is more than 20 days after"),
]

# V1 used different column names; rename them to the V2 names
V1_TO_V2 = {"Participant": "Subject", "Form": "General Flag",
            "Flags": "Specific Flags", "Manually Resolved": "Manually Marked as Resolved"}

# Splits a Specific Flags cell into "variable : message" entries
ENTRY_SPLIT = re.compile(r"\s*\|\s*(?=[A-Za-z_][A-Za-z0-9_]*\s*:)")


def blank(series):
    return series.isna() | series.astype(str).str.strip().isin(["", "nan", "NaT"])


def load(path, open_only):
    frames = []
    for sheet in SHEETS:
        try:
            df = pd.read_excel(path, sheet_name=sheet, dtype=str)
        except ValueError:
            print(f"  (sheet '{sheet}' not found in {path})")
            continue
        df = df.rename(columns={k: v for k, v in V1_TO_V2.items() if k in df.columns})
        if open_only:
            for col in ["Date Resolved", "Manually Marked as Resolved"]:
                if col in df.columns:
                    df = df[blank(df[col])]
        df["sheet"] = sheet
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def count(df):
    """Return {flag number: {sheet: count}} and the unmatched pharm entries."""
    counts = {n: {s: 0 for s in SHEETS} for n, _, _ in FLAGS}
    unmatched = []
    if df.empty or "Specific Flags" not in df.columns:
        return counts, unmatched
    for _, row in df.iterrows():
        text = str(row.get("Specific Flags", "") or "")
        if text in ("", "nan"):
            continue
        for entry in ENTRY_SPLIT.split(text):
            hit = False
            for n, _, pattern in FLAGS:
                if re.search(pattern, entry, re.IGNORECASE):
                    counts[n][row["sheet"]] += 1
                    hit = True
                    break
            # anything on a pharm form that isn't one of the 20 flags
            if (not hit and "pharm" in str(row.get("General Flag", "")).lower()
                    and "blank" not in entry.lower()):
                unmatched.append((row["sheet"], entry[:150]))
    return counts, unmatched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--open-only", action="store_true",
                        help="only count rows that are not resolved")
    args = parser.parse_args()

    results = {}
    for label, path in [("V2", V2_PATH), ("V1", V1_PATH)]:
        print(f"Reading {label}: {path}")
        df = load(path, args.open_only)
        print(f"  {len(df)} rows")
        results[label] = count(df)

    rows = []
    for n, name, _ in FLAGS:
        row = {"#": n, "Flag": name}
        for label in ["V2", "V1"]:
            c = results[label][0][n]
            row[f"{label} Main"] = c["Main Report"]
            row[f"{label} Secondary"] = c["Secondary Report"]
            row[f"{label} Total"] = c["Main Report"] + c["Secondary Report"]
        rows.append(row)
    table = pd.DataFrame(rows)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 55)
    print("\n=== Pharm flag counts (PRONET) ===")
    print(table.to_string(index=False))

    print("\nFlags with 0 in V2 but found in V1:")
    missing = table[(table["V2 Total"] == 0) & (table["V1 Total"] > 0)]
    print(missing[["#", "Flag", "V1 Total"]].to_string(index=False) if len(missing) else "  none")

    for label in ["V2", "V1"]:
        unmatched = results[label][1]
        print(f"\n{label}: {len(unmatched)} pharm-form entries that match none of the 20 flags"
              " (excluding 'Variable is blank'):")
        for sheet, entry in unmatched[:15]:
            print(f"  [{sheet}] {entry}")

    out = "pharm_flag_counts.csv"
    table.to_csv(out, index=False)
    print(f"\nSaved table to {out}")


if __name__ == "__main__":
    main()