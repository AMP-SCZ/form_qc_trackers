"""One-time update: give existing SCID flags the team's new wording.

Why
---
form_check.py now writes SCID flags with the new wording from
flag_categories.xlsx. The pipeline, the trackers and the review website
recognise a flag by its exact text, so without this update every existing
SCID flag would close as "resolved" and come back as "new" on the next
run, losing its comments, manual resolutions and days since detected.

This script rewrites the existing records to the new wording, using the
SAME lookup as form_check.py, so the next run sees the same flags:

  1. combined_qc_flags.parquet in current_output, old_output, new_output
     (the error_message of SCID flags)
  2. the review website's reviews.json and web_reviews_applied.json
     (each flag's ID is rebuilt from the new wording, so website comments
     stay attached)

A backup of every file is saved next to it (*.before_scid_wording).
Nothing else is changed.

How to run (from main/)
-----------------------
  1. Put the new flag_categories.xlsx and the new form_check.py /
     flag_categories.py in place.
  2. Check first (changes nothing):
         python migrate_scid_wording.py
  3. Stop the review server (it is the only writer of reviews.json).
  4. Run it for real:
         python migrate_scid_wording.py --apply
  5. Start the review server again, then run run_qc.py as usual.

Run it ONCE. Running it again is harmless (flags already in the new
wording are left as they are).
"""

import argparse
import json
import os
import shutil
import socket
import sys
from pathlib import Path

import pandas as pd

MAIN_DIR = Path(__file__).resolve().parent
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from analyze_flags.qc_dashboard import flag_categories            # noqa: E402
from analyze_flags.qc_dashboard.participant_qc_tab import (        # noqa: E402
    clean, flag_key)

BACKUP_SUFFIX = ".before_scid_wording"
REVIEW_DIR = Path(os.environ.get("FORMQC_REVIEW_DIR",
                                 "/data/predict1/formqc/review_data"))
REVIEW_PORT = 8444


def is_scid(variable, form):
    """Same test as form_check.py uses before rewording."""
    return (str(variable).startswith(("chrscid", "hcscid"))
            or str(form).startswith("scid5"))


def new_flag_text(error_message, form):
    """'variable : old message' -> 'variable : new message' (or unchanged)."""
    text = str(error_message)
    if " : " not in text:
        return text
    variable, message = text.split(" : ", 1)
    if not is_scid(variable, form):
        return text
    return f"{variable} : {flag_categories.reword(variable, message)}"


def backup(path):
    target = Path(str(path) + BACKUP_SUFFIX)
    if not target.exists():               # keep the very first original
        shutil.copy2(path, target)
    return target


def write_json_safely(path, data):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def server_running():
    try:
        with socket.create_connection(("127.0.0.1", REVIEW_PORT), timeout=1):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------------------

def update_flag_records(outputs, apply):
    for folder in ("current_output", "old_output", "new_output"):
        path = outputs / folder / "combined_qc_flags.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        forms = df["displayed_form"].fillna("").astype(str)
        new = [new_flag_text(m, f) for m, f in zip(df["error_message"], forms)]
        changed = df["error_message"].astype(str) != pd.Series(new, index=df.index)
        n = int(changed.sum())

        print(f"\n{folder}: {len(df):,} flags, {n:,} SCID flags get the new wording")
        if n:
            moved = df[changed]
            for column, label in (("manually_resolved", "manually resolved"),
                                  ("comments", "with network comments"),
                                  ("site_comments", "with site comments")):
                if column in moved:
                    kept = (moved[column].fillna("").astype(str).str.strip() != "").sum()
                    print(f"   {kept:,} of them are {label} (kept as they are)")
            same = (df.assign(_new=new)[changed]
                    .groupby(["network", "subject", "displayed_timepoint",
                              "displayed_form", "_new"]).size())
            merged = int((same - 1).clip(lower=0).sum())
            if merged:
                print(f"   note: {merged:,} rows now read the same as another row "
                      "of the same visit (different old messages, one new wording)")
            before = moved["error_message"].astype(str).iloc[0]
            print(f"   example: {before[:90]}")
            print(f"        ->  {new[changed.values.nonzero()[0][0]][:90]}")
        if apply and n:
            print(f"   backup: {backup(path).name}")
            df["error_message"] = new
            # Same visit + form + new wording twice: keep one row, the one
            # with a manual resolution or comment if there is one (the
            # pipeline now also keeps one such flag per visit).
            scid = df["displayed_form"].fillna("").astype(str).str.startswith("scid5")
            keys = ["network", "subject", "displayed_timepoint",
                    "displayed_form", "error_message"]
            note = pd.Series(0, index=df.index)
            for column in ("manually_resolved", "comments", "site_comments"):
                if column in df:
                    note += (df[column].fillna("").astype(str).str.strip() != "").astype(int)
            order = df.assign(_note=note).sort_values("_note", ascending=False,
                                                      kind="stable")
            dropped = order[scid.loc[order.index]].duplicated(keys, keep="first")
            drop_index = dropped[dropped].index
            df = df.drop(index=drop_index)
            if len(drop_index):
                print(f"   {len(drop_index):,} duplicate rows merged into one")
            temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            df.to_parquet(temporary, index=False)
            os.replace(temporary, path)
            print("   saved")


def update_reviews(outputs, apply):
    reviews_path = REVIEW_DIR / "reviews.json"
    applied_path = outputs / "web_reviews_applied.json"
    if not reviews_path.exists():
        print(f"\nReview website: {reviews_path} not found, nothing to update.")
        return

    content = json.loads(reviews_path.read_text(encoding="utf-8"))
    reviews = content.get("reviews", {})
    renamed, unsure = {}, 0
    for key, record in reviews.items():
        variable = clean(record.get("variable"))
        message = clean(record.get("message"))
        form = clean(record.get("form"))
        if not variable or not is_scid(variable, form):
            continue
        new_message = flag_categories.reword(variable, message)
        if new_message == message:
            continue
        parts = (clean(record.get("network")).upper(),
                 clean(record.get("participant")),
                 clean(record.get("timepoint")), form)
        # Only rename when the saved details really rebuild this ID.
        if flag_key(*parts, f"{variable} : {message}") != key:
            unsure += 1
            continue
        renamed[key] = (flag_key(*parts, f"{variable} : {new_message}"),
                        new_message)

    print(f"\nReview website: {len(reviews):,} saved flags, "
          f"{len(renamed):,} SCID flags get the new wording")
    if unsure:
        print(f"   {unsure:,} SCID records skipped: their saved details do not "
              "rebuild their ID, so they are left exactly as they are")
    if not apply or not renamed:
        return

    print(f"   backup: {backup(reviews_path).name}")
    new_reviews = {}
    for key, record in reviews.items():
        if key in renamed:
            new_key, new_message = renamed[key]
            record = dict(record, message=new_message)
            new_reviews[new_key] = record
        else:
            new_reviews[key] = record
    content["reviews"] = new_reviews
    write_json_safely(reviews_path, content)
    print("   reviews.json saved")

    if applied_path.exists():
        applied = json.loads(applied_path.read_text(encoding="utf-8"))
        print(f"   backup: {backup(applied_path).name}")
        applied = {renamed.get(k, (k,))[0]: v for k, v in applied.items()}
        write_json_safely(applied_path, applied)
        print("   web_reviews_applied.json saved")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--apply", action="store_true",
                        help="really change the files (default: only report)")
    args = parser.parse_args()

    config = json.loads((MAIN_DIR.parent / "config.json").read_text())
    output_path = config["paths"]["output_path"]
    if config.get("testing_enabled") == "True":
        output_path += "testing/"
    outputs = Path(output_path) / "combined_outputs"

    print("MODE:", "APPLY (files will be changed)" if args.apply
          else "CHECK ONLY (nothing is changed)")
    print("Wording file:", flag_categories.CATEGORY_FILE)
    print("Flag records:", outputs)
    print("Review files:", REVIEW_DIR)

    if args.apply and server_running():
        sys.exit(f"\nThe review server is running (port {REVIEW_PORT}). "
                 "Stop it first, then run this again.")

    update_flag_records(outputs, args.apply)
    update_reviews(outputs, args.apply)
    print("\nDone." if args.apply else
          "\nNothing was changed. Run with --apply (review server stopped) to update.")


if __name__ == "__main__":
    main()