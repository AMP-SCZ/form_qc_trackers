"""One-command FormQC Analytics Portal generator with Participant QC Review tab.

Run using your normal path:
    python analyze_flags/run_qc_portal.py

SECURITY: Output now contains participant-level QC messages. Keep access restricted.
"""

import collections
import json
import sys
import tempfile
from pathlib import Path
from datetime import datetime, timedelta, timezone


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyze_flags.qc_dashboard import flag_distribution_dashboard as original
from analyze_flags.qc_dashboard import qc_flag_trends_tab as trends
from analyze_flags.qc_dashboard import qc_portal
from analyze_flags.qc_dashboard import participant_qc_tab
from analyze_flags.qc_dashboard import recruitment   # NEW: recruited participants
from analyze_flags.qc_dashboard import additional_forms_tab
from analyze_flags.qc_dashboard import calculated_fields_tab

DROPBOX_PATHS = {
    "PRONET": (
        "/Automated Form QC Trackers/"
        "refactoring_tests/PRONET/combined/"
        "PRONET_Output_V2.xlsx"
    ),
    "PRESCIENT": (
        "/Automated Form QC Trackers/"
        "refactoring_tests/PRESCIENT/combined/"
        "PRESCIENT_Output_V2.xlsx"
    ),
}

OUTPUT = str(Path(__file__).resolve().parent / "formqc_portal.html")

# Immigration and Floating Form Gaps on the overview are now read from the
# "Additional QC Checks" tab of each tracker, so no CSV files are needed.
# (A CSV can still be given here with "--immigration-flags PATH" /
# "--gap-flags PATH"; it is only used if no tracker has that tab.)
ADDITIONAL_CHECK_ARGS = []


# Where each network's flag history comes from:
#   "pipeline" - rebuilt from the QC pipeline's own record of every flag
#                (combined_qc_flags.parquet: when each flag was detected and
#                resolved). Full history, does not depend on old Dropbox copies.
#   "dropbox"  - old versions of the tracker downloaded from Dropbox.
# Both use "dropbox" (the real tracker of each day). If fewer than 5 days
# can be downloaded, the history is rebuilt from the pipeline instead.
HISTORY_SOURCE = {"PRONET": "dropbox", "PRESCIENT": "dropbox"}
HISTORY_DAYS = 30
# True: the trend chart counts all forms, including the Additional Forms
# (as the dashboard did until November). The tiles still leave them out,
# so today's point is the tile plus today's Additional Forms flags.
TREND_INCLUDE_ADDITIONAL = True


def _pipeline_flags_path():
    """combined_qc_flags.parquet of the pipeline run the trackers came from."""
    repo = Path(__file__).resolve().parents[3]          # .../form_qc_trackers-master
    config = json.loads((repo / "config.json").read_text())
    output = config["paths"]["output_path"]
    if config.get("testing_enabled") == "True":
        output += "testing/"
    return Path(output) / "combined_outputs" / "current_output" / "combined_qc_flags.parquet"


def _dates(value):
    """'2026-09-29 | 2026-11-11' -> sorted list of 'YYYY-MM-DD' strings."""
    return sorted(part.strip()[:10] for part in str(value or "").split("|")
                  if part.strip()[:4].isdigit())


def history_from_pipeline(network, issues, days=HISTORY_DAYS):
    """One snapshot per day for the last `days` days (plus the day before),
    rebuilt from the pipeline's flag record.

    A flag counts as outstanding on a day if its latest event up to that day
    is a detection (not a resolution). Same rules as the tracker view:
    Main Report flags only (not Date Report), Additional Forms left out, and
    flags that are manually resolved now are left out (the record does not
    say when they were resolved).
    """
    import pandas as pd

    try:
        frame = pd.read_parquet(_pipeline_flags_path())
    except Exception as exc:
        issues.append(f"{network}: could not read the pipeline flag record ({exc})")
        return []

    frame = frame[frame["network"].astype(str).str.upper() == network].copy()
    reports = frame["reports"].fillna("").astype(str).map(lambda r: r.split(" | "))
    frame = frame[reports.map(lambda r: "Main Report" in r and "Date Report" not in r)]
    manual = frame.get("manually_resolved", pd.Series("", index=frame.index))
    frame = frame[manual.fillna("").astype(str).str.strip() == ""]

    flags = []          # (key, detected dates, resolved dates)
    labels = {}
    for row in frame.itertuples(index=False):
        form = original.normalize_form_name(str(row.displayed_form))
        if form in original.ADDITIONAL_FORM_KEYS and not TREND_INCLUDE_ADDITIONAL:
            continue
        labels[form] = original.pretty_form_label(str(row.displayed_form))
        detected, resolved = _dates(row.dates_detected), _dates(row.dates_resolved)
        if not detected:
            continue
        for variable, _message, template in original.explode_specific_flags(
                str(row.error_message)):
            key = (str(row.subject).strip(), str(row.displayed_timepoint).strip(),
                   form, str(variable).strip(), template)
            flags.append((key, detected, resolved))

    local = trends.LOCAL_TZ
    now = datetime.now(timezone.utc)
    today = now.astimezone(local).date()
    records = []
    for back in range(days, -1, -1):
        day = today - timedelta(days=back)
        day_text = day.isoformat()
        counts = collections.Counter()
        for key, detected, resolved in flags:
            last_detected = max((d for d in detected if d <= day_text), default=None)
            if last_detected is None:
                continue
            last_resolved = max((r for r in resolved if r <= day_text), default=None)
            if last_resolved is None or last_detected > last_resolved:
                counts[key] += 1
        stamp = min(datetime(day.year, day.month, day.day, 23, 0, tzinfo=local)
                    .astimezone(timezone.utc), now)
        records.append((stamp, counts, dict(labels)))
    return records


# Each tracker version, once read, is kept here (one small file per
# version), so later builds only download the days they don't have yet.
# Versions never change, so a kept copy is always right. Contains
# participant-level flags: this folder stays on the server.
HISTORY_CACHE = Path(__file__).resolve().parent / ".history_cache"
HISTORY_CACHE_KEEP_DAYS = 60
# One line per day and network with the open-flag count (no participant
# IDs), kept forever so the real daily numbers are never lost.
DAILY_COUNTS_LOG = Path(__file__).resolve().parent / "daily_open_flags.csv"
DOWNLOAD_THREADS = 4


def _cached_snapshot(token, network, revision, path):
    """(flags, labels) of one version: from the cache, else downloaded."""
    import pickle

    folder = HISTORY_CACHE / network
    # "+aqc+conv": the Additional QC Checks and Conversion Report tabs are
    # counted too (older kept copies without them are not reused)
    mode = ("all" if TREND_INCLUDE_ADDITIONAL else "main") + "+aqc+conv"
    file = folder / f"{revision}.{mode}.pkl"
    if file.exists():
        try:
            with open(file, "rb") as handle:
                return pickle.load(handle)
        except Exception:
            pass                                # unreadable copy: fetch again
    file_bytes = trends.download(token, revision, path=path)
    result = trends.snapshot(file_bytes, original, main_only=True, open_only=True,
                             include_additional=TREND_INCLUDE_ADDITIONAL)
    folder.mkdir(parents=True, exist_ok=True)
    HISTORY_CACHE.chmod(0o700)
    tmp = file.with_suffix(".tmp")
    with open(tmp, "wb") as handle:
        pickle.dump(result, handle)
    tmp.replace(file)
    return result


def _prune_cache(network):
    folder = HISTORY_CACHE / network
    if not folder.exists():
        return
    limit = datetime.now().timestamp() - HISTORY_CACHE_KEEP_DAYS * 86400
    for file in folder.glob("*.pkl"):
        if file.stat().st_mtime < limit:
            file.unlink(missing_ok=True)


def _log_daily_counts(network, records):
    """Add/refresh this network's daily open-flag counts in the CSV."""
    import csv

    rows = {}
    if DAILY_COUNTS_LOG.exists():
        with open(DAILY_COUNTS_LOG, newline="") as handle:
            for row in csv.DictReader(handle):
                rows[(row["date"], row["network"])] = row
    for stamp, flags, _labels in records:
        day = stamp.astimezone(trends.LOCAL_TZ).date().isoformat()
        rows[(day, network)] = {"date": day, "network": network,
                                "open_flags": sum(flags.values()),
                                "tracker_saved_at": stamp.astimezone(
                                    trends.LOCAL_TZ).strftime("%Y-%m-%d %H:%M")}
    with open(DAILY_COUNTS_LOG, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "date", "network", "open_flags", "tracker_saved_at"])
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])


def load_history(token, network, path, issues):
    """Download one tracker version per day: the LAST version of each day.

    Days are calendar days in Boston time (America/New_York), so an
    evening run counts for that day. Covers the last 30 days, plus the
    last version from before that, so the first day in the chart has
    something to compare with.

    If Dropbox will not send a day's last version, that day's earlier
    versions are tried (newest first, up to 4), so a day is only missing
    when none of its versions can be downloaded.

    Fast: versions already read on an earlier build come from
    .history_cache, and up to DOWNLOAD_THREADS days download at once.
    """
    from concurrent.futures import ThreadPoolExecutor

    local = trends.LOCAL_TZ
    tries_per_day = 4

    versions = trends.revisions(token, path)
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=30)
    by_day = {}        # day -> [versions of that day, oldest first]
    before = []        # versions before the 30 days, oldest first

    for stamp, revision in sorted(versions, key=lambda item: item[0]):
        if stamp > now:
            continue
        if stamp <= cutoff:
            before.append((stamp, revision))
        else:
            by_day.setdefault(
                stamp.astimezone(local).date(), []).append((stamp, revision))

    # Candidates per chart point, newest first.
    points = []
    if before:
        points.append(("before the 30 days", before[::-1][:tries_per_day]))
    for day in sorted(by_day):
        points.append((f"{day:%b %d}", by_day[day][::-1][:tries_per_day]))

    def one_day(point):
        label, candidates = point
        last_error = None
        for stamp, revision in candidates:
            try:
                flags, labels = _cached_snapshot(token, network, revision, path)
                return label, (stamp, flags, labels), None
            except Exception as exc:
                last_error = exc
                print(f"  {network}: could not use the version from "
                      f"{stamp:%Y-%m-%d %H:%M} UTC ({exc})", flush=True)
        return label, None, last_error

    records, failed = [], []
    with ThreadPoolExecutor(max_workers=DOWNLOAD_THREADS) as pool:
        for done, (label, record, error) in enumerate(pool.map(one_day, points), 1):
            if record:
                records.append(record)
                print(f"  {network}: {label} ok ({done}/{len(points)})", flush=True)
            else:
                failed.append((label, error))

    _prune_cache(network)
    try:
        _log_daily_counts(network, records)
    except OSError as exc:
        issues.append(f"{network}: could not update {DAILY_COUNTS_LOG.name} ({exc})")

    # One short note on the page instead of one line per failed version.
    if failed:
        days = ", ".join(label for label, _ in failed[:10])
        more = f" and {len(failed) - 10} more" if len(failed) > 10 else ""
        issues.append(
            f"{network}: {len(failed)} of {len(points)} days could not be "
            f"loaded from Dropbox ({days}{more}); those days are missing "
            f"from the history. Last error: {failed[-1][1]}")
    return sorted(records, key=lambda item: item[0])


def main():
    issues = []
    token = trends.token_from_env()
    history = {}

    # NEW: recruited participants from the forms database (read-only).
    # None if the database cannot be reached; the portal is then built
    # as usual, without the "Recruited participants only" checkbox.
    recruited = recruitment.recruited_subjects()

    # Study status per participant (Active = month 24 Expected, otherwise
    # Inactive), from forms_derived.participant_visit_status (read-only).
    # None if unavailable; the portal is then built without badges/filter.
    statuses = recruitment.study_statuses()

    with tempfile.TemporaryDirectory(prefix="formqc_portal_") as temporary_directory:
        current = {}
        for network, dropbox_path in DROPBOX_PATHS.items():
            print(f"Loading {network} from {dropbox_path}", flush=True)
            metadata = trends.post(token, "get_metadata", {"path": dropbox_path})
            local_path = Path(temporary_directory) / f"{network}_Output_V2.xlsx"
            local_path.write_bytes(trends.download(token, metadata["rev"]))
            current[network] = str(local_path)
            if HISTORY_SOURCE.get(network) == "pipeline":
                history[network] = history_from_pipeline(network, issues)
                if not history[network]:      # fall back to Dropbox
                    history[network] = load_history(token, network, dropbox_path, issues)
            else:
                history[network] = load_history(token, network, dropbox_path, issues)
                if len(history[network]) < 5:   # Dropbox failed: rebuild instead
                    rebuilt = history_from_pipeline(network, issues)
                    if rebuilt:
                        issues.append(f"{network}: history rebuilt from the "
                                      "pipeline record (Dropbox versions unavailable).")
                        history[network] = rebuilt
            print(f"  {len(history[network])} historical snapshots", flush=True)

        # NEW: recruited-only version of the overview charts (made with
        # the same dashboard code, before render_html is wrapped below).
        recruited_page = recruitment.safe_recruited_overview(
            original, current, recruited, temporary_directory,
            ADDITIONAL_CHECK_ARGS)

        original_render = original.render_html

        def render_portal(*args, **kwargs):
            original_html = original_render(*args, **kwargs)
            # Overview page: both versions + "Recruited participants only" checkbox
            original_html = recruitment.safe_add_recruited_toggle(
                original_html, recruited_page)
            portal_html = qc_portal.build_portal(original_html, history, trends, issues)
            # Participant QC Review tab, with the Recruited checkbox and
            # the Active/Inactive badges and dropdown
            portal_html = participant_qc_tab.add_tab(
                portal_html, current, original, recruited, statuses)
            # Additional Forms tab
            portal_html = additional_forms_tab.add_tab(portal_html, current, original)
            # Calculated Fields tab (not counted in the main numbers)
            return calculated_fields_tab.safe_add_tab(
                portal_html, current, recruited, issues)


                
        original.render_html = render_portal
        try:
            result = original.main([
                "--pronet", current["PRONET"],
                "--prescient", current["PRESCIENT"],
                *ADDITIONAL_CHECK_ARGS,
                "--open-only",
                "--out", OUTPUT,
                "--title", "FormQC Analytics Portal",
            ])
            return result
        finally:
            original.render_html = original_render


if __name__ == "__main__":
    raise SystemExit(main())