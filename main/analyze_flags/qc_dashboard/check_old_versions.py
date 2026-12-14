"""Can we still get old PRONET tracker versions from Dropbox?

Run from main/:
    python -m analyze_flags.qc_dashboard.check_old_versions

Lists the versions Dropbox has, then tries to download the last version
of a few days and counts its open flags the same way the dashboard does.
Changes nothing in Dropbox. Prints counts only (no participant IDs).
"""
import collections
from datetime import date

from analyze_flags.qc_dashboard import flag_distribution_dashboard as dashboard
from analyze_flags.qc_dashboard import qc_flag_trends_tab as trends
from analyze_flags.qc_dashboard.run_qc_portal import DROPBOX_PATHS

DAYS_TO_TRY = ["2026-11-10", "2026-11-20", "2026-11-25", "2026-11-30", "2026-12-01"]

token = trends.token_from_env()
path = DROPBOX_PATHS["PRONET"]
versions = trends.revisions(token, path)

last_of_day = {}
for stamp, rev in versions:
    last_of_day[stamp.astimezone(trends.LOCAL_TZ).date().isoformat()] = rev
print("Days with a version:", len(last_of_day),
      "| first:", min(last_of_day), "| last:", max(last_of_day))

for day in DAYS_TO_TRY:
    rev = last_of_day.get(day)
    if not rev:
        print(f"{day}: no version listed for this day")
        continue
    try:
        data = trends.download(token, rev, path=path)
        counts, _labels = trends.snapshot(data, dashboard)
        print(f"{day}: downloaded {len(data):,} bytes -> {sum(counts.values()):,} open flags")
    except Exception as exc:
        print(f"{day}: could not download ({str(exc)[:150]})")