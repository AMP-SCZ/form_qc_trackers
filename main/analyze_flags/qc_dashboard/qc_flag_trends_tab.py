"""Dropbox revision history tab for the existing QC dashboard.

Credentials:
  DROPBOX_ACCESS_TOKEN

Or:
  DROPBOX_REFRESH_TOKEN
  DROPBOX_APP_KEY
  DROPBOX_APP_SECRET

Only aggregate results are written to the HTML dashboard.
"""

import collections
import datetime as dt
import html
import json
import os
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
import dropbox

PROJECT_ROOT = "/data/predict1/formqc"

# Days in the history chart are calendar days in Boston time.
from zoneinfo import ZoneInfo
LOCAL_TZ = ZoneInfo("America/New_York")

def esc(value):
    return html.escape(str(value), quote=True)


def token_from_env():
    config_path = os.path.join(
        PROJECT_ROOT,
        "dependencies",
        "dropbox_credentials.json"
    )

    with open(config_path, "r") as f:
        creds = json.load(f)

    body = urllib.parse.urlencode({
        "grant_type": "refresh_token",
        "refresh_token": creds["refresh_token"],
        "client_id": creds["app_key"],
        "client_secret": creds["app_secret"],
    }).encode()

    request = urllib.request.Request(
        "https://api.dropbox.com/oauth2/token",
        body,
    )

    with urllib.request.urlopen(request, timeout=45) as response:
        return json.load(response)["access_token"]


def post(token, endpoint, payload):
    request = urllib.request.Request(
        "https://api.dropboxapi.com/2/files/" + endpoint,
        json.dumps(payload).encode(),
        {
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)




def revisions(token, path):
    """
    Retrieve all available Dropbox revisions of one file.

    Dropbox can list versions two ways:
      "id"   - versions of this file (what the Dropbox website shows)
      "path" - versions of whatever file is at this path now
    If the file was ever replaced at that path, "path" mode can see
    only the newest one. So both are asked and combined; each version
    is counted once.

    Returns:
        List of (UTC timestamp, revision ID), oldest first.
    """
    from datetime import datetime, timezone

    entries_by_rev = {}

    for mode in ("id", "path"):
        before_rev = None
        found = 0

        for _page in range(100):          # safety stop: 10,000 versions
            payload = {
                "path": path,
                "limit": 100,
                "mode": {".tag": mode},
            }
            if before_rev is not None:
                payload["before_rev"] = before_rev

            try:
                # post() already adds /2/files/ to the URL
                response = post(token, "list_revisions", payload)
            except Exception as exc:
                # A 409 here just means Dropbox will not page further back
                # in this mode; what was already received is kept.
                if "409" not in str(exc):
                    print(f"  list_revisions ({mode} mode) stopped: {exc}")
                break

            entries = response.get("entries", [])
            new = [
                entry for entry in entries
                if entry.get("rev") and entry["rev"] not in entries_by_rev
            ]
            for entry in new:
                entries_by_rev[entry["rev"]] = entry
            found += len(entries)

            # Stop when Dropbox has nothing older to give.
            if not entries or not response.get("has_more", False):
                break
            next_rev = entries[-1]["rev"]
            if next_rev == before_rev:
                break
            before_rev = next_rev

        print(f"  list_revisions ({mode} mode): {found} versions")

    # Also include the current workbook itself.
    try:
        current = post(token, "get_metadata", {"path": path})
        if current.get("rev"):
            entries_by_rev.setdefault(current["rev"], current)
    except Exception as exc:
        print(f"  get_metadata stopped: {exc}")

    result = []
    for rev, entry in entries_by_rev.items():
        modified = entry.get("server_modified")
        if not modified:
            continue
        stamp = datetime.fromisoformat(
            modified.replace("Z", "+00:00")
        ).astimezone(timezone.utc)
        result.append((stamp, rev))

    result.sort(key=lambda item: item[0])

    available_dates = sorted(set(stamp.date() for stamp, _ in result))
    print(f"\nDropbox file: {path}")
    print(f"Total revisions retrieved: {len(result)}")
    print(f"Unique dates: {len(available_dates)}")
    if available_dates:
        print(f"From {available_dates[0]} to {available_dates[-1]}\n")

    return result




def snapshot(file_bytes, dashboard, main_only=True, open_only=True,
             include_additional=False):
    """
    Read one historical Excel revision.

    Each flag is identified by:
      Participant
      Timepoint
      Form
      Variable
      Canonical flag type

    Counter preserves duplicate occurrences.
    """

    with tempfile.NamedTemporaryFile(
        suffix=".xlsx",
        delete=False,
    ) as tmp:
        tmp.write(file_bytes)
        path = tmp.name

    try:
        result = collections.Counter()
        labels = {}
        seen = False

        for sheet, frame in dashboard.read_tables(path):

            if main_only and not dashboard.is_main_report_sheet(sheet):
                continue

            form_col = dashboard.first_present(
                frame.columns,
                dashboard.FORM_COLUMNS,
            )

            flags_col = dashboard.first_present(
                frame.columns,
                dashboard.FLAGS_COLUMNS,
            )

            if not form_col or not flags_col:
                continue

            seen = True

            if open_only:
                frame = frame[~dashboard.resolved_mask(frame)]

            person_col = dashboard.first_present(
                frame.columns,
                (
                    "Participant",
                    "participant",
                    "record_id",
                    "subject_id",
                ),
            )

            visit_col = dashboard.first_present(
                frame.columns,
                (
                    "Timepoint",
                    "timepoint",
                    "redcap_event_name",
                    "visit",
                ),
            )

            if not person_col or not visit_col:
                raise ValueError(
                    "Participant or Timepoint column missing; "
                    "cannot match individual flags"
                )

            for _, row in frame.iterrows():

                form = dashboard.normalize_form_name(
                    str(row[form_col])
                )
                if (not include_additional
                        and form in dashboard.ADDITIONAL_FORM_KEYS):
                    continue
                
                labels[form] = dashboard.pretty_form_label(
                    str(row[form_col])
                )

                for variable, message, template in (
                    dashboard.explode_specific_flags(
                        str(row[flags_col])
                    )
                ):
                    key = (
                        str(row[person_col]).strip(),
                        str(row[visit_col]).strip(),
                        form,
                        variable.strip(),
                        template,
                    )

                    result[key] += 1

        if not seen:
            raise ValueError(
                "No usable Main Report sheet in revision"
            )

        return result, labels

    finally:
        Path(path).unlink(missing_ok=True)


def comparison(before, after):
    """
    Compare two snapshots by individual flag identity.

    Returns:
      new count
      disappeared count
      new flag Counter
      disappeared flag Counter
    """

    added = after - before
    removed = before - after

    return (
        sum(added.values()),
        sum(removed.values()),
        added,
        removed,
    )


def svg_chart(points, network):
    """
    Interactive SVG line graph.

    Hover over each observation to display:
      New flags
      Disappeared flags
      Total outstanding
    """

    if not points:
        return (
            '<p>No revision observations for this period.</p>'
        )

    w = 880
    h = 260
    left = 58
    right = 18
    top = 17
    bottom = 38

    min_time = points[0]["time"]
    max_time = points[-1]["time"]

    span = max(
        (max_time - min_time).total_seconds(),
        1,
    )

    ceiling = max(
        1,
        max(p["total"] for p in points),
    ) * 1.12

    def xy(p):
        x = (
            left
            + (p["time"] - min_time).total_seconds()
            / span
            * (w - left - right)
        )

        y = (
            top
            + (1 - p["total"] / ceiling)
            * (h - top - bottom)
        )

        return x, y

    color = (
        "#2a78d6"
        if network == "PRONET"
        else "#eb6834"
    )

    lines = []

    for i in range(5):
        y = top + (h - top - bottom) * i / 4

        lines.append(
            f'<line x1="{left}" x2="{w-right}" '
            f'y1="{y:.1f}" y2="{y:.1f}" '
            'stroke="currentColor" opacity=".12"/>'
        )

        lines.append(
            f'<text x="{left-8}" y="{y+4:.1f}" '
            'text-anchor="end" fill="currentColor" '
            'opacity=".7" font-size="11">'
            f'{round(ceiling*(1-i/4)):,}'
            '</text>'
        )

    coords = " ".join(
        f'{xy(p)[0]:.1f},{xy(p)[1]:.1f}'
        for p in points
    )

    circles = []

    for p in points:
        x, y = xy(p)

        tip = (
            f'{p["time"]:%b %d, %Y %H:%M UTC}&#10;'
            f'New: +{p["new"]:,}&#10;'
            f'Disappeared: -{p["gone"]:,}&#10;'
            f'Total: {p["total"]:,}'
        )

        circles.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" '
            f'r="6" fill="{color}" '
            'stroke="var(--surface)" stroke-width="2">'
            f'<title>{tip}</title>'
            '</circle>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" '
        'style="width:100%;height:auto" '
        'role="img" '
        f'aria-label="{esc(network)} historical QC flags">'
        + "".join(lines)
        + f'<polyline points="{coords}" fill="none" '
          f'stroke="{color}" stroke-width="3"/>'
        + "".join(circles)
        + f'<text x="{left}" y="{h-8}" '
          'fill="currentColor" font-size="11">'
          f'{min_time:%b %d}</text>'
        + f'<text x="{w-right}" y="{h-8}" '
          'text-anchor="end" fill="currentColor" '
          f'font-size="11">{max_time:%b %d}</text>'
        + '</svg>'
    )


def form_date_heatmap(records, network):
    """
    Interactive historical QC heatmap.

    Rows (Y-axis): form names
    Columns (X-axis): Dropbox revision dates
    Cell value: outstanding QC flags

    Hover:
        Form
        Date
        New (+)
        Disappeared (-)
        Outstanding total

    Uses existing comparison() and snapshot() logic.
    """

    if not records:
        return "<p>No historical revisions available.</p>"

    records = sorted(records, key=lambda r: r[0])

    labels = {}
    forms = set()

    # Find all forms across available revisions.
    for stamp, flags, form_labels in records:
        labels.update(form_labels)

        for key in flags:
            forms.add(key[2])

    forms = sorted(
        forms,
        key=lambda f: labels.get(f, f).lower()
    )

    if not forms:
        return "<p>No forms found in historical data.</p>"

    observations = []
    previous = None

    # Calculate totals and changes for every revision.
    for stamp, flags, _ in records:

        totals = collections.Counter()
        added_counts = collections.Counter()
        removed_counts = collections.Counter()

        for key, count in flags.items():
            totals[key[2]] += count

        if previous is not None:
            _, _, added, removed = comparison(
                previous, flags
            )

            for key, count in added.items():
                added_counts[key[2]] += count

            for key, count in removed.items():
                removed_counts[key[2]] += count

        observations.append({
            "date": stamp,
            "totals": totals,
            "added": added_counts,
            "removed": removed_counts,
        })

        previous = flags

    max_count = max(
        (
            obs["totals"][form]
            for obs in observations
            for form in forms
        ),
        default=1
    )

    max_count = max(max_count, 1)

    # Darker color = more outstanding flags.
    def cell_color(count):
        ratio = count / max_count

        if count == 0:
            return "#edf2f7", "#334155"

        if ratio < 0.20:
            return "#dbeafe", "#1e3a5f"

        if ratio < 0.40:
            return "#93c5fd", "#17365b"

        if ratio < 0.60:
            return "#60a5fa", "#ffffff"

        if ratio < 0.80:
            return "#2563eb", "#ffffff"

        return "#1e3a8a", "#ffffff"

    # Dates along the X-axis.
    date_headers = []

    for obs in observations:
        # Boston time, so each column is the calendar day it belongs to.
        stamp = obs["date"].astimezone(LOCAL_TZ)

        date_headers.append(
            '<th class="qc-heatmap-date">'
            f'{stamp:%b %d}'
            '<span class="qc-date-year">'
            f'{stamp:%Y}'
            '</span>'
            '</th>'
        )

    # Create rows: one row per form.
    body_rows = []

    for form in forms:

        form_label = labels.get(form, form)
        cells = []

        for index, obs in enumerate(observations):

            stamp = obs["date"]
            total = obs["totals"][form]
            added = obs["added"][form]
            removed = obs["removed"][form]

            bg, fg = cell_color(total)

            # First revision is the baseline.
            if index == 0:
                change_note = (
                    "Baseline observation; "
                    "no previous revision in this chart."
                )
            else:
                change_note = (
                    f"New: +{added:,}\n"
                    f"Resolved: -{removed:,}"
                )

            tooltip = (
                f"Form: {form_label}\n"
                f"Date: {stamp:%Y-%m-%d %H:%M UTC}\n"
                f"{change_note}\n"
                f"Total outstanding: {total:,}"
            )

            # Native browser tooltip on hover.
            cells.append(
                '<td class="qc-heatmap-cell">'
                '<div class="qc-heatmap-box" '
                f'style="background:{bg};color:{fg}" '
                f'title="{esc(tooltip)}" '
                'tabindex="0" '
                f'aria-label="{esc(tooltip)}">'
                f'{total:,}'
                '</div>'
                '</td>'
            )

        body_rows.append(
            '<tr>'
            '<th class="qc-heatmap-form">'
            f'{esc(form_label)}'
            '</th>'
            + "".join(cells)
            + '</tr>'
        )

    styles = """
<style>
.qc-heatmap-container {
    margin-top: 18px;
    width: 100%;
}

.qc-heatmap-scroll {
    width: 100%;
    max-height: 650px;
    overflow: auto;
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-top: 14px;
}

.qc-heatmap-table {
    border-collapse: separate;
    border-spacing: 4px;
    width: max-content;
    min-width: 100%;
    margin: 0;
}

.qc-heatmap-table th,
.qc-heatmap-table td {
    border: none;
}

.qc-heatmap-form {
    position: sticky;
    left: 0;
    z-index: 2;
    background: var(--surface);
    min-width: 210px;
    max-width: 260px;
    padding: 8px 12px;
    text-align: left;
    font-size: 12px;
    white-space: normal;
    overflow-wrap: anywhere;
}

.qc-heatmap-date {
    position: sticky;
    top: 0;
    z-index: 3;
    background: var(--surface);
    text-align: center;
    min-width: 96px;
    font-size: 12px;
    padding: 8px;
    white-space: nowrap;
}

.qc-heatmap-table thead
.qc-heatmap-form {
    z-index: 4;
}

.qc-date-year {
    display: block;
    color: var(--muted);
    font-size: 10px;
}

.qc-heatmap-cell {
    padding: 0 !important;
}

.qc-heatmap-box {
    min-width: 96px;
    height: 40px;
    border-radius: 5px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 12px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    cursor: help;
    transition: outline 0.1s;
}

.qc-heatmap-box:hover,
.qc-heatmap-box:focus-visible {
    outline: 2px solid var(--ink);
    outline-offset: -2px;
}

.qc-heatmap-legend {
    display: flex;
    align-items: center;
    gap: 5px;
    flex-wrap: wrap;
    margin-top: 14px;
    color: var(--ink-2);
    font-size: 12px;
}

.qc-heatmap-legend .legend-color {
    width: 24px;
    height: 12px;
    display: inline-block;
    border-radius: 3px;
}

.trend-table-details {
    margin-top: 22px;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
}

.trend-table-details summary {
    cursor: pointer;
    font-weight: 600;
    color: var(--ink);
}

.trend-table-details[open] summary {
    margin-bottom: 12px;
}

.qc-heatmap-note {
    color: var(--ink-2);
    font-size: 12px;
    margin-top: 10px;
}
</style>
"""

    legend_colors = [
        "#edf2f7",
        "#dbeafe",
        "#93c5fd",
        "#60a5fa",
        "#2563eb",
        "#1e3a8a",
    ]

    legend = "".join(
        '<span class="legend-color" '
        f'style="background:{color}"></span>'
        for color in legend_colors
    )

    return (
        styles
        + '<div class="qc-heatmap-container">'
        + '<p class="note">'
          'Rows represent forms; columns represent '
          'Dropbox revision dates. Each cell shows '
          'the outstanding QC flag count. '
          'Hover over a cell to see new and '
          'disappeared flags.'
          '</p>'
        + '<div class="qc-heatmap-scroll">'
        + '<table class="qc-heatmap-table">'
        + '<thead><tr>'
        + '<th class="qc-heatmap-form">'
          'Form / Date'
          '</th>'
        + "".join(date_headers)
        + '</tr></thead>'
        + '<tbody>'
        + "".join(body_rows)
        + '</tbody>'
        + '</table>'
        + '</div>'
        + '<div class="qc-heatmap-legend">'
        + '<span>Fewer flags</span>'
        + legend
        + '<span>More flags</span>'
        + '</div>'
        + '<p class="qc-heatmap-note">'
          'Color intensity is based on the maximum '
          'form-level count in this chart. '
          'New and disappeared counts are computed '
          'against the preceding available revision.'
          '</p>'
        + '</div>'
    )


def period_panel(network, records, days):
    """
    Build chart and form comparison table for one selected period.
    """

    now = dt.datetime.now(dt.timezone.utc)
    cutoff = now - dt.timedelta(days=days)

    past = [
        row for row in records
        if row[0] <= cutoff
    ]

    recent = [
        row for row in records
        if cutoff < row[0] <= now
    ]

    if not past or not recent:

        available = [
            (time, flags, labels)
            for time, flags, labels in records
            if time >= cutoff
        ]

        observations = [
            {
                "time": t,
                "total": sum(c.values()),
                "new": 0,
                "gone": 0,
            }
            for t, c, _ in available
        ]

        return (
            '<p class="note">'
            'Insufficient saved Dropbox revisions for a complete '
            + str(days)
            + '-day comparison. A baseline before the start '
              'and a later revision are required.'
            '</p>'
            + form_date_heatmap(available, network)
        )

    baseline = past[-1]
    sequence = [baseline] + recent

    observations = []

    for index, (stamp, flags, _) in enumerate(sequence):

        if index == 0:
            new = 0
            gone = 0
        else:
            new, gone, _, _ = comparison(
                sequence[index - 1][1],
                flags,
            )

        observations.append({
            "time": stamp,
            "total": sum(flags.values()),
            "new": new,
            "gone": gone,
        })

    first = sequence[0][1]
    last = sequence[-1][1]

    new_count, gone_count, additions, removals = comparison(
        first,
        last,
    )

    per_form_old = collections.Counter()
    per_form_current = collections.Counter()
    per_form_new = collections.Counter()
    per_form_gone = collections.Counter()

    for key, n in first.items():
        per_form_old[key[2]] += n

    for key, n in last.items():
        per_form_current[key[2]] += n

    for key, n in additions.items():
        per_form_new[key[2]] += n

    for key, n in removals.items():
        per_form_gone[key[2]] += n

    labels = dict(sequence[0][2])
    labels.update(sequence[-1][2])

    forms = sorted(
        set(per_form_old) | set(per_form_current),
        key=lambda f: (
            -(per_form_new[f] + per_form_gone[f]),
            f,
        ),
    )

    rows = ""

    for f in forms:
        old = per_form_old[f]
        current = per_form_current[f]
        added = per_form_new[f]
        removed = per_form_gone[f]
        net = current - old

        rows += (
            '<tr>'
            f'<td>{esc(labels.get(f, f))}</td>'
            f'<td class="num">{old:,}</td>'
            f'<td class="num">+{added:,}</td>'
            f'<td class="num">−{removed:,}</td>'
            f'<td class="num">{current:,}</td>'
            f'<td class="num">{net:+,}</td>'
            '</tr>'
        )

    total_first = sum(first.values())
    total_last = sum(last.values())
    total_net = total_last - total_first

    return (
        f'<p class="note">'
        f'Compared {baseline[0]:%Y-%m-%d} to '
        f'{sequence[-1][0]:%Y-%m-%d} (UTC). '
        'Hover over a dot to see changes since '
        'the previous displayed revision.'
        '</p>'
        f'<p>'
        f'<strong>New +{new_count:,}</strong> &nbsp; '
        f'<strong>Disappeared −{gone_count:,}</strong> &nbsp; '
        f'<strong>Outstanding {total_last:,}</strong> &nbsp; '
        f'<strong>Net {total_net:+,}</strong>'
        '</p>'
        + form_date_heatmap(sequence, network)
        + '<details class="trend-table-details">'
        '<summary>Table View — Changes by Form</summary>'
        '<div class="tablewrap">'
        '<table>'
        '<thead><tr>'
        '<th>Form</th>'
        '<th class="num">Previous</th>'
        '<th class="num">New (+)</th>'
        '<th class="num">Resolved (−)</th>'
        '<th class="num">Current</th>'
        '<th class="num">Net</th>'
        '</tr></thead>'
        '<tbody>'
        + rows
        + '</tbody></table></div></details>'
    )


def trends_html(dashboard, dropbox_paths):
    """
    Build the complete Flag Trends page.
    """

    try:
        token = token_from_env()

    except Exception as exc:
        return (
            '<section class="card">'
            '<h2>Flag Trends</h2>'
            f'<p>{esc(exc)}</p>'
            '</section>'
        )

    blocks = []
    errors = []

    for network in ("PRESCIENT", "PRONET"):

        if network not in dropbox_paths:
            continue

        path = dropbox_paths[network]

        try:
            all_versions = revisions(token, path)

            now = dt.datetime.now(dt.timezone.utc)

            oldest_needed = now - dt.timedelta(days=30)
            daily_cutoff = now - dt.timedelta(days=1)

            by_day = {}
            recent_versions = []
            prior = None

            for stamp, revision in all_versions:

                if stamp < oldest_needed:
                    prior = (stamp, revision)

                elif stamp >= daily_cutoff and stamp <= now:
                    # Keep all revisions from the last 24 hours.
                    recent_versions.append((stamp, revision))

                elif stamp <= now:
                    # Use the latest revision per day for older dates.
                    by_day[stamp.date()] = (stamp, revision)

            chosen = sorted(
                ([prior] if prior else [])
                + list(by_day.values())
                + recent_versions
            )

            for stamp, revision in all_versions:

                if stamp < now - dt.timedelta(days=90):
                    prior = (stamp, revision)

                elif stamp <= now:
                    by_day[stamp.date()] = (
                        stamp,
                        revision,
                    )

            chosen = (
                ([prior] if prior else [])
                + sorted(by_day.values())
            )

            records = []

            for stamp, rev in chosen:
                try:
                    counts, labels = snapshot(
                        download(token, rev),
                        dashboard,
                    )

                    records.append((
                        stamp,
                        counts,
                        labels,
                    ))

                except Exception as exc:
                    errors.append(
                        f'{network} version {rev[:8]}: {exc}'
                    )

            if not records:
                raise RuntimeError("No readable revisions")

            panels = ""

            for days in (1, 7, 30):
                hidden = "" if days == 1 else "hidden"

                panels += (
                    f'<div class="trend-period" '
                    f'data-period="{days}" {hidden}>'
                    + period_panel(
                        network,
                        records,
                        days,
                    )
                    + '</div>'
                )

            blocks.append(
                '<section class="card">'
                f'<h2>{esc(network)}</h2>'
                f'<p class="note">'
                f'{len(records)} historical snapshots available.'
                '</p>'
                + panels
                + '</section>'
            )

        except Exception as exc:
            errors.append(f'{network}: {exc}')

    warnings = "".join(
        f'<p class="note">{esc(e)}</p>'
        for e in errors
    )

    return (
        '<section class="card">'
        '<h2>Historical QC Flag Trends</h2>'
        '<p class="note">'
        'Version-based comparison for unresolved flags '
        'in Main Report. New and disappeared flags are '
        'matched by participant, timepoint, form, '
        'variable, and canonical flag type. '
        'Disappeared does not necessarily mean '
        'manually confirmed resolved.'
        '</p>'
        '<label for="trend-period-select">'
        'Time range: '
        '</label>'
        '<select id="trend-period-select">'
        '<option value="1">Daily</option>'
        '<option value="7">1 Week</option>'
        '<option value="30">1 Month</option>'
        '</select>'
        '</section>'
        + "".join(blocks)
        + (
            f'<section class="card">{warnings}</section>'
            if warnings else ""
        )
        + """
<script>
(function() {
    var select = document.getElementById(
        'trend-period-select'
    );

    if (!select) return;

    select.addEventListener('change', function() {
        document.querySelectorAll(
            '.trend-period'
        ).forEach(function(el) {
            el.hidden = el.dataset.period !== select.value;
        });
    });
})();
</script>
"""
    )


def add_tab(original_html, second_html):
    """
    Keep all existing dashboard sections unchanged.
    Add navigation and a separate Flag Trends page.
    """

    marker = (
        '</div>\n'
        '<div id="tip" role="tooltip"></div>\n'
    )

    if original_html.count(marker) != 1:
        raise ValueError(
            "Original dashboard closing marker not found"
        )

    header = '</header>\n'

    if original_html.count(header) != 1:
        raise ValueError(
            "Dashboard header marker not found"
        )

    nav = """
<nav class="qc-tabs" aria-label="Dashboard pages">
  <button type="button" id="dist-btn" class="chosen">
    Flag Distribution
  </button>
  <button type="button" id="trend-btn">
    Flag Trends
  </button>
</nav>
<div id="distribution-page">
"""

    original_html = original_html.replace(
        header,
        header + nav,
        1,
    )

    original_html = original_html.replace(
        marker,
        '</div>\n'
        '<div id="trends-page" hidden>'
        + second_html
        + '</div>\n'
        + marker,
        1,
    )

    extras = """
<style>
[hidden] {
    display: none !important;
}

.qc-tabs {
    display: flex;
    gap: 8px;
    margin: 20px 0;
}

.qc-tabs button {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    padding: 10px 18px;
    border-radius: 9px;
    cursor: pointer;
    font: inherit;
}

.qc-tabs button.chosen {
    border-color: var(--series-1);
    font-weight: 700;
}

#trends-page .num {
    text-align: right;
    font-variant-numeric: tabular-nums;
}

#trends-page select {
    padding: 8px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    border-radius: 7px;
}

#trends-page svg circle {
    cursor: help;
}
</style>

<script>
(function() {
    var a = document.getElementById('dist-btn');
    var b = document.getElementById('trend-btn');

    var x = document.getElementById('distribution-page');
    var y = document.getElementById('trends-page');

    function switchTo(trends) {
        x.hidden = trends;
        y.hidden = !trends;

        a.classList.toggle('chosen', !trends);
        b.classList.toggle('chosen', trends);
    }

    a.addEventListener('click', function() {
        switchTo(false);
    });

    b.addEventListener('click', function() {
        switchTo(true);
    });
})();
</script>
"""

    return original_html.replace(
        '</body>',
        extras + '</body>',
        1,
    )
def download(token, rev, attempts=2, path=None, pieces_first=True):
    """
    Download a specific Dropbox workbook revision.
    Returns the workbook as bytes.

    Dropbox sometimes drops the connection before sending anything
    ("Connection broken: IncompleteRead(0 bytes read ...)"), and for some
    old PRONET versions it does so every time when the whole file is asked
    for in one go. So three ways are tried, each up to `attempts` times:
      1. a temporary download link for that version, fetched in 4 MB
         pieces; a piece that breaks is asked for again, so a dropped
         connection does not lose what was already downloaded
         (tried last instead if pieces_first=False)
      2. files/download {"path": "rev:<rev>"}            (the usual way)
      3. files/download {"path": <file path>, "rev": <rev>}
    Sizes are checked, so a half-finished download is never used.
    """
    import json as _json
    import time
    import requests

    def api(arg):
        with requests.post(
            "https://content.dropboxapi.com/2/files/download",
            headers={"Authorization": f"Bearer {token}",
                     "Dropbox-API-Arg": _json.dumps(arg)},
            stream=True, timeout=(20, 90),
        ) as response:
            response.raise_for_status()
            data = b"".join(response.iter_content(chunk_size=1 << 20))
            expected = response.headers.get("Content-Length")
        if expected and expected.isdigit() and len(data) != int(expected):
            raise IOError(f"incomplete download ({len(data):,} of "
                          f"{int(expected):,} bytes)")
        return data

    def in_pieces(_arg):
        link = post(token, "get_temporary_link", {"path": f"rev:{rev}"})["link"]
        size = int(link_metadata_size(link))
        piece = 4 << 20
        data = bytearray()
        while len(data) < size:
            end = min(len(data) + piece, size) - 1
            for tries in range(1, 6):
                try:
                    r = requests.get(link, headers={"Range": f"bytes={len(data)}-{end}"},
                                     timeout=(30, 120))
                    r.raise_for_status()
                    if not r.content:
                        raise IOError("empty piece")
                    data += r.content
                    break
                except Exception:
                    if tries == 5:
                        raise
                    time.sleep(2 * tries)
        if len(data) != size:
            raise IOError(f"incomplete download ({len(data):,} of {size:,} bytes)")
        return bytes(data)

    def link_metadata_size(link):
        # ask for the first byte; the reply says the full size
        r = requests.get(link, headers={"Range": "bytes=0-0"}, timeout=(30, 60))
        r.raise_for_status()
        total = r.headers.get("Content-Range", "").rsplit("/", 1)[-1]
        if not total.isdigit():
            raise IOError("size of the old version is unknown")
        return total

    ways = [(api, {"path": f"rev:{rev}"})]
    if path:
        ways.append((api, {"path": path, "rev": rev}))
    # The piece-by-piece way works for the big old PRONET versions, while
    # the other two can hang for minutes first, so it is tried first.
    if pieces_first:
        ways.insert(0, (in_pieces, None))
    else:
        ways.append((in_pieces, None))

    last_error = None
    for fetch, arg in ways:
        for attempt in range(1, attempts + 1):
            try:
                data = fetch(arg)
                if not data:
                    raise IOError("empty download")
                return data
            except Exception as exc:      # try again / the next way
                last_error = exc
                if attempt < attempts:
                    time.sleep(3 * attempt)
    raise last_error