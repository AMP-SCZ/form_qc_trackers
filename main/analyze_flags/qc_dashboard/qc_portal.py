"""Presentation components for the three-page FormQC HTML portal."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import html


def e(value):
    return html.escape(str(value), quote=True)


def prepare_window(records, days):
    """Return baseline and snapshots within the selected time window."""
    if not records:
        return [], False

    records = sorted(records, key=lambda x: x[0])
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    before = [r for r in records if r[0] <= cutoff]
    recent = [r for r in records if r[0] > cutoff]

    window = ([before[-1]] if before else []) + recent

    return window, bool(before and recent)


def totals_by_form(flags):
    result = Counter()

    for key, number in flags.items():
        result[key[2]] += number

    return result


def network_panel(network, records, trends):
    """Network-specific heatmaps and expandable comparison tables."""

    # Keep only the latest Dropbox revision for each UTC date.
    # Applies to both ProNET and PRESCIENT heatmaps.
    latest_by_date = {}

    for stamp, flags, labels in sorted(records, key=lambda r: r[0]):
        latest_by_date[stamp.date()] = (stamp, flags, labels)

    records = sorted(
        latest_by_date.values(),
        key=lambda r: r[0]
    )
    contents = []

    for days, label in (
        (1, "Daily"),
        (7, "1 Week"),
        (30, "1 Month"),
    ):
        window, complete = prepare_window(records, days)

        shown = window or [
            r for r in records
            if r[0] >= (
                datetime.now(timezone.utc)
                - timedelta(days=days)
            )
        ]

        if not shown and records:
            shown = [records[-1]]

        if not shown:
            inner = (
                '<p class="note">'
                'No historical revisions could be loaded.'
                '</p>'
            )

        else:
            # Reuse your existing flag heatmap.
            inner = trends.form_date_heatmap(shown, network)

            if complete:
                previous, current = shown[0], shown[-1]

                new, resolved, added, removed = trends.comparison(
                    previous[1],
                    current[1],
                )

                old_counts = totals_by_form(previous[1])
                current_counts = totals_by_form(current[1])
                new_counts = totals_by_form(added)
                resolved_counts = totals_by_form(removed)

                names = dict(previous[2])
                names.update(current[2])

                forms = sorted(
                    set(old_counts) | set(current_counts),
                    key=lambda key: (
                        -current_counts[key],
                        names.get(key, key).lower(),
                    ),
                )

                rows = ""

                for form in forms:
                    old = old_counts[form]
                    current_total = current_counts[form]

                    rows += (
                        "<tr>"
                        f"<td>{e(names.get(form, form))}</td>"
                        f'<td class="num">{old:,}</td>'
                        f'<td class="num">+{new_counts[form]:,}</td>'
                        f'<td class="num">−{resolved_counts[form]:,}</td>'
                        f'<td class="num">{current_total:,}</td>'
                        f'<td class="num">{current_total-old:+,}</td>'
                        "</tr>"
                    )

                inner += (
                    '<p class="note">'
                    f'Comparison: {previous[0]:%Y-%m-%d %H:%M} '
                    f'to {current[0]:%Y-%m-%d %H:%M} UTC'
                    f' · New +{new:,}'
                    f' · Resolved* −{resolved:,}'
                    f' · Current {sum(current[1].values()):,}'
                    '</p>'
                    '<details class="portal-table">'
                    '<summary>Table View — Changes by Form</summary>'
                    '<div class="tablewrap">'
                    '<table>'
                    '<thead><tr>'
                    '<th>Form</th>'
                    '<th>Previous</th>'
                    '<th>New (+)</th>'
                    '<th>Resolved* (−)</th>'
                    '<th>Current</th>'
                    '<th>Net</th>'
                    '</tr></thead>'
                    '<tbody>'
                    + rows
                    + '</tbody></table></div></details>'
                )

            else:
                inner += (
                    '<p class="note">'
                    f'A complete {label} comparison is unavailable. '
                    'A baseline at or before the window start '
                    'and a later revision are required.'
                    '</p>'
                )

        contents.append(
            f'<div class="portal-period" data-days="{days}" '
            + ("" if days == 7 else "hidden")
            + ">"
            + inner
            + "</div>"
        )

    updated = (
        f"{records[-1][0]:%Y-%m-%d %H:%M UTC}"
        if records
        else "Unavailable"
    )

    return (
        '<section class="card">'
        f'<h2>{e(network)} — Form-level Flag History</h2>'
        '<p class="note">'
        f'Last available Dropbox revision: {e(updated)}'
        '</p>'
        '<label>Time range: '
        '<select class="portal-period-select">'
        '<option value="1">Daily</option>'
        '<option value="7" selected>1 Week</option>'
        '<option value="30">1 Month</option>'
        '</select>'
        '</label>'
        + "".join(contents)
        + '<p class="note">'
        '*Resolved means previously detected but absent '
        'from a later revision. It does not necessarily '
        'mean manually confirmed resolution.'
        '</p>'
        '</section>'
    )



def overview_chart(data):
    """
    Overview QC trend chart.

    Both:
        PRONET outstanding
        PRESCIENT outstanding

    Individual network:
        Outstanding
        New
        Resolved

    Y-axis labels use 1,000-flag intervals.
    """

    import math

    WIDTH = 950
    HEIGHT = 520

    LEFT = 76
    RIGHT = 25
    TOP = 25
    BOTTOM = 65

    COLORS = {
        "PRONET": "#2a78d6",
        "PRESCIENT": "#eb6834",
        "Outstanding": "#67a7e8",
        "New": "#2458b8",
        "Resolved": "#e45757",
    }

    def get_network_points(network):
        records = sorted(
            data.get(network, []),
            key=lambda record: record[0],
        )

        result = []
        previous_flags = None

        for stamp, flags, _ in records:
            outstanding = sum(flags.values())

            if previous_flags is None:
                new = None
                resolved = None
            else:
                # Match individual flag identities.
                added = flags - previous_flags
                removed = previous_flags - flags

                new = sum(added.values())
                resolved = sum(removed.values())

            result.append({
                "date": stamp,
                "outstanding": outstanding,
                "new": new,
                "resolved": resolved,
            })

            previous_flags = flags

        return result

    pronet = get_network_points("PRONET")
    prescient = get_network_points("PRESCIENT")

    def metric_lookup(points):
        return {
            point["date"].timestamp(): {
                "Outstanding": point["outstanding"],
                "New": point["new"],
                "Resolved": point["resolved"],
            }
            for point in points
        }

    pronet_lookup = metric_lookup(pronet)
    prescient_lookup = metric_lookup(prescient)

    
    def draw_graph(series, chart_title, tooltip_lookup=None):
        """
        Interactive SVG graph with:
        - Zoom In / Zoom Out / Reset
        - Automatic Y-axis intervals
        - Focus on an individual metric
        - Exact flag counts on hover
        """

        import json

        chart_id = (
            "qc-chart-both"
            if " vs " in chart_title
            else "qc-chart-pronet"
            if chart_title.startswith("ProNET")
            else "qc-chart-prescient"
        )

        # Store historical observations in the HTML.
        # JavaScript uses these to redraw the graph on zoom.
        chart_data = []

        for name, color, points in series:
            series_lookup = {}

            if tooltip_lookup:
                series_lookup = tooltip_lookup.get(name, {})

            encoded_points = []

            for stamp, count in points:
                if count is None:
                    continue

                encoded_points.append({
                    "time": stamp.timestamp(),
                    "value": count,
                    "tooltip": series_lookup.get(
                        stamp.timestamp(),
                        {}
                    ),
                })

            chart_data.append({
                "name": name,
                "color": color,
                "points": encoded_points,
            })

        encoded_data = e(json.dumps(chart_data))

        options = (
            '<option value="all">All metrics</option>'
            + "".join(
                f'<option value="{index}">{e(name)}</option>'
                for index, (name, _, _) in enumerate(series)
            )
        )

        return f"""
<div class="qc-interactive-chart" id="{chart_id}"
     data-series="{encoded_data}">

    <h3>{e(chart_title)}</h3>

    <div class="qc-zoom-toolbar">
        <label>
            Focus:
            <select class="qc-chart-focus">
                {options}
            </select>
        </label>

        <button type="button" class="qc-zoom-out">
            − Zoom Out
        </button>

        <button type="button" class="qc-zoom-in">
            + Zoom In
        </button>

        <button type="button" class="qc-zoom-reset">
            Reset
        </button>

        <span class="qc-zoom-status"></span>
    </div>

    <div class="portal-svg">
        <svg class="qc-zoom-svg"
             viewBox="0 0 950 480"
             role="img"
             aria-label="{e(chart_title)}">
        </svg>
    </div>

    <div class="portal-legend">
        {"".join(
            '<span class="portal-legend-item">'
            f'<span style="color:{color}">●</span> '
            f'{e(name)}</span>'
            for name, color, _ in series
        )}
    </div>
</div>

<style>
.qc-zoom-toolbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 9px;
    margin: 16px 0;
}}

#tip .tip-line {{
    white-space: pre-line;
}}

.qc-zoom-toolbar button,
.qc-zoom-toolbar select {{
    padding: 8px 12px;
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--border);
    border-radius: 8px;
    font: inherit;
    cursor: pointer;
}}

.qc-zoom-toolbar button:hover:not(:disabled) {{
    border-color: var(--series-1);
}}

.qc-zoom-toolbar button:disabled {{
    opacity: .4;
    cursor: default;
}}

.qc-zoom-status {{
    color: var(--ink-2);
    font-size: 12px;
}}

.qc-zoom-svg {{
    width: 100%;
    height: auto;
}}

.qc-zoom-svg circle {{
    cursor: help;
}}
</style>

<script>
(function() {{
    const container = document.getElementById("{chart_id}");
    if (!container) return;

    const series = JSON.parse(container.dataset.series);
    const svg = container.querySelector(".qc-zoom-svg");
    const focus = container.querySelector(".qc-chart-focus");
    const zoomIn = container.querySelector(".qc-zoom-in");
    const zoomOut = container.querySelector(".qc-zoom-out");
    const reset = container.querySelector(".qc-zoom-reset");
    const status = container.querySelector(".qc-zoom-status");

    const NS = "http://www.w3.org/2000/svg";

    const W = 950;
    const H = 480;
    const L = 85;
    const R = 28;
    const T = 28;
    const B = 65;

    let zoom = 0;
    const MAX_ZOOM = 3;

    function element(tag, attrs, text) {{
        const node = document.createElementNS(NS, tag);

        Object.entries(attrs || {{}}).forEach(([key, value]) => {{
            node.setAttribute(key, String(value));
        }});

        if (text !== undefined) {{
            node.textContent = String(text);
        }}

        return node;
    }}

    function niceStep(value) {{
        if (value <= 0) return 1;

        const power = Math.pow(
            10,
            Math.floor(Math.log10(value))
        );

        const fraction = value / power;

        let step;

        if (fraction <= 1) step = 1;
        else if (fraction <= 2) step = 2;
        else if (fraction <= 2.5) step = 2.5;
        else if (fraction <= 5) step = 5;
        else step = 10;

        return step * power;
    }}

    function axisLabel(value, step) {{
        if (Math.abs(value) < 1000) {{
            return Number(value.toFixed(2)).toLocaleString();
        }}

        const thousands = value / 1000;

        const precision = step < 100 ? 2 : 1;

        return Number(
            thousands.toFixed(precision)
        ) + "k";
    }}

    function redraw() {{
        svg.replaceChildren();

        const selected = focus.value;

        const visible = series.filter((item, index) =>
            selected === "all" ||
            String(index) === selected
        );

        const points = visible.flatMap(item => item.points);

        if (!points.length) {{
            svg.appendChild(
                element("text", {{
                    x: W / 2,
                    y: H / 2,
                    "text-anchor": "middle",
                    fill: "currentColor"
                }}, "No historical observations available")
            );
            return;
        }}

        const values = points.map(p => p.value);
        const times = points.map(p => p.time);

        const actualMin = Math.min(...values);
        const actualMax = Math.max(...values);

        const minTime = Math.min(...times);
        const maxTime = Math.max(...times);

        const dataSpread = Math.max(
            actualMax - actualMin,
            1
        );

        let yMin;
        let yMax;

        if (zoom === 0) {{
            // Full view, starting at zero.
            yMin = 0;
            yMax = Math.max(actualMax * 1.05, 1);
        }} else {{
            // Progressively narrow the range around
            // the data currently being displayed.
            const factors = [0, 2.5, 1.5, 1.15];
            const factor = factors[zoom];

            const minimumSpread = Math.max(
                actualMax * 0.01,
                1
            );

            const spread = Math.max(
                dataSpread,
                minimumSpread
            );

            const center = (
                actualMin + actualMax
            ) / 2;

            const halfRange = (
                spread * factor
            ) / 2;

            yMin = Math.max(0, center - halfRange);
            yMax = center + halfRange;
        }}

        // Recalculate tick intervals automatically.
        const step = niceStep(
            (yMax - yMin) / 6
        );

        yMin = Math.max(
            0,
            Math.floor(yMin / step) * step
        );

        yMax = Math.ceil(yMax / step) * step;

        if (yMax <= yMin) {{
            yMax = yMin + step;
        }}

        const plotW = W - L - R;
        const plotH = H - T - B;

        const x = time => (
            minTime === maxTime
                ? L + plotW / 2
                : L + (
                    (time - minTime) /
                    (maxTime - minTime)
                ) * plotW
        );

        const y = value => (
            T + (
                1 - (value - yMin) /
                (yMax - yMin)
            ) * plotH
        );

        // Draw Y-axis gridlines and labels.
        const ticks = Math.round(
            (yMax - yMin) / step
        );

        for (let i = 0; i <= ticks; i++) {{
            const value = yMin + i * step;
            const py = y(value);

            svg.appendChild(
                element("line", {{
                    x1: L,
                    x2: W - R,
                    y1: py,
                    y2: py,
                    stroke: "currentColor",
                    opacity: 0.13
                }})
            );

            svg.appendChild(
                element("text", {{
                    x: L - 12,
                    y: py + 4,
                    "text-anchor": "end",
                    "font-size": 12,
                    fill: "currentColor"
                }}, axisLabel(value, step))
            );
        }}

        // Draw date labels.
        for (let i = 0; i <= 5; i++) {{
            const fraction = i / 5;

            const time = minTime +
                fraction * (maxTime - minTime);

            const date = new Date(time * 1000);

            svg.appendChild(
                element("text", {{
                    x: L + fraction * plotW,
                    y: H - 28,
                    "text-anchor": "middle",
                    "font-size": 11,
                    fill: "currentColor"
                }}, date.toLocaleDateString("en-US", {{
                    month: "short",
                    day: "numeric",
                    timeZone: "UTC"
                }}))
            );
        }}

        // Draw historical lines.
        visible.forEach(item => {{
            const observations = [...item.points]
                .sort((a, b) => a.time - b.time);

            if (observations.length > 1) {{
                const polyline = element("polyline", {{
                    points: observations.map(p =>
                        x(p.time).toFixed(2) + "," +
                        y(p.value).toFixed(2)
                    ).join(" "),
                    fill: "none",
                    stroke: item.color,
                    "stroke-width": 3,
                    "stroke-linecap": "round",
                    "stroke-linejoin": "round"
                }});

                svg.appendChild(polyline);
            }}

            observations.forEach(p => {{
                const circle = element("circle", {{
                    cx: x(p.time),
                    cy: y(p.value),
                    r: 5,
                    fill: item.color,
                    stroke: "var(--surface)",
                    "stroke-width": 1.5
                }});

                const date = new Date(p.time * 1000)
                    .toISOString()
                    .replace("T", " ")
                    .slice(0, 16);

                const details = p.tooltip || {{}};

                const lines = [
                    item.name,
                    "Date: " + date + " UTC"
                ];

                if (details.Outstanding !== undefined &&
                    details.Outstanding !== null) {{
                    lines.push(
                        "Outstanding: " +
                        details.Outstanding.toLocaleString()
                    );
                }}

                if (details.New !== undefined &&
                    details.New !== null) {{
                    lines.push(
                        "New: " +
                        details.New.toLocaleString()
                    );
                }}

                if (details.Resolved !== undefined &&
                    details.Resolved !== null) {{
                    lines.push(
                        "Resolved: " +
                        details.Resolved.toLocaleString()
                    );
                }}

                
                circle.setAttribute(
                    "data-tip",
                    item.name + " | " + date + " UTC"
                );

                circle.setAttribute(
                    "data-tip-line",
                    lines.slice(2).join("\\n")
                );

                circle.removeAttribute("title");

                circle.querySelectorAll("title").forEach(function(node) {{
                    node.remove();
                }});

                svg.appendChild(circle);
            }});
        }});

        status.textContent =
            (zoom === 0 ? "Full view" : "Zoom " + zoom) +
            " · Y-axis: " +
            axisLabel(yMin, step) +
            " – " +
            axisLabel(yMax, step) +
            " · Step: " +
            axisLabel(step, step);

        zoomOut.disabled = zoom === 0;
        zoomIn.disabled = zoom === MAX_ZOOM;
    }}

    zoomIn.addEventListener("click", () => {{
        if (zoom < MAX_ZOOM) {{
            zoom++;
            redraw();
        }}
    }});

    zoomOut.addEventListener("click", () => {{
        if (zoom > 0) {{
            zoom--;
            redraw();
        }}
    }});

    reset.addEventListener("click", () => {{
        zoom = 0;
        focus.value = "all";
        redraw();
    }});

    focus.addEventListener("change", () => {{
        zoom = 0;
        redraw();
    }});

    redraw();
}})();
</script>
"""


    # BOTH networks: compare outstanding totals.
    both_series = [
        (
            "PRONET outstanding",
            COLORS["PRONET"],
            [
                (p["date"], p["outstanding"])
                for p in pronet
            ],
        ),
        (
            "PRESCIENT outstanding",
            COLORS["PRESCIENT"],
            [
                (p["date"], p["outstanding"])
                for p in prescient
            ],
        ),
    ]

    def single_network_series(points):
        return [
            (
                "Outstanding",
                COLORS["Outstanding"],
                [
                    (p["date"], p["outstanding"])
                    for p in points
                ],
            ),
            (
                "New",
                COLORS["New"],
                [
                    (p["date"], p["new"])
                    for p in points
                    if p["new"] is not None
                ],
            ),
            (
                "Resolved",
                COLORS["Resolved"],
                [
                    (p["date"], p["resolved"])
                    for p in points
                    if p["resolved"] is not None
                ],
            ),
        ]

    graphs = (
        '<div class="overview-network-chart" '
        'data-network="both">'
        + draw_graph(
            both_series,
            "ProNET vs PRESCIENT — Outstanding Flags",
            {
                "PRONET outstanding": pronet_lookup,
                "PRESCIENT outstanding": prescient_lookup,
            },
        )
        + '</div>'

        '<div class="overview-network-chart" '
        'data-network="pronet" hidden>'
        + draw_graph(
            single_network_series(pronet),
            "ProNET — QC Flags Over Time",
            {
                "Outstanding": pronet_lookup,
                "New": pronet_lookup,
                "Resolved": pronet_lookup,
            },
        )
        + '</div>'

        '<div class="overview-network-chart" '
        'data-network="prescient" hidden>'
        + draw_graph(
            single_network_series(prescient),
            "PRESCIENT — QC Flags Over Time",
            {
                "Outstanding": prescient_lookup,
                "New": prescient_lookup,
                "Resolved": prescient_lookup,
            },
        )
        + '</div>'
    )

    return (
        '<section class="card" id="qc-overview-trends">'
        '<h2>QC Flags Over Time</h2>'

        '<p class="note">'
        'Outstanding, new, and resolved QC flag entries '
        'are calculated from available Dropbox revisions. '
        'Hover over points for exact counts.'
        '</p>'

        '<div style="margin:18px 0;">'
        '<label for="overview-network-select">'
        '<b>Network: </b>'
        '</label>'

        '<select id="overview-network-select" '
        'style="padding:9px 14px;'
        'border-radius:8px;'
        'border:1px solid var(--border);'
        'background:var(--surface);'
        'color:var(--ink);">'
        '<option value="both">Both Networks</option>'
        '<option value="pronet">ProNET</option>'
        '<option value="prescient">PRESCIENT</option>'
        '</select>'
        '</div>'

        + graphs

        + '<p class="note" style="margin-top:16px;">'
        '*Resolved indicates flags present in the '
        'previous available revision but absent '
        'from the next revision; it does not '
        'necessarily mean manually confirmed resolution. '
        'New and resolved counts are measured between '
        'consecutive available snapshots.'
        '</p>'

        + """
<style>
.overview-network-chart h3 {
    font-size: 15px;
    margin: 18px 0 8px;
}

.portal-legend {
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
    margin-top: 12px;
}

.portal-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
}

.overview-network-chart circle {
    cursor: help;
}

.portal-trend-empty {
    padding: 35px 10px;
    color: var(--ink-2);
}
</style>

<script>
(function() {
    const select = document.getElementById(
        "overview-network-select"
    );

    if (!select) return;

    select.addEventListener("change", function() {
        document.querySelectorAll(
            ".overview-network-chart"
        ).forEach(function(chart) {
            chart.hidden = (
                chart.dataset.network !== select.value
            );
        });
    });
})();
</script>
"""
        + '</section>'
    )



def build_portal(existing_html, data, trends, errors=()):
    """
    Insert Overview, ProNET, and PRESCIENT pages
    into the original dashboard HTML.
    """
    header_marker = "</header>\n"

    end_marker = (
        '</div>\n'
        '<div id="tip" role="tooltip"></div>\n'
    )

    if (
        existing_html.count(header_marker) != 1
        or existing_html.count(end_marker) != 1
    ):
        raise ValueError(
            "Original dashboard HTML structure changed; "
            "cannot insert portal safely."
        )

    navigation = """
<nav class="portal-nav" aria-label="Portal pages">
    <button type="button" class="active"
            data-target="portal-overview">
        Overview
    </button>
    <!-- One tab for both networks' form-level history. The extra
         legacy-data-target attribute lets later steps that look for the
         old "portal-prescient" button (to add their tab after it) still
         find this one; navigation itself uses data-target. -->
    <button type="button" data-target="portal-history"
            legacy-data-target="portal-prescient">
        Form Level History
    </button>
</nav>

<div id="portal-overview" class="portal-page">
"""

    existing_html = existing_html.replace(
        header_marker,
        header_marker + navigation,
        1,
    )

    notes = "".join(
        '<p class="note">' + e(str(message)) + '</p>'
        for message in errors
    )

    network_pages = (
        '</div>'
        '<div id="portal-history" class="portal-page" hidden>'
        '<div class="history-switch" role="tablist">'
        '<button type="button" class="active" data-network="PRONET">'
        'ProNET</button>'
        '<button type="button" data-network="PRESCIENT">'
        'PRESCIENT</button>'
        '</div>'
        '<div class="history-network" data-network="PRONET">'
        + network_panel(
            "PRONET",
            data.get("PRONET", []),
            trends,
        )
        + '</div>'
        '<div class="history-network" data-network="PRESCIENT" hidden>'
        + network_panel(
            "PRESCIENT",
            data.get("PRESCIENT", []),
            trends,
        )
        + '</div>'
        '</div>'
        + notes
    )

    existing_html = existing_html.replace(
        end_marker,
        network_pages + end_marker,
        1,
    )

    existing_html = existing_html.replace(
        '<div id="portal-overview" class="portal-page">',
        (
            '<div id="portal-overview" class="portal-page">'
            + overview_chart(data)
        ),
        1,
    )

    extra = """
<style>
[hidden] {
    display: none !important;
}

.portal-nav {
    display: flex;
    gap: 10px;
    margin: 24px 0 8px;
    flex-wrap: wrap;
}

.portal-nav button {
    font: inherit;
    cursor: pointer;
    padding: 10px 18px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    border-radius: 9px;
}

.portal-nav button.active {
    border-color: var(--series-1);
    font-weight: 700;
}

.portal-svg svg {
    width: 100%;
    height: auto;
}

.portal-legend {
    display: flex;
    gap: 18px;
    margin-top: 12px;
}

.portal-period-select {
    padding: 7px;
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--border);
    border-radius: 7px;
}

.portal-table {
    margin-top: 18px;
    padding: 13px;
    border: 1px solid var(--border);
    border-radius: 9px;
}

.portal-table summary {
    cursor: pointer;
    font-weight: 600;
}

.portal-table td.num {
    text-align: right;
}

.history-switch {
    display: flex;
    gap: 6px;
    margin: 20px 0 4px;
}

.history-switch button {
    font: inherit;
    cursor: pointer;
    padding: 8px 16px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    border-radius: 8px;
}

.history-switch button.active {
    background: var(--series-1);
    border-color: var(--series-1);
    color: #fff;
    font-weight: 600;
}
</style>

<script>
(function() {
    const buttons = document.querySelectorAll(
        '.portal-nav button'
    );

    buttons.forEach(button => {
        button.addEventListener('click', () => {
            document.querySelectorAll('.portal-page')
                .forEach(page => {
                    page.hidden = (
                        page.id !== button.dataset.target
                    );
                });

            buttons.forEach(item => {
                item.classList.toggle(
                    'active',
                    item === button
                );
            });
        });
    });

    document.querySelectorAll('.portal-period-select')
        .forEach(select => {
            select.addEventListener('change', () => {
                // Each network has its own time-range menu, so only
                // that network's periods change.
                const page = select.closest('.history-network')
                    || select.closest('.portal-page');

                page.querySelectorAll('.portal-period')
                    .forEach(element => {
                        element.hidden = (
                            element.dataset.days !== select.value
                        );
                    });
            });
        });

    // ProNET / PRESCIENT switch inside the Form Level History tab.
    document.querySelectorAll('.history-switch button')
        .forEach(button => {
            button.addEventListener('click', () => {
                const page = button.closest('.portal-page');
                page.querySelectorAll('.history-switch button')
                    .forEach(item => {
                        item.classList.toggle('active', item === button);
                    });
                page.querySelectorAll('.history-network')
                    .forEach(panel => {
                        panel.hidden = (
                            panel.dataset.network !== button.dataset.network
                        );
                    });
            });
        });
})();
</script>
"""

    return existing_html.replace(
        "</body>",
        extra + "</body>",
        1,
    )