"""
Generate CapEx & Construction Velocity visuals for Dubai Creek Harbour:
  1. eval/results/capex_dubai_map.html   (4-layer Folium satellite map)
  2. eval/results/capex_dubai_chart.png  (Dark-theme Matplotlib bar + cumulative chart)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import folium
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.storage import get_velocity_series

AREA_NAME = "Dubai Creek Harbour"
MAP_OUT = Path("eval/results/capex_dubai_map.html")
CHART_OUT = Path("eval/results/capex_dubai_chart.png")

PERIOD_COLORS = ["#38bdf8", "#a855f7", "#f59e0b", "#ef4444"]


def _period_label(row: dict) -> str:
    """Format canonical annual window label (e.g. 2018–19), handling Dec/Feb ±30d Sentinel-2 acquisition dates."""
    b_year, b_month = int(row["date_before"][:4]), int(row["date_before"][5:7])
    a_year, a_month = int(row["date_after"][:4]), int(row["date_after"][5:7])
    start_y = b_year + 1 if b_month == 12 else b_year
    end_y = a_year + 1 if a_month == 12 else a_year
    return f"{start_y}–{str(end_y)[2:]}"


def _signal_tag(row: dict) -> str:
    sig = row["momentum_signal"]
    yoy = row["yoy_velocity_pct"]
    if yoy is None or sig == "BASELINE":
        return "BASELINE"
    return f"{yoy:+.1f}% {sig}"


def render_map(series: list[dict]) -> None:
    m = folium.Map(
        location=[25.203, 55.348],
        zoom_start=13,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        zoom_control=False,
    )

    all_bounds: list[list[float]] = []
    legend_rows: list[str] = []

    for idx, row in enumerate(series):
        color = PERIOD_COLORS[idx % len(PERIOD_COLORS)]
        label = _period_label(row)
        sig_tag = _signal_tag(row)
        geojson = row.get("geojson")

        if geojson:
            layer = folium.GeoJson(
                geojson,
                name=f"{label} ({row['period_change_ha']:.1f} ha)",
                style_function=lambda _, c=color: {
                    "fillColor": c,
                    "color": c,
                    "weight": 1.3,
                    "fillOpacity": 0.42,
                },
            ).add_to(m)
            b = layer.get_bounds()
            if b and b[0] and b[1]:
                all_bounds.extend(b)

        legend_rows.append(
            f'<div><span style="display:inline-block;width:12px;height:12px;'
            f'background:{color};margin-right:8px;border-radius:2px;vertical-align:middle;"></span>'
            f'<strong>{label}</strong>: {row["period_change_ha"]:.1f} ha '
            f'<span style="color:#94a3b8;">({sig_tag})</span></div>'
        )

    if all_bounds:
        min_lat = min(pt[0] for pt in all_bounds)
        min_lon = min(pt[1] for pt in all_bounds)
        max_lat = max(pt[0] for pt in all_bounds)
        max_lon = max(pt[1] for pt in all_bounds)
        m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]], padding=(25, 25))

    total_cumul = series[-1]["cumulative_change_ha"] if series else 0.0
    legend_html = f"""
    <div style="position:fixed;bottom:20px;left:20px;z-index:9999;background:rgba(15,23,42,0.92);
         color:#f8fafc;padding:14px 18px;border-radius:10px;font-family:Inter,Arial,sans-serif;
         font-size:12px;line-height:1.85;box-shadow:0 4px 16px rgba(0,0,0,0.55);
         border:1px solid rgba(255,255,255,0.12);">
      <div style="font-weight:700;font-size:13.5px;margin-bottom:2px;">
        Palimpsest · CapEx Construction Velocity
      </div>
      <div style="color:#94a3b8;font-size:11px;margin-bottom:6px;">
        {AREA_NAME} · Cumulative: {total_cumul:.1f} ha
      </div>
      {"".join(legend_rows)}
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    MAP_OUT.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(MAP_OUT))
    print(f"Saved map to: {MAP_OUT} ({MAP_OUT.stat().st_size:,} bytes)")


def render_chart(series: list[dict]) -> None:
    bg = "#0F172A"
    panel_bg = "#111C33"
    fg = "#F8FAFC"
    muted = "#94A3B8"
    grid_color = "#1E293B"
    line_color = "#E2E8F0"

    labels = [_period_label(r) for r in series]
    period_ha = [r["period_change_ha"] for r in series]
    cumul_ha = [r["cumulative_change_ha"] for r in series]
    colors = [PERIOD_COLORS[i % len(PERIOD_COLORS)] for i in range(len(series))]
    x = list(range(len(series)))

    fig, ax1 = plt.subplots(figsize=(10.5, 6.0), dpi=200)
    fig.patch.set_facecolor(bg)
    ax1.set_facecolor(panel_bg)

    bars = ax1.bar(
        x,
        period_ha,
        width=0.52,
        color=colors,
        edgecolor="#0F172A",
        linewidth=1.2,
        zorder=3,
        label="Annual Footprint Change (ha)",
    )

    ax1.set_ylabel("Annual Change Footprint (ha)", color=fg, fontsize=11, fontweight="bold", labelpad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color=fg, fontsize=11, fontweight="bold")
    ax1.tick_params(axis="y", colors=muted, labelsize=10)
    ax1.grid(axis="y", color=grid_color, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["left"].set_color(grid_color)
    ax1.spines["bottom"].set_color(grid_color)
    ax1.spines["right"].set_visible(False)

    max_bar = max(period_ha) if period_ha else 10.0
    ax1.set_ylim(0, max_bar * 1.52)

    # Bar labels: hectares + YoY momentum signal
    sig_colors = {
        "BASELINE": "#38bdf8",
        "ACCELERATING": "#34d399",
        "DECELERATING": "#f87171",
        "STEADY": "#cbd5e1",
    }
    for bar, row in zip(bars, series):
        val = bar.get_height()
        sig = row["momentum_signal"]
        tag = _signal_tag(row)
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max_bar * 0.03,
            f"{val:.1f} ha",
            ha="center",
            va="bottom",
            color=fg,
            fontsize=10.5,
            fontweight="bold",
            zorder=5,
        )
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max_bar * 0.115,
            tag,
            ha="center",
            va="bottom",
            color=sig_colors.get(sig, fg),
            fontsize=8.5,
            fontweight="bold",
            zorder=5,
        )

    # Secondary axis: cumulative footprint line
    ax2 = ax1.twinx()
    ax2.plot(
        x,
        cumul_ha,
        color=line_color,
        linewidth=2.4,
        marker="o",
        markersize=7,
        markerfacecolor=bg,
        markeredgecolor=line_color,
        markeredgewidth=2.0,
        zorder=4,
        label="Cumulative Change (ha)",
    )
    ax2.set_ylabel("Cumulative Change (ha)", color=line_color, fontsize=11, fontweight="bold", labelpad=10)
    ax2.tick_params(axis="y", colors=muted, labelsize=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.spines["right"].set_color(grid_color)

    max_cumul = max(cumul_ha) if cumul_ha else 10.0
    ax2.set_ylim(0, max_cumul * 1.28)

    for xi, (cval, bval) in enumerate(zip(cumul_ha, period_ha)):
        # Place cumulative label cleanly below dot if it would sit near the bar label
        c_norm = cval / (max_cumul * 1.28)
        b_top_norm = (bval + max_bar * 0.14) / (max_bar * 1.52)
        dy = -18 if abs(c_norm - b_top_norm) < 0.14 else 11
        ax2.annotate(
            f"{cval:.1f} ha",
            (xi, cval),
            textcoords="offset points",
            xytext=(0, dy),
            ha="center",
            color=line_color,
            fontsize=8.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=bg, edgecolor="#334155", alpha=0.92),
            zorder=6,
        )

    fig.suptitle(
        f"Palimpsest · CapEx & Construction Velocity — {AREA_NAME}",
        color=fg,
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )
    ax1.set_title(
        "Sentinel-2 (10 m/px) Annual Development Footprint, Cumulative Expansion & YoY Momentum",
        color=muted,
        fontsize=10,
        pad=14,
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    leg = ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="upper left",
        frameon=True,
        facecolor=bg,
        edgecolor=grid_color,
        fontsize=9.5,
        labelcolor=fg,
    )
    leg.set_zorder(7)

    plt.tight_layout(rect=[0, 0.01, 1, 0.92])
    CHART_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_OUT, dpi=200, facecolor=bg)
    plt.close(fig)
    print(f"Saved chart to: {CHART_OUT} ({CHART_OUT.stat().st_size:,} bytes)")


def main() -> None:
    series = get_velocity_series(AREA_NAME, include_geometry=True)
    if not series:
        raise RuntimeError(f"No velocity series data found for '{AREA_NAME}'. Run scripts/run_capex_series.py first.")
    render_map(series)
    render_chart(series)


if __name__ == "__main__":
    main()
