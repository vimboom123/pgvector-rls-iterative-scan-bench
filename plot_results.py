#!/usr/bin/env python3
"""
Generate publication-grade SVG visualization (`docs/rls_recall_latency.svg`)
directly from measured `BENCHMARK_RESULTS.json` output (stdlib only, zero deps).
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def render_svg(data: dict[str, Any]) -> str:
    meta = data["metadata"]
    cfg = meta["config"]
    db = meta["database"]
    results = data["results"]

    pg_short = db["pg_version"].split(" on ")[0].split(" (")[0]
    pgvec_ver = db["pgvector_version"]
    total_rows = cfg["total_rows"]
    dim = cfg["dimensions"]
    m_val = cfg["hnsw_m"]
    efc_val = cfg["hnsw_ef_construction"]
    efs_val = cfg["hnsw_ef_search_default"]
    efs_hi = cfg["hnsw_ef_search_high"]
    n_q = cfg["queries_per_bucket"]
    k_val = cfg["k"]

    selectivities = [r["selectivity_pct"] for r in results]
    x_labels = [f"{s:g}%" for s in selectivities]
    n_pts = len(selectivities)

    # Series configuration
    series_meta = [
        ("off_ef40", f"iterative_scan = off (ef={efs_val})", "#dc2626", "none", "circle"),
        ("off_ef200", f"iterative_scan = off (ef={efs_hi})", "#d97706", "6,4", "square"),
        ("relaxed_order", f"relaxed_order (ef={efs_val})", "#059669", "none", "triangle"),
        ("strict_order", f"strict_order (ef={efs_val})", "#2563eb", "none", "diamond"),
        ("exact_seqscan", "exact Seq Scan (ground truth)", "#64748b", "3,4", "none"),
    ]

    # Canvas geometry
    W, H = 1240, 560
    # Left panel: Recall@k
    L_X0, L_Y0, L_W, L_H = 82, 138, 495, 330
    # Right panel: Latency (log scale)
    R_X0, R_Y0, R_W, R_H = 685, 138, 515, 330

    def x_pos(panel_x0: float, panel_w: float, idx: int) -> float:
        if n_pts <= 1:
            return panel_x0 + panel_w / 2.0
        pad = 28.0
        return panel_x0 + pad + (panel_w - 2 * pad) * (idx / (n_pts - 1))

    # Recall Y mapper (0.0 .. 1.05)
    def y_recall(val: float) -> float:
        clamped = max(0.0, min(1.0, val))
        return L_Y0 + L_H - clamped * L_H

    # Determine latency log range from measured P50 & P95 values
    all_lats: list[float] = []
    for row in results:
        for key, _, _, _, _ in series_meta:
            m_data = row["modes"].get(key)
            if m_data:
                all_lats.append(max(0.05, float(m_data["latency_ms"]["p50"])))
                all_lats.append(max(0.05, float(m_data["latency_ms"]["p95"])))

    min_lat = min(all_lats)
    max_lat = max(all_lats)
    log_min = math.floor(math.log10(max(0.1, min_lat)))
    log_max = math.ceil(math.log10(max(10.0, max_lat * 1.25)))
    if log_max <= log_min:
        log_max = log_min + 2

    def y_lat(val_ms: float) -> float:
        lv = math.log10(max(10 ** log_min, val_ms))
        frac = (lv - log_min) / (log_max - log_min)
        frac = max(0.0, min(1.0, frac))
        return R_Y0 + R_H - frac * R_H

    def marker_svg(shape: str, cx: float, cy: float, color: str, r: float = 4.6) -> str:
        if shape == "circle":
            return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>'
        if shape == "square":
            s = r * 1.7
            return f'<rect x="{cx - s/2:.1f}" y="{cy - s/2:.1f}" width="{s:.1f}" height="{s:.1f}" fill="{color}" stroke="#ffffff" stroke-width="1.4"/>'
        if shape == "triangle":
            pts = f"{cx:.1f},{cy - r*1.25:.1f} {cx - r*1.15:.1f},{cy + r:.1f} {cx + r*1.15:.1f},{cy + r:.1f}"
            return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="1.4"/>'
        if shape == "diamond":
            d = r * 1.3
            pts = f"{cx:.1f},{cy - d:.1f} {cx + d:.1f},{cy:.1f} {cx:.1f},{cy + d:.1f} {cx - d:.1f},{cy:.1f}"
            return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="1.4"/>'
        return ""

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif;">'
    )

    # Outer card background (clean light card, readable on both light and dark GitHub themes)
    parts.append(
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>'
    )

    # Header block
    title = f"PostgreSQL RLS + pgvector HNSW iterative_scan: Recall@{k_val} vs. Latency"
    subtitle = (
        f"{total_rows:,} × {dim}d normalized vectors · 69 tenants (0.5%–50% selectivity) · "
        f"HNSW (m={m_val}, ef_construction={efc_val}) · {pg_short} · pgvector {pgvec_ver} · {n_q} queries/bucket"
    )
    parts.append(
        f'<text x="32" y="38" font-size="20" font-weight="700" fill="#0f172a">{esc(title)}</text>'
    )
    parts.append(
        f'<text x="32" y="60" font-size="12.5" fill="#475569">{esc(subtitle)}</text>'
    )

    # Shared legend row
    lx = 32.0
    ly = 88.0
    for key, label, color, dash, shape in series_meta:
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(
            f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 24:.1f}" y2="{ly:.1f}" '
            f'stroke="{color}" stroke-width="2.6"{dash_attr}/>'
        )
        if shape != "none":
            parts.append(marker_svg(shape, lx + 12, ly, color, r=4.2))
        parts.append(
            f'<text x="{lx + 32:.1f}" y="{ly + 4:.1f}" font-size="12" font-weight="600" fill="#1e293b">{esc(label)}</text>'
        )
        lx += 32 + len(label) * 6.9 + 22

    # Subtle divider under legend
    parts.append(f'<line x1="28" y1="106" x2="{W-28}" y2="106" stroke="#e2e8f0" stroke-width="1"/>')

    # =========================================================================
    # LEFT PANEL: Recall@10
    # =========================================================================
    parts.append(
        f'<text x="{L_X0}" y="128" font-size="14" font-weight="700" fill="#0f172a">'
        f'A. Recall@{k_val} Collapse &amp; Recovery under RLS Post-Filtering</text>'
    )

    # Panel box & horizontal grid
    parts.append(
        f'<rect x="{L_X0}" y="{L_Y0}" width="{L_W}" height="{L_H}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    for pct in [0, 20, 40, 60, 80, 100]:
        gy = y_recall(pct / 100.0)
        stroke = "#cbd5e1" if pct in (0, 100) else "#e2e8f0"
        parts.append(f'<line x1="{L_X0}" y1="{gy:.1f}" x2="{L_X0 + L_W}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        parts.append(
            f'<text x="{L_X0 - 10}" y="{gy + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">{pct}%</text>'
        )

    # Vertical grid & X ticks (Left)
    for idx, lab in enumerate(x_labels):
        gx = x_pos(L_X0, L_W, idx)
        parts.append(f'<line x1="{gx:.1f}" y1="{L_Y0}" x2="{gx:.1f}" y2="{L_Y0 + L_H}" stroke="#eef2f6" stroke-width="1"/>')
        parts.append(
            f'<text x="{gx:.1f}" y="{L_Y0 + L_H + 20}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">{esc(lab)}</text>'
        )
        # Tenant row count micro-label
        t_rows = results[idx]["tenant_rows"]
        row_lab = f"{t_rows/1000:.1f}k" if t_rows >= 1000 else f"{t_rows}"
        parts.append(
            f'<text x="{gx:.1f}" y="{L_Y0 + L_H + 35}" text-anchor="middle" font-size="10" fill="#94a3b8">({row_lab})</text>'
        )

    parts.append(
        f'<text x="{L_X0 + L_W/2:.1f}" y="{L_Y0 + L_H + 56}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">'
        f'Tenant Selectivity (% of {total_rows:,} rows)</text>'
    )
    parts.append(
        f'<text x="24" y="{L_Y0 + L_H/2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155" '
        f'transform="rotate(-90 24 {L_Y0 + L_H/2:.1f})">Mean Recall@{k_val}</text>'
    )

    # Plot Recall lines (skip exact_seqscan since it's trivially 100% ground truth, draw subtle reference)
    recall_series = [s for s in series_meta if s[0] != "exact_seqscan"]
    for key, _, color, dash, shape in recall_series:
        pts_coords = []
        for idx, row in enumerate(results):
            val = float(row["modes"][key]["recall_at_k"]["mean"])
            pts_coords.append((x_pos(L_X0, L_W, idx), y_recall(val), val, row["modes"][key]))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts_coords)
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.6"{dash_attr} points="{poly}"/>'
        )
        for idx, (cx, cy, val, m_data) in enumerate(pts_coords):
            parts.append(marker_svg(shape, cx, cy, color))

        # Smart annotations for endpoints / dramatic points
        if key == "off_ef40":
            cx0, cy0, val0, m0 = pts_coords[0]
            avg_r0 = m0["avg_returned_rows"]
            parts.append(
                f'<text x="{cx0 + 8:.1f}" y="{min(L_Y0 + L_H - 8, cy0 - 10):.1f}" font-size="11" font-weight="700" fill="#dc2626">'
                f'{val0*100:.1f}% (avg {avg_r0:.2f}/{k_val} rows)</text>'
            )
            # Annotate 5% point as well
            cx3, cy3, val3, m3 = pts_coords[3]
            parts.append(
                f'<text x="{cx3 + 6:.1f}" y="{cy3 + 16:.1f}" font-size="10.5" font-weight="600" fill="#dc2626">'
                f'{val3*100:.1f}% ({m3["avg_returned_rows"]:.2f} rows)</text>'
            )
        elif key == "off_ef200":
            cx0, cy0, val0, m0 = pts_coords[0]
            parts.append(
                f'<text x="{cx0 + 8:.1f}" y="{cy0 - 10:.1f}" font-size="10.5" font-weight="600" fill="#b45309">'
                f'ef=200: {val0*100:.1f}%</text>'
            )
        elif key == "relaxed_order":
            cx0, cy0, val0, _ = pts_coords[0]
            parts.append(
                f'<text x="{cx0 + 8:.1f}" y="{max(L_Y0 + 18, cy0 + 18):.1f}" font-size="11" font-weight="700" fill="#047857">'
                f'relaxed: {val0*100:.1f}%</text>'
            )
        elif key == "strict_order":
            cx0, cy0, val0, _ = pts_coords[0]
            parts.append(
                f'<text x="{cx0 + 8:.1f}" y="{max(L_Y0 + 33, cy0 + 33):.1f}" font-size="11" font-weight="700" fill="#1d4ed8">'
                f'strict: {val0*100:.1f}%</text>'
            )

    # =========================================================================
    # RIGHT PANEL: P50 Latency (ms, log scale) + P95 whisker markers
    # =========================================================================
    parts.append(
        f'<text x="{R_X0}" y="128" font-size="14" font-weight="700" fill="#0f172a">'
        f'B. Query Latency P50 (solid) &amp; P95 (whiskers, log scale)</text>'
    )
    parts.append(
        f'<rect x="{R_X0}" y="{R_Y0}" width="{R_W}" height="{R_H}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )

    # Log-scale horizontal grid lines
    for exp in range(log_min, log_max + 1):
        val = 10 ** exp
        gy = y_lat(val)
        parts.append(f'<line x1="{R_X0}" y1="{gy:.1f}" x2="{R_X0 + R_W}" y2="{gy:.1f}" stroke="#cbd5e1" stroke-width="1"/>')
        lbl = f"{val:g} ms" if val >= 1 else f"{val:.1f} ms"
        parts.append(
            f'<text x="{R_X0 - 10}" y="{gy + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">{lbl}</text>'
        )
        if exp < log_max:
            for mult in (2, 5):
                sub_val = mult * val
                sgy = y_lat(sub_val)
                parts.append(f'<line x1="{R_X0}" y1="{sgy:.1f}" x2="{R_X0 + R_W}" y2="{sgy:.1f}" stroke="#eef2f6" stroke-width="1"/>')

    # Vertical grid & X ticks (Right)
    for idx, lab in enumerate(x_labels):
        gx = x_pos(R_X0, R_W, idx)
        parts.append(f'<line x1="{gx:.1f}" y1="{R_Y0}" x2="{gx:.1f}" y2="{R_Y0 + R_H}" stroke="#eef2f6" stroke-width="1"/>')
        parts.append(
            f'<text x="{gx:.1f}" y="{R_Y0 + R_H + 20}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">{esc(lab)}</text>'
        )
        t_rows = results[idx]["tenant_rows"]
        row_lab = f"{t_rows/1000:.1f}k" if t_rows >= 1000 else f"{t_rows}"
        parts.append(
            f'<text x="{gx:.1f}" y="{R_Y0 + R_H + 35}" text-anchor="middle" font-size="10" fill="#94a3b8">({row_lab})</text>'
        )

    parts.append(
        f'<text x="{R_X0 + R_W/2:.1f}" y="{R_Y0 + R_H + 56}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">'
        f'Tenant Selectivity (% of {total_rows:,} rows)</text>'
    )
    parts.append(
        f'<text x="{R_X0 - 58}" y="{R_Y0 + R_H/2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155" '
        f'transform="rotate(-90 {R_X0 - 58} {R_Y0 + R_H/2:.1f})">Latency (ms, log scale)</text>'
    )

    # Plot Latency lines (P50 solid + subtle P95 upper tick whisker)
    for key, _, color, dash, shape in series_meta:
        pts_coords = []
        for idx, row in enumerate(results):
            m_data = row["modes"][key]
            p50 = float(m_data["latency_ms"]["p50"])
            p95 = float(m_data["latency_ms"]["p95"])
            pts_coords.append((x_pos(R_X0, R_W, idx), y_lat(p50), y_lat(p95), p50, p95))

        poly = " ".join(f"{x:.1f},{y50:.1f}" for x, y50, _, _, _ in pts_coords)
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        width = "2.0" if key == "exact_seqscan" else "2.5"
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{dash_attr} points="{poly}"/>'
        )
        for cx, cy50, cy95, p50, p95 in pts_coords:
            # P95 whisker
            if key != "exact_seqscan":
                parts.append(
                    f'<line x1="{cx:.1f}" y1="{cy50:.1f}" x2="{cx:.1f}" y2="{cy95:.1f}" '
                    f'stroke="{color}" stroke-opacity="0.45" stroke-width="1.5"/>'
                )
                parts.append(
                    f'<line x1="{cx - 3.5:.1f}" y1="{cy95:.1f}" x2="{cx + 3.5:.1f}" y2="{cy95:.1f}" '
                    f'stroke="{color}" stroke-opacity="0.65" stroke-width="1.5"/>'
                )
            if shape != "none":
                parts.append(marker_svg(shape, cx, cy50, color))

        # Endpoint labels on Right panel
        if key == "exact_seqscan":
            cx_last, cy_last, _, p50_last, _ = pts_coords[-1]
            parts.append(
                f'<text x="{cx_last - 6:.1f}" y="{cy_last - 8:.1f}" text-anchor="end" font-size="10.5" font-weight="600" fill="#475569">'
                f'SeqScan {p50_last:.1f} ms</text>'
            )
        elif key == "strict_order":
            cx0, cy0, _, p50_0, _ = pts_coords[0]
            parts.append(
                f'<text x="{cx0 + 8:.1f}" y="{cy0 - 8:.1f}" font-size="10.5" font-weight="700" fill="#1d4ed8">'
                f'strict {p50_0:.1f} ms</text>'
            )
        elif key == "relaxed_order":
            cx0, cy0, _, p50_0, _ = pts_coords[0]
            cx_last, cy_last, _, p50_last, _ = pts_coords[-1]
            parts.append(
                f'<text x="{cx0 + 8:.1f}" y="{cy0 + 16:.1f}" font-size="10.5" font-weight="700" fill="#047857">'
                f'relaxed {p50_0:.1f} ms</text>'
            )
            parts.append(
                f'<text x="{cx_last - 6:.1f}" y="{cy_last + 16:.1f}" text-anchor="end" font-size="10.5" font-weight="700" fill="#047857">'
                f'{p50_last:.2f} ms @ 50%</text>'
            )
        elif key == "off_ef200":
            cx_last, cy_last, _, p50_last, _ = pts_coords[-1]
            parts.append(
                f'<text x="{cx_last - 6:.1f}" y="{cy_last - 8:.1f}" text-anchor="end" font-size="10.5" font-weight="600" fill="#b45309">'
                f'ef=200: {p50_last:.2f} ms</text>'
            )

    # Footer note
    footer = (
        "Measured live on PostgreSQL Row-Level Security (NOBYPASSRLS role app_user, fail-closed current_setting policy). "
        "Source: BENCHMARK_RESULTS.json"
    )
    parts.append(
        f'<text x="32" y="{H - 14}" font-size="11" fill="#64748b">{esc(footer)}</text>'
    )
    parts.append("</svg>\n")
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render SVG benchmark chart from BENCHMARK_RESULTS.json")
    parser.add_argument("--input", default="BENCHMARK_RESULTS.json")
    parser.add_argument("--output", default="docs/rls_recall_latency.svg")
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    svg_text = render_svg(data)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg_text, encoding="utf-8")
    print(f"Wrote {out} ({len(svg_text):,} bytes)")


if __name__ == "__main__":
    main()
