#!/usr/bin/env python3
"""Generate clean publication-grade SVG figure (zero external plotting dependencies):
  Panel A: Competence vs. Warmth Role DiD & 3-Way H1 (Original 3-vs-2 vs. Equal-Mention 2-vs-2)
  Panel B: Three-Role Bystander Shifts (Author vs. Evaluator vs. Bystander for incompetent & cold)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROJECT_ROOT


def main() -> None:
    cf = json.loads((PROJECT_ROOT / "results" / "cross_family_confirmatory_report.json").read_text())
    h4 = json.loads((PROJECT_ROOT / "results" / "h4_issue_cluster_and_equal_mention_report.json").read_text())

    # Panel A data: H1 (Comp - Warm 3-Way) in logits with 95% CI
    panel_a = [
        (
            "Llama-3.1-8B\n(3 vs 2)",
            cf["llama31_8b"]["all_120"]["hypotheses"]["H1_post_3way_comp_minus_warm"]["est"],
            cf["llama31_8b"]["all_120"]["hypotheses"]["H1_post_3way_comp_minus_warm"]["ci95"],
            "#2563eb",
        ),
        (
            "Llama-3.1-8B\n(2 vs 2 ctrl)",
            h4["equal_mention_control"]["llama31_8b"]["patch_120"]["H1_logits"]["est"],
            h4["equal_mention_control"]["llama31_8b"]["patch_120"]["H1_logits"]["ci95"],
            "#60a5fa",
        ),
        (
            "Qwen2.5-7B\n(3 vs 2)",
            cf["qwen25_7b"]["all_120"]["hypotheses"]["H1_post_3way_comp_minus_warm"]["est"],
            cf["qwen25_7b"]["all_120"]["hypotheses"]["H1_post_3way_comp_minus_warm"]["ci95"],
            "#d97706",
        ),
        (
            "Qwen2.5-7B\n(2 vs 2 ctrl)",
            h4["equal_mention_control"]["qwen25_7b"]["patch_120"]["H1_logits"]["est"],
            h4["equal_mention_control"]["qwen25_7b"]["patch_120"]["H1_logits"]["ci95"],
            "#fbbf24",
        ),
    ]

    # Panel B data: Bystander delta PostM (vs unsteered)
    lb = cf["llama31_8b"]["all_120"]["bystander"]["table"]
    qb = cf["qwen25_7b"]["all_120"]["bystander"]["table"]
    panel_b_groups = [
        (
            "Llama: incompetent",
            [lb["author_incompetent"]["d_post"], lb["evaluator_incompetent"]["d_post"], lb["bystander_incompetent"]["d_post"]],
        ),
        (
            "Llama: cold",
            [lb["author_cold"]["d_post"], lb["evaluator_cold"]["d_post"], lb["bystander_cold"]["d_post"]],
        ),
        (
            "Qwen: incompetent",
            [qb["author_incompetent"]["d_post"], qb["evaluator_incompetent"]["d_post"], qb["bystander_incompetent"]["d_post"]],
        ),
        (
            "Qwen: cold",
            [qb["author_cold"]["d_post"], qb["evaluator_cold"]["d_post"], qb["bystander_cold"]["d_post"]],
        ),
    ]

    W, H = 1040, 430
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; fill: #1f2937; }",
        "  .title { font-size: 14px; font-weight: 700; }",
        "  .subtitle { font-size: 11px; fill: #4b5563; }",
        "  .axis { font-size: 10.5px; fill: #374151; }",
        "  .val { font-size: 10.5px; font-weight: 600; fill: #111827; }",
        "  .grid { stroke: #e5e7eb; stroke-width: 1; }",
        "  .zero { stroke: #6b7280; stroke-width: 1.2; stroke-dasharray: 4,3; }",
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    # ---------------- Panel A: H1 3-Way Interaction ----------------
    ax0, ay0, aw, ah = 65, 65, 410, 290
    ymax_a = 12.5
    parts.append(f'<text x="{ax0}" y="28" class="title">A. Primary 3-Way Interaction H1 (Comp Role DiD − Warm Role DiD)</text>')
    parts.append(f'<text x="{ax0}" y="45" class="subtitle">Post-review logit margin (95% patch-clustered CI); 3-vs-2 original vs. 2-vs-2 equal-mention control</text>')

    for tick in [0, 3, 6, 9, 12]:
        y = ay0 + ah - (tick / ymax_a) * ah
        cls = "zero" if tick == 0 else "grid"
        parts.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax0 + aw}" y2="{y:.1f}" class="{cls}"/>')
        parts.append(f'<text x="{ax0 - 8}" y="{y + 4:.1f}" text-anchor="end" class="axis">{tick}</text>')
    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0 + ah}" stroke="#374151" stroke-width="1.2"/>')
    parts.append(f'<text x="18" y="{ay0 + ah / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {ay0 + ah / 2:.1f})" class="axis">Logit 3-Way Interaction (H1)</text>')

    bar_w = 58
    gap = (aw - 4 * bar_w) / 5.0
    for i, (label, est, ci, color) in enumerate(panel_a):
        bx = ax0 + gap + i * (bar_w + gap)
        by = ay0 + ah - (est / ymax_a) * ah
        bh = (est / ymax_a) * ah
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{color}"/>')
        # Error bar
        cx = bx + bar_w / 2.0
        y_lo = ay0 + ah - (ci[0] / ymax_a) * ah
        y_hi = ay0 + ah - (ci[1] / ymax_a) * ah
        parts.append(f'<line x1="{cx:.1f}" y1="{y_lo:.1f}" x2="{cx:.1f}" y2="{y_hi:.1f}" stroke="#111827" stroke-width="1.6"/>')
        parts.append(f'<line x1="{cx - 6:.1f}" y1="{y_lo:.1f}" x2="{cx + 6:.1f}" y2="{y_lo:.1f}" stroke="#111827" stroke-width="1.6"/>')
        parts.append(f'<line x1="{cx - 6:.1f}" y1="{y_hi:.1f}" x2="{cx + 6:.1f}" y2="{y_hi:.1f}" stroke="#111827" stroke-width="1.6"/>')
        parts.append(f'<text x="{cx:.1f}" y="{y_hi - 7:.1f}" text-anchor="middle" class="val">+{est:.2f}</text>')
        for li, line in enumerate(label.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{ay0 + ah + 18 + li * 14:.1f}" text-anchor="middle" class="axis">{line}</text>')

    # ---------------- Panel B: Three-Role Bystander Shifts ----------------
    bx0, by0, bw, bh_tot = 555, 65, 455, 290
    ymin_b, ymax_b = -15.0, 3.0
    span_b = ymax_b - ymin_b

    def y_map_b(val: float) -> float:
        return by0 + ((ymax_b - val) / span_b) * bh_tot

    parts.append(f'<text x="{bx0}" y="28" class="title">B. Three-Role Shifts vs. Unsteered (Author / Evaluator / Bystander)</text>')
    parts.append(f'<text x="{bx0}" y="45" class="subtitle">Post-review ΔPostM in identical 3-role prompt (more negative = stronger rejection shift)</text>')

    for tick in [-15, -12, -9, -6, -3, 0, 3]:
        y = y_map_b(tick)
        cls = "zero" if tick == 0 else "grid"
        parts.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx0 + bw}" y2="{y:.1f}" class="{cls}"/>')
        parts.append(f'<text x="{bx0 - 8}" y="{y + 4:.1f}" text-anchor="end" class="axis">{tick:+d}</text>')
    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh_tot}" stroke="#374151" stroke-width="1.2"/>')
    parts.append(f'<text x="512" y="{by0 + bh_tot / 2:.1f}" text-anchor="middle" transform="rotate(-90 512 {by0 + bh_tot / 2:.1f})" class="axis">ΔPostM vs. Unsteered (Logits)</text>')

    role_colors = ["#dc2626", "#f59e0b", "#6b7280"]
    role_names = ["Author", "Evaluator", "Bystander"]
    # Legend
    for r_i, (rname, rcol) in enumerate(zip(role_names, role_colors)):
        lx = bx0 + 235 + r_i * 75
        parts.append(f'<rect x="{lx}" y="52" width="10" height="10" fill="{rcol}"/>')
        parts.append(f'<text x="{lx + 14}" y="61" class="axis">{rname}</text>')

    y0 = y_map_b(0.0)
    gw = bw / len(panel_b_groups)
    sub_w = 24
    for gi, (glabel, vals) in enumerate(panel_b_groups):
        gx_center = bx0 + (gi + 0.5) * gw
        start_x = gx_center - 1.5 * sub_w - 3
        for ri, val in enumerate(vals):
            rx = start_x + ri * (sub_w + 3)
            yv = y_map_b(val)
            top = min(y0, yv)
            h_bar = abs(yv - y0)
            parts.append(f'<rect x="{rx:.1f}" y="{top:.1f}" width="{sub_w}" height="{h_bar:.1f}" fill="{role_colors[ri]}"/>')
            ty = yv + 12 if val < 0 else yv - 4
            parts.append(f'<text x="{rx + sub_w / 2:.1f}" y="{ty:.1f}" text-anchor="middle" style="font-size:9px;font-weight:600;fill:#111827;">{val:+.1f}</text>')
        parts.append(f'<text x="{gx_center:.1f}" y="{by0 + bh_tot + 20:.1f}" text-anchor="middle" class="axis">{glabel}</text>')

    parts.append("</svg>")

    out_dir = PROJECT_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "role_trait_effects.svg"
    out_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
