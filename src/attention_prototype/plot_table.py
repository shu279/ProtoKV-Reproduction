"""Table renderer for local summaries."""
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

_TABLE_STYLE_PALETTE: dict[str, tuple[str | None, str, str]] = {
    # style_key -> (background_hex_or_None, text_hex, fontweight)
    "good": ("#E6F4EA", "#137333", "bold"),
    "bad": ("#FCE8E6", "#C5221F", "bold"),
    "warn": ("#FEF7E0", "#9A5B00", "bold"),
    "neutral": ("#EEF2F6", "#334155", "bold"),
    "emph": (None, "#0F172A", "bold"),
}


def render_styled_table_png(
    *,
    out_path: Path,
    title: str,
    subtitle: str | None,
    columns: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    col_aligns: list[str],
    cell_styles: dict[tuple[int, int], str] | None = None,
    group_breaks: set[int] | None = None,
    show_legend: bool = True,
    font_size: float = 8.6,
    dpi: int = 200,
) -> Path:
    """Render a crisp, publication-grade styled table PNG with full cell borders,
    shaded header, alternating zebra rows, generous column padding, and green/red
    conditional highlights for performance gains and regressions.
    """
    assert len(columns) == len(col_widths) == len(col_aligns)
    styles = cell_styles or {}
    breaks = group_breaks or set()

    pad_x = 0.13  # horizontal cell margin on EACH side (0.26 in between adjacent columns)
    chars_per_inch = 11.4 * (9.0 / font_size)
    header_chars_per_inch = 10.6 * (9.0 / font_size)
    line_h = 0.215 * (font_size / 8.6)
    row_pad_y = 0.15

    # Guarantee every column is wide enough for its longest single word (never break mid-word)
    eff_widths = list(col_widths)
    for c_idx in range(len(columns)):
        hdr_max_word = max((len(w) for tok in str(columns[c_idx]).split("\n") for w in tok.split()), default=1)
        min_hdr_w = hdr_max_word / header_chars_per_inch + 2.0 * pad_x + 0.08
        body_max_word = max(
            (len(w) for row in rows for tok in str(row[c_idx]).split("\n") for w in tok.split()),
            default=1,
        )
        min_body_w = body_max_word / chars_per_inch + 2.0 * pad_x + 0.06
        eff_widths[c_idx] = max(eff_widths[c_idx], min_hdr_w, min_body_w)

    def _wrap_cell(text: str, width_in: float, cpi: float) -> list[str]:
        usable_in = max(0.35, width_in - 2.0 * pad_x)
        max_chars = max(5, int(usable_in * cpi))
        lines: list[str] = []
        for para in str(text).split("\n"):
            wrapped = textwrap.wrap(
                para,
                width=max_chars,
                break_long_words=False,
                break_on_hyphens=False,
            )
            lines.extend(wrapped or [""])
        return lines

    wrapped_headers = [_wrap_cell(c, w, header_chars_per_inch) for c, w in zip(columns, eff_widths)]
    header_lines = max(len(h) for h in wrapped_headers)
    header_h = max(0.46, header_lines * (line_h * 1.05) + 0.18)

    wrapped_rows: list[list[list[str]]] = []
    row_heights: list[float] = []
    for row in rows:
        wrow = [_wrap_cell(val, w, chars_per_inch) for val, w in zip(row, eff_widths)]
        wrapped_rows.append(wrow)
        n_lines = max(len(c) for c in wrow)
        row_heights.append(max(0.36, n_lines * line_h + row_pad_y))

    table_w = sum(eff_widths)
    table_h = header_h + sum(row_heights)
    margin_x = 0.16
    margin_top = 0.14
    margin_bottom = 0.14
    title_h = 0.34 if title else 0.0
    subtitle_h = 0.23 if subtitle else 0.0
    legend_h = 0.32 if show_legend else 0.0

    fig_w = table_w + 2.0 * margin_x
    fig_h = margin_top + title_h + subtitle_h + table_h + legend_h + margin_bottom

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, fig_w)
    ax.set_ylim(0.0, fig_h)
    ax.axis("off")

    cursor_y = fig_h - margin_top
    if title:
        ax.text(
            margin_x,
            cursor_y - 0.17,
            title,
            ha="left",
            va="center",
            fontsize=11.0,
            fontweight="bold",
            color="#0F172A",
            family="DejaVu Sans",
        )
        cursor_y -= title_h
    if subtitle:
        ax.text(
            margin_x,
            cursor_y - 0.10,
            subtitle,
            ha="left",
            va="center",
            fontsize=8.3,
            color="#475569",
            family="DejaVu Sans",
        )
        cursor_y -= subtitle_h

    table_top = cursor_y
    table_bottom = table_top - table_h

    # Header row
    y_bot = table_top - header_h
    x = margin_x
    for col_idx, (h_lines, w, align) in enumerate(zip(wrapped_headers, eff_widths, col_aligns)):
        ax.add_patch(
            mpatches.Rectangle(
                (x, y_bot),
                w,
                header_h,
                facecolor="#1E3A5F",
                edgecolor="#385A84",
                linewidth=0.85,
                zorder=2,
            )
        )
        if align == "left":
            tx, ha = x + pad_x, "left"
        elif align == "right":
            tx, ha = x + w - pad_x, "right"
        else:
            tx, ha = x + w * 0.5, "center"
        ax.text(
            tx,
            y_bot + header_h * 0.5,
            "\n".join(h_lines),
            ha=ha,
            va="center",
            fontsize=font_size,
            fontweight="bold",
            color="#FFFFFF",
            family="DejaVu Sans",
            linespacing=1.22,
            zorder=3,
        )
        x += w

    # Data rows
    y_top = y_bot
    for r_idx, (wrow, rh) in enumerate(zip(wrapped_rows, row_heights)):
        y_bot = y_top - rh
        zebra_bg = "#FFFFFF" if (r_idx % 2 == 0) else "#F4F7FB"
        x = margin_x
        for c_idx, (c_lines, w, align) in enumerate(zip(wrow, eff_widths, col_aligns)):
            style_key = styles.get((r_idx, c_idx))
            bg_override, fg_color, fw = _TABLE_STYLE_PALETTE.get(
                style_key or "",
                (None, "#1E293B", "normal"),
            )
            cell_bg = bg_override if bg_override is not None else zebra_bg
            ax.add_patch(
                mpatches.Rectangle(
                    (x, y_bot),
                    w,
                    rh,
                    facecolor=cell_bg,
                    edgecolor="#CBD5E1",
                    linewidth=0.85,
                    zorder=2,
                )
            )
            if align == "left":
                tx, ha = x + pad_x, "left"
            elif align == "right":
                tx, ha = x + w - pad_x, "right"
            else:
                tx, ha = x + w * 0.5, "center"
            ax.text(
                tx,
                y_bot + rh * 0.5,
                "\n".join(c_lines),
                ha=ha,
                va="center",
                fontsize=font_size,
                fontweight=fw,
                color=fg_color,
                family="DejaVu Sans",
                linespacing=1.24,
                zorder=3,
            )
            x += w
        if r_idx in breaks and r_idx > 0:
            ax.plot(
                [margin_x, margin_x + table_w],
                [y_top, y_top],
                color="#64748B",
                linewidth=1.35,
                zorder=4,
            )
        y_top = y_bot

    # Crisp divider below header + outer frame border
    ax.plot(
        [margin_x, margin_x + table_w],
        [table_top - header_h, table_top - header_h],
        color="#0F172A",
        linewidth=1.4,
        zorder=5,
    )
    ax.add_patch(
        mpatches.Rectangle(
            (margin_x, table_bottom),
            table_w,
            table_h,
            fill=False,
            edgecolor="#1E3A5F",
            linewidth=1.6,
            zorder=6,
        )
    )

    if show_legend:
        ly = table_bottom - legend_h * 0.56
        lx = margin_x
        legend_items = [
            ("#E6F4EA", "#137333", "Improved / Gain / Pass"),
            ("#FCE8E6", "#C5221F", "Degraded / Regression / Collapse"),
            ("#FEF7E0", "#9A5B00", "Non-Significant / Caution / Spurious"),
            ("#EEF2F6", "#334155", "Baseline / Reference"),
        ]
        for bg, fg, label in legend_items:
            ax.add_patch(
                mpatches.Rectangle(
                    (lx, ly - 0.085),
                    0.18,
                    0.17,
                    facecolor=bg,
                    edgecolor=fg,
                    linewidth=0.9,
                    zorder=3,
                )
            )
            ax.text(
                lx + 0.24,
                ly,
                label,
                ha="left",
                va="center",
                fontsize=7.8,
                color="#334155",
                family="DejaVu Sans",
            )
            lx += 0.28 + len(label) * 0.068 + 0.26

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path
