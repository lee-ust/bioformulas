"""Internal PDF rendering for :func:`bioformulas.stats_summary`.

The renderer deliberately uses Matplotlib's object-oriented Figure API and
ReportLab's Platypus API rather than pyplot, so generating a report does not
create or close figures in a caller's global plotting state.
"""

from __future__ import annotations

import io
import math
import textwrap
import warnings
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import matplotlib
from matplotlib import colormaps, get_data_path
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from scipy.stats import gaussian_kde

__all__ = ["render_pdf"]

_PAGE_W, _PAGE_H = A4
_LEFT = _RIGHT = 16 * mm
_TOP = 17 * mm
_BOTTOM = 16 * mm
_CONTENT_W = _PAGE_W - _LEFT - _RIGHT

_INK = colors.HexColor("#172B3A")
_MUTED = colors.HexColor("#5B6F7D")
_NAVY = colors.HexColor("#173F5F")
_TEAL = colors.HexColor("#1F7F84")
_GOLD = colors.HexColor("#D89B2B")
_PALE = colors.HexColor("#F1F6F7")
_PALE_WARM = colors.HexColor("#FBF7EF")
_LINE = colors.HexColor("#D7E1E7")
_WHITE = colors.white
_LIGHT_TEAL = colors.HexColor("#E4F1F0")
_SIGNIFICANT = colors.HexColor("#E5F3E8")

_PALETTE = [
    "#1F6F8B",
    "#D65A47",
    "#2A9D8F",
    "#C59322",
    "#7B679A",
    "#4D908E",
    "#E07A5F",
    "#577590",
    "#6A994E",
    "#BC6C8E",
    "#8D6E63",
    "#3D8FA3",
]
_PRIMARY = "#1F6F8B"

_PLOT_RC: dict[str, Any] = {
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
    "axes.edgecolor": "#8CA2AF",
    "axes.linewidth": 0.7,
    "text.color": "#172B3A",
    "axes.labelcolor": "#172B3A",
    "axes.titlecolor": "#172B3A",
    "xtick.color": "#435665",
    "ytick.color": "#435665",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}

_TEST_PDF_LABELS = {
    "student_t": "Student t",
    "welch_t": "Welch t",
    "paired_t": "Paired t",
    "mann_whitney": "Mann-Whitney U",
    "wilcoxon": "Wilcoxon signed-rank",
    "anova": "One-way ANOVA",
    "welch_anova": "Welch ANOVA",
    "kruskal": "Kruskal-Wallis",
}
_EFFECT_PDF_LABELS = {
    "cohen_d": "Cohen's d",
    "cohen_dz": "Cohen's d_z",
    "rank_biserial": "Rank-biserial r",
    "matched_rank_biserial": "Matched rank-biserial r",
    "eta_squared": "Eta squared",
    "epsilon_squared": "Epsilon squared",
}
_CORRECTION_PDF_LABELS = {
    "none": "no multiplicity correction",
    "holm": "Holm step-down correction",
    "bonferroni": "Bonferroni correction",
    "fdr_bh": "Benjamini-Hochberg false-discovery-rate correction",
    "fdr_by": "Benjamini-Yekutieli false-discovery-rate correction",
}

_FONTS: dict[str, str] | None = None


def _register_fonts() -> dict[str, str]:
    """Register the matplotlib-bundled DejaVu Sans fonts with ReportLab."""
    global _FONTS
    if _FONTS is not None:
        return _FONTS
    font_dir = Path(get_data_path()) / "fonts" / "ttf"
    files = {
        "regular": ("BioformulasSans", "DejaVuSans.ttf", "Helvetica"),
        "bold": ("BioformulasSans-Bold", "DejaVuSans-Bold.ttf", "Helvetica-Bold"),
        "italic": ("BioformulasSans-Oblique", "DejaVuSans-Oblique.ttf", "Helvetica-Oblique"),
        "bolditalic": (
            "BioformulasSans-BoldOblique",
            "DejaVuSans-BoldOblique.ttf",
            "Helvetica-BoldOblique",
        ),
    }
    resolved: dict[str, str] = {}
    registered = set(pdfmetrics.getRegisteredFontNames())
    try:
        for key, (font_name, file_name, fallback) in files.items():
            path = font_dir / file_name
            if key in {"regular", "bold"} and not path.exists():
                raise FileNotFoundError(path)
            if path.exists():
                if font_name not in registered:
                    pdfmetrics.registerFont(TTFont(font_name, str(path)))
                    registered.add(font_name)
                resolved[key] = font_name
            else:
                resolved[key] = fallback
    except Exception:
        resolved = {
            "regular": "Helvetica",
            "bold": "Helvetica-Bold",
            "italic": "Helvetica-Oblique",
            "bolditalic": "Helvetica-BoldOblique",
        }
    _FONTS = resolved
    return resolved


def _styles(fonts: dict[str, str]) -> dict[str, ParagraphStyle]:
    regular, bold, italic, bolditalic = (
        fonts["regular"],
        fonts["bold"],
        fonts["italic"],
        fonts["bolditalic"],
    )
    s: dict[str, ParagraphStyle] = {}
    s["eyebrow"] = ParagraphStyle(
        "Eyebrow", fontName=bold, fontSize=7.4, leading=9.5, textColor=_TEAL, spaceAfter=4
    )
    s["title"] = ParagraphStyle(
        "ReportTitle", fontName=bold, fontSize=24, leading=28, textColor=_INK, spaceAfter=7
    )
    s["subtitle"] = ParagraphStyle(
        "Subtitle", fontName=regular, fontSize=8.3, leading=11.5, textColor=_MUTED, spaceAfter=6
    )
    s["section"] = ParagraphStyle(
        "Section", fontName=bold, fontSize=13.6, leading=17, textColor=_NAVY,
        spaceBefore=11, spaceAfter=6,
    )
    s["sub"] = ParagraphStyle(
        "Subheading", fontName=bold, fontSize=9.6, leading=12.5, textColor=_TEAL,
        spaceBefore=8, spaceAfter=3,
    )
    s["body"] = ParagraphStyle(
        "Body", fontName=regular, fontSize=8.8, leading=12.0, textColor=_INK, spaceAfter=4
    )
    s["body_bold"] = ParagraphStyle("BodyBold", parent=s["body"], fontName=bold)
    s["small"] = ParagraphStyle(
        "Small", fontName=regular, fontSize=7.5, leading=10.2, textColor=_MUTED, spaceAfter=2
    )
    s["note"] = ParagraphStyle(
        "Note", fontName=regular, fontSize=7.1, leading=9.4, textColor=_MUTED, spaceAfter=2
    )
    s["bullet"] = ParagraphStyle(
        "Bullet", parent=s["body"], fontSize=8.15, leading=11.0,
        leftIndent=10, firstLineIndent=-8, spaceAfter=3.2,
    )
    s["kpi_value"] = ParagraphStyle(
        "KpiValue", fontName=bold, fontSize=16.5, leading=19, textColor=_NAVY, spaceAfter=1
    )
    s["kpi_label"] = ParagraphStyle(
        "KpiLabel", fontName=bold, fontSize=6.3, leading=8, textColor=_MUTED
    )
    s["header_base"] = ParagraphStyle(
        "HeaderBase", fontName=bold, fontSize=6.5, leading=8.0, textColor=_WHITE
    )
    s["cell_base"] = ParagraphStyle(
        "CellBase", fontName=regular, fontSize=6.65, leading=8.15, textColor=_INK
    )
    s["cell_small"] = ParagraphStyle(
        "CellSmall", parent=s["cell_base"], fontSize=6.15, leading=7.55
    )
    for key, align in (("left", TA_LEFT), ("right", TA_RIGHT), ("center", TA_CENTER)):
        s[f"th_{key}"] = ParagraphStyle(f"TH_{key}", parent=s["header_base"], alignment=align)
        s[f"td_{key}"] = ParagraphStyle(f"TD_{key}", parent=s["cell_base"], alignment=align)
        s[f"tdsm_{key}"] = ParagraphStyle(f"TDSM_{key}", parent=s["cell_small"], alignment=align)
    return s


def _esc(value: Any) -> str:
    return escape(str(value))


def _para(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_esc(text), style)


def _fmt_num(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    if number == 0:
        return "0"
    if abs(number) >= 1e5 or abs(number) < 1e-3:
        return f"{number:.3e}"
    return f"{number:.4g}"


def _fmt_p(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    if number < 0.0001:
        return "<0.0001"
    return f"{number:.4f}"


def _widths(weights: list[float]) -> list[float]:
    total = float(sum(weights))
    return [_CONTENT_W * weight / total for weight in weights]


def _make_table(
    header: list[str],
    rows: list[list[Any]],
    weights: list[float],
    *,
    aligns: list[str],
    styles: dict[str, ParagraphStyle],
    small: bool = False,
    header_aligns: list[str] | None = None,
) -> Table:
    h_aligns = header_aligns or aligns
    cell_prefix = "tdsm" if small else "td"
    formatted_header = [
        Paragraph(_esc(cell), styles[f"th_{align}"])
        for cell, align in zip(header, h_aligns)
    ]
    formatted_rows: list[list[Paragraph]] = []
    for row in rows:
        formatted_rows.append(
            [
                cell if isinstance(cell, Paragraph) else Paragraph(_esc(cell), styles[f"{cell_prefix}_{align}"])
                for cell, align in zip(row, aligns)
            ]
        )
    table = Table(
        [formatted_header, *formatted_rows],
        colWidths=_widths(weights),
        repeatRows=1,
        hAlign="LEFT",
    )
    commands: list[tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.2),
        ("TOPPADDING", (0, 0), (-1, 0), 4.0),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 4.0),
        ("TOPPADDING", (0, 1), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 2.8),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, _LINE),
        ("BOX", (0, 0), (-1, -1), 0.35, _LINE),
    ]
    for row_index in range(1, len(formatted_rows) + 1):
        commands.append(
            ("BACKGROUND", (0, row_index), (-1, row_index), _PALE if row_index % 2 == 0 else _WHITE)
        )
    table.setStyle(TableStyle(commands))
    return table


def _section(number: int, heading: str, styles: dict[str, ParagraphStyle]) -> Paragraph:
    return Paragraph(
        f'<font color="#1F7F84" size="9">{number:02d}</font>&nbsp;&nbsp;{_esc(heading)}',
        styles["section"],
    )


def _fig_to_png(fig: Figure) -> io.BytesIO:
    FigureCanvasAgg(fig)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=165, bbox_inches="tight", pad_inches=0.07, facecolor="white")
    buffer.seek(0)
    return buffer


def _image_flowable(buffer: io.BytesIO, max_width: float = _CONTENT_W) -> Image:
    buffer.seek(0)
    reader = ImageReader(buffer)
    width_px, height_px = reader.getSize()
    width = max_width
    height = width * height_px / width_px
    buffer.seek(0)
    return Image(buffer, width=width, height=height)


def _selected_plot_groups(context: dict[str, Any]) -> tuple[list[str], dict[str, str], int]:
    groups: pd.Series | None = context["group_values"]
    if groups is None:
        return [], {}, 0
    order: list[str] = context["group_order"]
    counts = groups.value_counts()
    chosen = sorted(
        order,
        key=lambda label: (-int(counts.get(label, 0)), order.index(label)),
    )[: context["max_groups_in_plot"]]
    chosen_set = set(chosen)
    selected = [label for label in order if label in chosen_set]
    color_map = {
        label: _PALETTE[index % len(_PALETTE)] for index, label in enumerate(order) if label in chosen_set
    }
    return selected, color_map, len(order) - len(selected)


def _no_data(ax: Any) -> None:
    ax.set_axis_off()
    ax.text(0.5, 0.5, "No finite observations", ha="center", va="center", color="#647786", fontsize=8)


def _kde_curve(ax: Any, values: np.ndarray, color: str, *, linewidth: float = 1.3) -> bool:
    if len(values) < 3 or float(np.ptp(values)) <= 0:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kde = gaussian_kde(values)
        xs = np.linspace(float(np.min(values)), float(np.max(values)), 180)
        ys = np.asarray(kde(xs), dtype=float)
        if np.all(np.isfinite(ys)):
            ax.plot(xs, ys, color=color, linewidth=linewidth)
            return True
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return False
    return False


def _hist_edges(values: np.ndarray, bins: int | str) -> np.ndarray:
    try:
        edges = np.asarray(np.histogram_bin_edges(values, bins=bins), dtype=float)
    except (ValueError, TypeError):
        edges = np.array([], dtype=float)
    if edges.size < 2 or not np.all(np.isfinite(edges)) or edges[-1] <= edges[0]:
        value = float(np.min(values))
        edges = np.linspace(value - 0.5, value + 0.5, 11)
    return edges


def _histogram_pages(context: dict[str, Any]) -> list[io.BytesIO]:
    outcomes: list[str] = context["outcomes"]
    arrays: dict[str, np.ndarray] = context["arrays"]
    groups: pd.Series | None = context["group_values"]
    selected_groups, group_colors, _ = _selected_plot_groups(context)
    group_array = groups.to_numpy() if groups is not None else None
    buffers: list[io.BytesIO] = []
    with matplotlib.rc_context(_PLOT_RC):
        for start in range(0, len(outcomes), 4):
            batch = outcomes[start : start + 4]
            cols = 2 if len(batch) > 1 else 1
            rows = int(math.ceil(len(batch) / cols))
            fig = Figure(figsize=(7.0, max(2.7, 2.55 * rows + 0.35)), dpi=165)
            FigureCanvasAgg(fig)
            axes = fig.subplots(rows, cols, squeeze=False)
            for index, variable in enumerate(batch):
                ax = axes[index // cols][index % cols]
                title = context["display_names"][variable]
                values = arrays[variable]
                if groups is not None:
                    data_by_group = [
                        values[(group_array == label) & np.isfinite(values)] for label in selected_groups
                    ]
                    nonempty = [(label, data) for label, data in zip(selected_groups, data_by_group) if len(data)]
                    if not nonempty:
                        _no_data(ax)
                    else:
                        all_shown = np.concatenate([data for _, data in nonempty])
                        edges = _hist_edges(all_shown, context["bins"])
                        for label, data in nonempty:
                            color = group_colors[label]
                            ax.hist(
                                data,
                                bins=edges,
                                density=True,
                                alpha=0.27,
                                color=color,
                                edgecolor="white",
                                linewidth=0.45,
                                label=textwrap.shorten(label, width=23, placeholder="…"),
                            )
                            if context["show_kde"]:
                                _kde_curve(ax, data, color)
                        ax.legend(frameon=False, loc="best", handlelength=1.4, borderaxespad=0.25)
                else:
                    clean = _finite_values(values)
                    if len(clean) == 0:
                        _no_data(ax)
                    else:
                        edges = _hist_edges(clean, context["bins"])
                        ax.hist(
                            clean,
                            bins=edges,
                            density=True,
                            alpha=0.80,
                            color=_PRIMARY,
                            edgecolor="white",
                            linewidth=0.55,
                        )
                        if context["show_kde"]:
                            _kde_curve(ax, clean, "#0E4B60", linewidth=1.4)
                        mean = float(np.mean(clean))
                        median = float(np.median(clean))
                        ax.axvline(mean, color="#C59322", linewidth=1.2, linestyle="--", label="Mean")
                        ax.axvline(median, color="#7B679A", linewidth=1.2, linestyle=":", label="Median")
                        ax.legend(frameon=False, loc="best", handlelength=1.4, borderaxespad=0.25)
                ax.set_title(textwrap.fill(str(title), width=40), loc="left", pad=6, fontsize=8.8)
                ax.grid(axis="y", color="#E5ECEF", linewidth=0.55)
                ax.set_axisbelow(True)
                ax.set_ylabel("Density", fontsize=7.3)
                ax.tick_params(length=2.5, width=0.6)
            for index in range(len(batch), rows * cols):
                axes[index // cols][index % cols].set_axis_off()
            fig.subplots_adjust(left=0.09, right=0.985, top=0.90, bottom=0.10, hspace=0.54, wspace=0.22)
            buffers.append(_fig_to_png(fig))
            fig.clear()
    return buffers


def _finite_values(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def _boxplot_pages(context: dict[str, Any]) -> list[io.BytesIO]:
    outcomes: list[str] = context["outcomes"]
    arrays: dict[str, np.ndarray] = context["arrays"]
    groups: pd.Series | None = context["group_values"]
    selected_groups, group_colors, _ = _selected_plot_groups(context)
    group_array = groups.to_numpy() if groups is not None else None
    buffers: list[io.BytesIO] = []
    with matplotlib.rc_context(_PLOT_RC):
        for start in range(0, len(outcomes), 4):
            batch = outcomes[start : start + 4]
            cols = 2 if len(batch) > 1 else 1
            rows = int(math.ceil(len(batch) / cols))
            fig = Figure(figsize=(7.0, max(2.75, 2.62 * rows + 0.35)), dpi=165)
            FigureCanvasAgg(fig)
            axes = fig.subplots(rows, cols, squeeze=False)
            for index, variable in enumerate(batch):
                ax = axes[index // cols][index % cols]
                title = context["display_names"][variable]
                values = arrays[variable]
                if groups is not None:
                    items = [
                        (label, values[(group_array == label) & np.isfinite(values)])
                        for label in selected_groups
                    ]
                    items = [(label, data) for label, data in items if len(data)]
                else:
                    clean = _finite_values(values)
                    items = [("All observations", clean)] if len(clean) else []
                if not items:
                    _no_data(ax)
                else:
                    labels = [label for label, _ in items]
                    data = [array for _, array in items]
                    colors_list = (
                        [group_colors[label] for label in labels] if groups is not None else [_PRIMARY]
                    )
                    bp = ax.boxplot(
                        data,
                        positions=list(range(1, len(items) + 1)),
                        widths=0.56,
                        patch_artist=True,
                        showmeans=True,
                        showfliers=True,
                        medianprops={"color": "#142B3B", "linewidth": 1.1},
                        meanprops={
                            "marker": "D",
                            "markerfacecolor": "#F3C969",
                            "markeredgecolor": "#142B3B",
                            "markersize": 3.7,
                        },
                        whiskerprops={"color": "#5A7484", "linewidth": 0.8},
                        capprops={"color": "#5A7484", "linewidth": 0.8},
                        flierprops={
                            "marker": "o",
                            "markerfacecolor": "none",
                            "markeredgecolor": "#728594",
                            "markersize": 2.4,
                            "alpha": 0.65,
                        },
                    )
                    for patch, color in zip(bp["boxes"], colors_list):
                        patch.set_facecolor(to_rgba(color, 0.24))
                        patch.set_edgecolor(color)
                        patch.set_linewidth(1.05)
                    for position, array, color in zip(range(1, len(items) + 1), data, colors_list):
                        offsets = np.linspace(-0.12, 0.12, len(array)) if len(array) > 1 else np.zeros(1)
                        ax.scatter(
                            position + offsets,
                            array,
                            s=5.2,
                            color=color,
                            alpha=0.42,
                            linewidths=0,
                            zorder=3,
                        )
                    ax.set_xticks(list(range(1, len(items) + 1)))
                    wrapped = [textwrap.fill(label, 12) for label in labels]
                    rotate = 22 if (len(items) > 2 or any(len(label) > 7 for label in labels)) else 0
                    ax.set_xticklabels(wrapped, rotation=rotate, ha="right" if rotate else "center", fontsize=6.8)
                ax.set_title(textwrap.fill(str(title), width=40), loc="left", pad=6, fontsize=8.8)
                ax.set_ylabel("Value", fontsize=7.3)
                ax.grid(axis="y", color="#E5ECEF", linewidth=0.55)
                ax.set_axisbelow(True)
                ax.tick_params(length=2.5, width=0.6)
            for index in range(len(batch), rows * cols):
                axes[index // cols][index % cols].set_axis_off()
            fig.subplots_adjust(left=0.09, right=0.985, top=0.90, bottom=0.15, hspace=0.62, wspace=0.22)
            buffers.append(_fig_to_png(fig))
            fig.clear()
    return buffers


def _heatmap_png(context: dict[str, Any]) -> tuple[io.BytesIO | None, str]:
    outcomes: list[str] = context["outcomes"]
    limit = context["max_heatmap_variables"]
    corr_columns = outcomes[:limit]
    note = ""
    if len(outcomes) > limit:
        note = f"Heatmap shows the first {limit} of {len(outcomes)} numeric outcomes."
    if len(corr_columns) < 2:
        return None, "A correlation heatmap requires at least two numeric outcomes."
    arrays: dict[str, np.ndarray] = context["arrays"]
    frame = pd.DataFrame({column: arrays[column] for column in corr_columns})
    method = context["correlation_method"]
    corr = frame.corr(method=method)
    matrix = corr.to_numpy(dtype=float)
    off_diagonal = matrix[~np.eye(len(corr_columns), dtype=bool)]
    if not np.any(np.isfinite(off_diagonal)):
        return None, "No correlation coefficient could be computed from pairs of complete observations."
    n = len(corr_columns)
    side = max(5.9, 4.5 + 0.29 * n)
    with matplotlib.rc_context(_PLOT_RC):
        fig = Figure(figsize=(side, side), dpi=165)
        FigureCanvasAgg(fig)
        ax = fig.add_axes([0.30, 0.26, 0.56, 0.62])
        cmap = colormaps["RdBu_r"].with_extremes(bad="#E7EDF1")
        image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=-1.0, vmax=1.0, aspect="equal")
        for row in range(n):
            for col in range(n):
                value = matrix[row, col]
                if not math.isfinite(value):
                    label = "—"
                    color = "#4A5B67"
                else:
                    label = f"{value:.2f}"
                    color = "white" if abs(value) > 0.58 else "#172B3A"
                ax.text(
                    col,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=7.2 if n <= 9 else 6.1,
                    color=color,
                )
        names = [
            textwrap.fill(context["display_names"][column], width=18) for column in corr_columns
        ]
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(names, rotation=35, ha="right", rotation_mode="anchor", fontsize=7.0 if n <= 9 else 6.2)
        ax.set_yticklabels(names, fontsize=7.0 if n <= 9 else 6.2)
        ax.set_title(
            f"{method.capitalize()} correlation",
            loc="left",
            fontsize=11,
            pad=14,
        )
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("Correlation coefficient", fontsize=7.4)
        colorbar.ax.tick_params(labelsize=6.8, length=2)
        colorbar.outline.set_visible(False)
        buffer = _fig_to_png(fig)
        fig.clear()
    return buffer, note


def _comparison_table(
    comparisons: pd.DataFrame,
    styles: dict[str, ParagraphStyle],
    display_names: dict[str, str],
) -> Table:
    header = ["ID", "Outcome", "Groups", "Test", "n", "Statistic", "p", "p adj", "Effect size", "Status"]
    rows: list[list[Any]] = []
    for record in comparisons.itertuples(index=False):
        is_paired = record.test in {"paired_t", "wilcoxon"}
        n_text = f"{int(record.n_pairs)} pairs" if is_paired and math.isfinite(record.n_pairs) else f"{int(record.n_total)}"
        outcome_text = (
            "Wide columns"
            if record.outcome == "(wide)"
            else display_names.get(record.outcome, str(record.outcome))
        )
        groups_text = " vs ".join(record.groups)
        effect_value = _fmt_num(record.effect_size)
        effect_label = _EFFECT_PDF_LABELS.get(record.effect_size_type, record.effect_size_type)
        effect_cell = Paragraph(
            f"<b>{_esc(effect_value)}</b><br/>"
            f'<font color="#5B6F7D" size="5.7">{_esc(effect_label)}</font>',
            styles["tdsm_left"],
        )
        p_adjusted = _fmt_p(record.p_adjusted)
        if record.significant:
            p_adjusted_cell = Paragraph(
                f"<b>{_esc(p_adjusted)} *</b>", styles["tdsm_right"]
            )
        else:
            p_adjusted_cell = Paragraph(_esc(p_adjusted), styles["tdsm_right"])
        rows.append(
            [
                str(int(record.comparison_id)),
                outcome_text,
                groups_text,
                _TEST_PDF_LABELS.get(record.test, record.test),
                n_text,
                _fmt_num(record.statistic),
                _fmt_p(record.p_value),
                p_adjusted_cell,
                effect_cell,
                "OK" if record.status == "ok" else "Not estimable",
            ]
        )
    h_aligns = ["center", "left", "left", "left", "right", "right", "right", "right", "left", "left"]
    return _make_table(
        header,
        rows,
        [0.34, 1.1, 1.38, 0.98, 0.62, 0.72, 0.64, 0.70, 1.24, 0.73],
        aligns=h_aligns,
        styles=styles,
        small=True,
    )


def _decorate(canvas: Any, doc: Any, *, fonts: dict[str, str], title: str) -> None:
    canvas.saveState()
    canvas.setStrokeColor(_LINE)
    canvas.setLineWidth(0.5)
    canvas.line(_LEFT, 19.5 * mm, _PAGE_W - _RIGHT, 19.5 * mm)
    canvas.setFont(fonts["regular"], 6.8)
    canvas.setFillColor(_MUTED)
    short_title = title if len(title) <= 72 else title[:71] + "…"
    canvas.drawString(_LEFT, 14 * mm, f"{short_title}  |  bioformulas statistical report")
    canvas.drawRightString(_PAGE_W - _RIGHT, 14 * mm, f"Page {doc.page}")
    canvas.restoreState()


_TEST_METHOD_TEXT = {
    "student_t": (
        "Student's t-test compares two independent means assuming equal population variances "
        "and approximately normal data within groups (or sufficiently large samples)."
    ),
    "welch_t": (
        "Welch's t-test compares two independent means without assuming equal variances; "
        "it is the default for two unpaired groups. Independence within and between groups is still required."
    ),
    "paired_t": (
        "The paired t-test compares within-pair differences and assumes those differences are "
        "approximately normal and independent across pairs. Pairing with group_column requires pair_column."
    ),
    "mann_whitney": (
        "The Mann-Whitney U test is a rank-based comparison of two independent samples. "
        "It tests stochastic dominance / a location shift under equal-shape assumptions when distributions differ."
    ),
    "wilcoxon": (
        "The Wilcoxon signed-rank test compares paired differences by rank and assumes "
        "symmetric differences (and independent pairs). It ignores zero differences using SciPy's 'wilcox' zero method."
    ),
    "anova": (
        "One-way ANOVA compares means across at least two independent groups and assumes "
        "approximately normal residuals and equal variances. A significant omnibus result does not identify which groups differ."
    ),
    "welch_anova": (
        "Welch's ANOVA compares independent group means without assuming equal variances; "
        "it assumes approximately normal data within groups. A significant omnibus result does not identify which groups differ."
    ),
    "kruskal": (
        "The Kruskal-Wallis test is a rank-based omnibus test across independent groups. "
        "It does not require normality but assumes comparable distribution shapes if interpreted as a median shift."
    ),
}


def render_pdf(path: Path, context: dict[str, Any]) -> int:
    """Render the report to ``path`` and return the number of PDF pages."""
    from ._version import __version__

    fonts = _register_fonts()
    styles = _styles(fonts)
    metadata: dict[str, Any] = context["metadata"]
    title: str = context["title"]
    author: str = context["author"]
    generated_at = context["generated_at"]
    alpha = context["alpha"]
    correction = context["correction"]
    alternatives = context["alternative"]
    comparisons: pd.DataFrame = context["comparisons"]
    images_to_keep_alive: list[io.BytesIO] = []

    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=_LEFT,
        rightMargin=_RIGHT,
        topMargin=_TOP,
        bottomMargin=_BOTTOM,
        title=title,
        author=author,
        subject="Descriptive statistics, hypothesis tests, and exploratory charts",
        creator=f"bioformulas {__version__}",
    )
    story: list[Any] = []

    # Cover / identity block
    story.append(Paragraph("BIOFORMULAS&nbsp;&nbsp;/&nbsp;&nbsp;STATISTICAL REPORT", styles["eyebrow"]))
    story.append(_para(title, styles["title"]))
    generated_text = generated_at.strftime("%Y-%m-%d %H:%M %Z")
    subtitle = (
        f"Generated {generated_text}  ·  {metadata['n_rows']:,} observations  ·  "
        f"{metadata['n_outcomes']} numeric outcome{'s' if metadata['n_outcomes'] != 1 else ''}"
    )
    story.append(_para(subtitle, styles["subtitle"]))
    story.append(HRFlowable(width="100%", thickness=1.0, color=_LINE, spaceBefore=2, spaceAfter=9))
    group_text = (
        f" Groups are defined by '{context['group_column']}'."
        if context["group_column"] is not None
        else " No grouping column was supplied; summaries describe all rows together."
    )
    overview_text = (
        "This report profiles the selected numeric outcomes with descriptive statistics "
        "and exploratory graphics."
        + (
            " Requested comparisons are reported with test statistics, raw p-values, "
            "multiplicity-adjusted p-values, and effect sizes."
            if not comparisons.empty
            else " No hypothesis tests were requested."
        )
        + group_text
        + " Missing values are handled per analysis without imputation."
    )
    story.append(_para(overview_text, styles["body"]))

    cards = [
        (f"{metadata['n_rows']:,}", "OBSERVATIONS"),
        (f"{metadata['n_outcomes']:,}", "NUMERIC OUTCOMES"),
        (str(metadata["n_groups"]) if metadata["n_groups"] is not None else "—", "GROUPS"),
        (
            f"{metadata['comparisons_completed']:,} / {metadata['comparisons_requested']:,}",
            "TESTS ESTIMABLE / REQUESTED",
        ),
    ]
    card_table = Table(
        [
            [Paragraph(_esc(label), styles["kpi_label"]) for _, label in cards],
            [Paragraph(_esc(value), styles["kpi_value"]) for value, _ in cards],
        ],
        colWidths=[_CONTENT_W / 4.0] * 4,
        hAlign="LEFT",
    )
    card_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _PALE),
                ("BOX", (0, 0), (-1, -1), 0.35, _LINE),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, _WHITE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, 0), 7),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
                ("TOPPADDING", (0, 1), (-1, 1), 0),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
            ]
        )
    )
    story.append(Spacer(1, 4))
    story.append(card_table)
    story.append(Spacer(1, 6))

    # 01 Data profile
    story.append(_section(1, "Data profile", styles))
    profile = _make_table(
        ["Report item", "Value"],
        [[label, value] for label, value in context["profile_rows"]],
        [1.55, 1.0],
        aligns=["left", "left"],
        styles=styles,
    )
    story.append(profile)

    # 02 Descriptive statistics
    story.append(_section(2, "Descriptive statistics", styles))
    ci_label = f"{(1.0 - alpha) * 100:g}% CI"
    summary: pd.DataFrame = context["summary"]
    summary_rows: list[list[Any]] = []
    for record in summary.itertuples(index=False):
        ci = "—" if not math.isfinite(record.ci_low) else f"[{_fmt_num(record.ci_low)}, {_fmt_num(record.ci_high)}]"
        summary_rows.append(
            [
                context["display_names"][record.variable],
                str(int(record.n)),
                str(int(record.missing)),
                _fmt_num(record.mean),
                _fmt_num(record.median),
                _fmt_num(record.sd),
                _fmt_num(record.sem),
                ci,
                _fmt_num(record.min),
                _fmt_num(record.q1),
                _fmt_num(record.q3),
                _fmt_num(record.max),
                _fmt_num(record.cv_percent),
            ]
        )
    story.append(
        _make_table(
            [
                "Variable", "n", "Missing", "Mean", "Median", "SD", "SEM", ci_label,
                "Min", "Q1", "Q3", "Max", "CV (%)",
            ],
            summary_rows,
            [1.42, 0.33, 0.72, 0.78, 0.78, 0.72, 0.65, 1.32, 0.62, 0.62, 0.62, 0.62, 0.62],
            aligns=["left", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right"],
            styles=styles,
        )
    )
    story.append(
        _para(
            "SD = sample standard deviation (n - 1 denominator). SEM = SD / sqrt(n). "
            "CI = t-distribution mean confidence interval. CV = SD / |mean| × 100; undefined for n < 2 or a zero mean. "
            "Dashes denote statistics that are undefined or have no finite observations.",
            styles["note"],
        )
    )
    group_summary: pd.DataFrame | None = context["group_summary"]
    if group_summary is not None:
        story.append(_para("Descriptive statistics by group", styles["sub"]))
        group_rows: list[list[Any]] = []
        for record in group_summary.itertuples(index=False):
            ci = "—" if not math.isfinite(record.ci_low) else f"[{_fmt_num(record.ci_low)}, {_fmt_num(record.ci_high)}]"
            group_rows.append(
                [
                    context["display_names"][record.variable],
                    record.group,
                    str(int(record.n)),
                    str(int(record.missing)),
                    _fmt_num(record.mean),
                    _fmt_num(record.median),
                    _fmt_num(record.sd),
                    ci,
                    _fmt_num(record.min),
                    _fmt_num(record.max),
                ]
            )
        story.append(
            _make_table(
                ["Variable", "Group", "n", "Missing", "Mean", "Median", "SD", ci_label, "Min", "Max"],
                group_rows,
                [1.40, 1.05, 0.35, 0.72, 0.78, 0.77, 0.67, 1.30, 0.62, 0.62],
                aligns=["left", "left", "right", "right", "right", "right", "right", "right", "right", "right"],
                styles=styles,
                small=True,
            )
        )
        story.append(
            _para(
                "Group rows summarise only the rows carrying that group label; "
                "missing group labels are excluded from group rows but remain in the overall rows. "
                "Group labels are shown as text.",
                styles["note"],
            )
        )

    # 03 Comparisons
    story.append(PageBreak())
    story.append(_section(3, "Group comparisons", styles))
    if comparisons.empty:
        story.append(
            _para(
                "No hypothesis tests were requested for this report. Descriptive summaries and charts "
                "are shown without p-values. To add comparisons, supply group levels with group_column, "
                "or column names in wide format. For example: "
                "stats_summary(df, group_column='treatment', comparisons=['control', 'drug'], test='welch_t', output='report.pdf').",
                styles["body"],
            )
        )
    else:
        n_requested = len(comparisons)
        n_completed = int((comparisons["status"] == "ok").sum())
        intro = (
            f"{n_completed} of {n_requested} requested comparison{'s' if n_requested != 1 else ''} "
            f"{'were' if n_completed != 1 else 'was'} estimable. "
            f"The significance threshold is alpha = {alpha:g}; the alternative is {alternatives}. "
            f"p-adjusted values use {_CORRECTION_PDF_LABELS.get(correction, correction)}."
        )
        story.append(_para(intro, styles["body"]))
        story.append(_comparison_table(comparisons, styles, context["display_names"]))
        story.append(
            _para(
                f"* Adjusted p < {alpha:g}. Raw p-values are uncorrected; p adj is the multiplicity-adjusted value "
                "used for the significance flag. Effect sizes are descriptive and their signs follow the order of groups shown "
                "(first minus second for t tests and Cohen's d; rank-biserial directions for rank tests). "
                "A non-estimable comparison is retained in the table for transparency and is excluded from the correction family.",
                styles["note"],
            )
        )
        note_records = comparisons.loc[comparisons["notes"].astype(str).str.len() > 0]
        if not note_records.empty:
            story.append(_para("Comparison notes", styles["sub"]))
            for record in note_records.itertuples(index=False):
                label = (
                    "Wide columns"
                    if record.outcome == "(wide)"
                    else context["display_names"].get(record.outcome, record.outcome)
                )
                story.append(
                    _para(
                        f"{int(record.comparison_id)}. {label}; {' vs '.join(record.groups)} — {record.notes}",
                        styles["note"],
                    )
                )

    # 04 Charts
    story.append(PageBreak())
    story.append(_section(4, "Visual profile", styles))
    plot_types: tuple[str, ...] = context["plot_types"]
    if not plot_types:
        story.append(
            _para(
                "No chart types were selected (plot_types was empty). The report contains tables and methods only.",
                styles["body"],
            )
        )
    selected_groups, _, omitted_groups = _selected_plot_groups(context)
    group_plot_note = ""
    if context["group_values"] is not None and omitted_groups > 0:
        group_plot_note = (
            f" Grouped charts show the {len(selected_groups)} most populous groups; "
            f"{omitted_groups} other group(s) remain in the tables and any requested tests."
        )
    if "histogram" in plot_types:
        hist_intro = _para(
            "Distributions — histograms use density scaling so groups can be compared within a panel. "
            "For ungrouped panels, dashed and dotted vertical lines mark the mean and median. "
            + (
                "Kernel density curves are descriptive smoothing aids, not fitted distributions, and are drawn only when a group has at least three values and non-zero range. "
                if context["show_kde"]
                else "Kernel density curves are disabled. "
            )
            + group_plot_note
            + " Every selected numeric outcome is shown.",
            styles["body"],
        )
        buffers = _histogram_pages(context)
        images_to_keep_alive.extend(buffers)
        for index, buffer in enumerate(buffers):
            image = _image_flowable(buffer)
            if index == 0:
                story.append(KeepTogether([hist_intro, Paragraph("Histograms", styles["sub"]), image]))
            else:
                story.append(image)
            story.append(Spacer(1, 4))
    if "boxplot" in plot_types:
        box_intro = _para(
            "Box plots — the center line is the median, the diamond is the mean, the box spans the first to third quartiles, "
            "whiskers extend to 1.5 times the interquartile range, and individual points are overlaid with small horizontal jitter."
            + group_plot_note,
            styles["body"],
        )
        buffers = _boxplot_pages(context)
        images_to_keep_alive.extend(buffers)
        for index, buffer in enumerate(buffers):
            image = _image_flowable(buffer)
            if index == 0:
                story.append(KeepTogether([box_intro, Paragraph("Box plots", styles["sub"]), image]))
            else:
                story.append(image)
            story.append(Spacer(1, 4))
    if "correlation" in plot_types:
        buffer, heatmap_note = _heatmap_png(context)
        if buffer is None:
            story.append(Paragraph("Correlation structure", styles["sub"]))
            story.append(_para(heatmap_note, styles["body"]))
        else:
            images_to_keep_alive.append(buffer)
            heat_intro = _para(
                f"Correlation structure — {context['correlation_method'].capitalize()} correlations use pairwise complete observations; "
                "the sample size can therefore differ from cell to cell. The color scale is fixed from -1 to +1. "
                + (heatmap_note + " " if heatmap_note else "")
                + "Correlation describes linear (Pearson) or monotone (Spearman/Kendall) association and does not establish causation.",
                styles["body"],
            )
            story.append(
                KeepTogether(
                    [heat_intro, Paragraph("Correlation heatmap", styles["sub"]), _image_flowable(buffer)]
                )
            )

    # 05 Methods and interpretation
    story.append(PageBreak())
    story.append(_section(5, "Methods and interpretation", styles))
    story.append(_para("How to read this report", styles["sub"]))
    general_notes = [
        (
            "Descriptive statistics use only finite values for each outcome. Missing values are never imputed; "
            "each test uses the observations available for that comparison and outcome. "
            + (
                "Infinite outcome values were converted to missing before analysis."
                if metadata["dropped_nonfinite"] > 0
                else "No infinite outcome values were detected in the selected outcomes."
            )
        ),
        (
            "Confidence intervals cover the mean at the stated level using the t distribution with n - 1 degrees of freedom. "
            "They describe precision of the mean, not a prediction interval or a comparison interval."
        ),
        (
            "Units are presentation labels only. Numeric values are not converted between units by stats_summary; "
            "convert every outcome to a common unit before comparing columns or computing statistics across them."
        ),
        (
            "Box plot whiskers use Tukey's 1.5 × interquartile range rule and individual observations are overlaid; "
            "histograms and kernel curves are exploratory views of the sample, not formal normality tests."
        ),
        (
            "All p-values depend on the chosen test and its assumptions. A non-significant result is not evidence of equivalence; "
            "a significant result is not proof of causation or of practical importance. Effect sizes and study design should be interpreted alongside p-values."
        ),
    ]
    if not comparisons.empty:
        used_tests = list(dict.fromkeys(comparisons["test"].tolist()))
        for test in used_tests:
            if test in _TEST_METHOD_TEXT:
                general_notes.append(_TEST_METHOD_TEXT[test])
        general_notes.append(
            "Multiple comparisons: " + _CORRECTION_PDF_LABELS.get(correction, correction) + ". "
            "The correction is applied across all estimable comparisons in this report only; it does not account for tests, outcomes, or analyses not included here."
        )
        general_notes.append(
            "Effect sizes: Cohen's d uses the pooled within-group standard deviation for independent t-tests; paired d_z uses the standard deviation of within-pair differences. "
            "Rank-biserial correlations are computed from ranks or U statistics with positive values indicating the first group/difference tends to be larger. "
            "Eta squared is the between-group sum-of-squares fraction for ANOVA models; epsilon squared is the rank-based Kruskal-Wallis effect size."
        )
    else:
        general_notes.append(
            "Default choices if tests are added: Welch's t-test for two unpaired groups and one-way ANOVA for three or more groups; "
            "paired=True selects a paired t-test for two groups. Explicit test names, alpha, alternative, and correction can be supplied."
        )
    for text in general_notes:
        story.append(Paragraph("•&nbsp;&nbsp;" + _esc(text), styles["bullet"]))
    story.append(Spacer(1, 5))
    story.append(HRFlowable(width="100%", thickness=0.6, color=_LINE, spaceBefore=2, spaceAfter=5))
    story.append(
        _para(
            f"Generated by bioformulas {__version__}. This report is an exploratory analysis of the supplied data, "
            "not a substitute for a prespecified analysis plan, a formal power analysis, or domain-specific clinical or regulatory guidance.",
            styles["note"],
        )
    )

    doc.build(
        story,
        onFirstPage=lambda canvas, document: _decorate(
            canvas, document, fonts=fonts, title=title
        ),
        onLaterPages=lambda canvas, document: _decorate(
            canvas, document, fonts=fonts, title=title
        ),
    )
    return int(doc.page)
