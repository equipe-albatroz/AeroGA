"""Native interactive PyQtGraph renderers for Scatter, Boxplot, Histogram, Parallel Curves, and Sensitivity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPicture, QPen

from AeroGA.GUI.theme import PALETTE


def _apply_plot_theme(
    plot: pg.PlotItem,
    layout_widget: pg.GraphicsLayoutWidget,
    title: str,
    left_label: str,
    bottom_label: str,
    light_mode: bool = False,
) -> tuple[str, str]:
    """Style a PlotItem inside a GraphicsLayoutWidget; return (bg_hex, fg_hex)."""
    bg = "#FFFFFF" if light_mode else PALETTE["bg_plot_dark"]
    fg = "#0F172A" if light_mode else PALETTE["text_primary"]
    axis_color = "#334155" if light_mode else "#3B5278"
    grid_alpha = 0.25 if light_mode else 0.20

    layout_widget.setBackground(bg)
    plot.showGrid(x=True, y=True, alpha=grid_alpha)
    plot.setTitle(title, color=fg, size="11pt")

    label_style = {"color": fg, "font-size": "10pt"}
    plot.setLabel("left", left_label, **label_style)
    plot.setLabel("bottom", bottom_label, **label_style)

    tick_font = QFont("Segoe UI", 9)
    for name in ("left", "bottom", "top", "right"):
        ax = plot.getAxis(name)
        if ax is not None:
            ax.setPen(pg.mkPen(color=axis_color, width=1))
            ax.setTextPen(pg.mkPen(color=fg))
            ax.setStyle(tickFont=tick_font)

    return bg, fg


def _get_colormap(name: str = "viridis") -> pg.ColorMap:
    """Safely fetch a PyQtGraph colormap with fallback."""
    try:
        cmap = pg.colormap.get(name)
        if cmap is not None:
            return cmap
    except Exception:
        pass
    return pg.ColorMap(
        pos=np.array([0.0, 0.5, 1.0]),
        color=np.array([[16, 185, 129, 255], [56, 189, 248, 255], [239, 68, 68, 255]]),
    )


def _add_colorbar(
    layout_widget: pg.GraphicsLayoutWidget,
    cmap: pg.ColorMap,
    vmin: float,
    vmax: float,
    label: str,
    fg_hex: str,
) -> None:
    """Attach a vertical ColorBarItem to the right column of ``layout_widget``."""
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return
    if vmax <= vmin:
        vmax = vmin + 1e-6

    cb = pg.ColorBarItem(
        values=(vmin, vmax),
        colorMap=cmap,
        label=label,
        interactive=False,
        width=18,
    )
    axis = cb.getAxis("right")
    if axis is not None:
        axis.setTextPen(pg.mkPen(fg_hex))
        axis.setPen(pg.mkPen(fg_hex))
    layout_widget.addItem(cb, row=0, col=1)


class _BoxWhiskerItem(pg.GraphicsObject):
    """Custom vector GraphicsObject drawing crisp boxplots (Q1-Q3, median, whiskers, caps)."""

    def __init__(
        self,
        stats: list[dict],
        box_fill: QColor,
        box_border: QColor,
        median_color: QColor,
        whisker_color: QColor,
        box_width: float = 0.48,
    ) -> None:
        super().__init__()
        self._stats = stats
        self._box_fill = box_fill
        self._box_border = box_border
        self._median_color = median_color
        self._whisker_color = whisker_color
        self._box_width = box_width
        self._picture = QPicture()
        self._bounds = QRectF(0, 0, 1, 1)
        self._generate_picture()

    def _generate_picture(self) -> None:
        painter = QPainter(self._picture)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        half_w = self._box_width / 2.0
        cap_w = self._box_width * 0.28

        min_y, max_y = float("inf"), float("-inf")
        min_x, max_x = float("inf"), float("-inf")

        for s in self._stats:
            x = float(s["x"])
            q1, med, q3 = float(s["q1"]), float(s["med"]), float(s["q3"])
            w_lo, w_hi = float(s["w_lo"]), float(s["w_hi"])

            min_x = min(min_x, x - half_w)
            max_x = max(max_x, x + half_w)
            min_y = min(min_y, w_lo, q1)
            max_y = max(max_y, w_hi, q3)

            # Whiskers & caps
            w_pen = QPen(self._whisker_color, 1.5)
            w_pen.setCosmetic(True)
            painter.setPen(w_pen)
            painter.drawLine(QPointF(x, q3), QPointF(x, w_hi))
            painter.drawLine(QPointF(x, q1), QPointF(x, w_lo))
            painter.drawLine(QPointF(x - cap_w, w_hi), QPointF(x + cap_w, w_hi))
            painter.drawLine(QPointF(x - cap_w, w_lo), QPointF(x + cap_w, w_lo))

            # IQR Box
            b_pen = QPen(self._box_border, 1.8)
            b_pen.setCosmetic(True)
            painter.setPen(b_pen)
            painter.setBrush(QBrush(self._box_fill))
            rect = QRectF(x - half_w, q1, self._box_width, max(q3 - q1, 1e-9))
            painter.drawRect(rect)

            # Median bar
            m_pen = QPen(self._median_color, 2.6)
            m_pen.setCosmetic(True)
            painter.setPen(m_pen)
            painter.drawLine(QPointF(x - half_w, med), QPointF(x + half_w, med))

        painter.end()
        if np.isfinite(min_x) and np.isfinite(min_y):
            pad_y = max(0.05 * (max_y - min_y), 1e-4)
            self._bounds = QRectF(min_x - 0.5, min_y - pad_y, (max_x - min_x) + 1.0, (max_y - min_y) + 2 * pad_y)

    def paint(self, painter, *args) -> None:
        painter.drawPicture(0, 0, self._picture)

    def boundingRect(self) -> QRectF:
        return self._bounds


def render_scatter(
    layout_widget: pg.GraphicsLayoutWidget,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str | None = None,
    colormap_name: str = "viridis",
    best_row: pd.Series | None = None,
    light_mode: bool = False,
) -> None:
    """Render an interactive 2D scatter plot with optional Z color mapping and best-point highlight."""
    layout_widget.clear()
    plot = layout_widget.addPlot(row=0, col=0)

    if df.empty or x_col not in df.columns or y_col not in df.columns:
        _apply_plot_theme(plot, layout_widget, "Scatter Plot (sem dados)", y_col, x_col, light_mode)
        return

    x = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)

    title = f"Dispersão: {y_col} vs {x_col}" + (f" (cor: {color_col})" if color_col else "")
    _, fg = _apply_plot_theme(plot, layout_widget, title, y_col, x_col, light_mode)

    if not np.any(mask):
        return

    x_v, y_v = x[mask], y[mask]

    if color_col and color_col in df.columns:
        z = pd.to_numeric(df[color_col], errors="coerce").to_numpy(dtype=float)[mask]
        finite_z = np.isfinite(z)
        x_v, y_v, z_v = x_v[finite_z], y_v[finite_z], z[finite_z]
        if z_v.size == 0:
            return
        cmap = _get_colormap(colormap_name)
        vmin, vmax = float(np.min(z_v)), float(np.max(z_v))
        norm = (z_v - vmin) / (vmax - vmin) if vmax > vmin else np.full_like(z_v, 0.5)
        rgba = cmap.map(norm, mode="byte")
        rgba[:, 3] = 210
        brushes = [pg.mkBrush(int(r), int(g), int(b), int(a)) for r, g, b, a in rgba]
        scatter = pg.ScatterPlotItem(x=x_v, y=y_v, size=8, brush=brushes, pen=pg.mkPen(None))
        plot.addItem(scatter)
        _add_colorbar(layout_widget, cmap, vmin, vmax, color_col, fg)
    else:
        brush = pg.mkBrush(56, 189, 248, 185) if not light_mode else pg.mkBrush(77, 131, 163, 195)
        scatter = pg.ScatterPlotItem(x=x_v, y=y_v, size=8, brush=brush, pen=pg.mkPen(None))
        plot.addItem(scatter)

    # Highlight Best Individual
    if best_row is not None and x_col in best_row and y_col in best_row:
        bx, by = float(best_row[x_col]), float(best_row[y_col])
        if np.isfinite(bx) and np.isfinite(by):
            best_marker = pg.ScatterPlotItem(
                x=[bx],
                y=[by],
                size=16,
                symbol="star",
                brush=pg.mkBrush("#10B981"),
                pen=pg.mkPen("#FFFFFF" if not light_mode else "#0F172A", width=1.6),
                name="Melhor Indivíduo",
            )
            plot.addItem(best_marker)

    plot.autoRange()


def render_boxplot(
    layout_widget: pg.GraphicsLayoutWidget,
    df: pd.DataFrame,
    var_cols: list[str],
    min_values: list | None = None,
    max_values: list | None = None,
    all_var_names: list[str] | None = None,
    normalized: bool = True,
    light_mode: bool = False,
) -> None:
    """Render vertical boxplots for selected variables (normalized [0,1] or physical scale)."""
    layout_widget.clear()
    plot = layout_widget.addPlot(row=0, col=0)

    y_label = "Valor Normalizado [0, 1]" if normalized else "Valor Real"
    title = "Boxplot — Dispersão das Variáveis" + (" (Normalizado)" if normalized else " (Escala Real)")
    _, fg = _apply_plot_theme(plot, layout_widget, title, y_label, "Variáveis", light_mode)

    cols = [c for c in var_cols if c in df.columns]
    if df.empty or not cols:
        return

    bounds_map: dict[str, tuple[float, float]] = {}
    if all_var_names and min_values and max_values:
        for name, lo, hi in zip(all_var_names, min_values, max_values):
            bounds_map[name] = (float(lo), float(hi))

    stats_list: list[dict] = []
    outlier_x: list[float] = []
    outlier_y: list[float] = []
    ticks: list[tuple[int, str]] = []

    for idx, col in enumerate(cols):
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue

        if normalized:
            if col in bounds_map:
                lo, hi = bounds_map[col]
            else:
                lo, hi = float(np.min(vals)), float(np.max(vals))
            vals = (vals - lo) / (hi - lo) if hi > lo else np.zeros_like(vals)

        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        iqr = q3 - q1
        lo_fence = q1 - 1.5 * iqr
        hi_fence = q3 + 1.5 * iqr
        inliers = vals[(vals >= lo_fence) & (vals <= hi_fence)]
        w_lo = float(np.min(inliers)) if inliers.size > 0 else float(q1)
        w_hi = float(np.max(inliers)) if inliers.size > 0 else float(q3)

        outliers = vals[(vals < lo_fence) | (vals > hi_fence)]
        if outliers.size > 0:
            # Cap visual outlier markers for very large datasets
            sample_out = outliers if outliers.size <= 150 else np.random.choice(outliers, 150, replace=False)
            outlier_x.extend([float(idx)] * len(sample_out))
            outlier_y.extend(sample_out.tolist())

        stats_list.append({"x": idx, "q1": q1, "med": med, "q3": q3, "w_lo": w_lo, "w_hi": w_hi})
        ticks.append((idx, col))

    if not stats_list:
        return

    box_item = _BoxWhiskerItem(
        stats_list,
        box_fill=QColor(77, 131, 163, 135) if not light_mode else QColor(77, 131, 163, 110),
        box_border=QColor("#38BDF8") if not light_mode else QColor("#1E3A5F"),
        median_color=QColor("#F59E0B") if not light_mode else QColor("#D97706"),
        whisker_color=QColor("#94A3B8") if not light_mode else QColor("#475569"),
    )
    plot.addItem(box_item)

    if outlier_x:
        out_scatter = pg.ScatterPlotItem(
            x=outlier_x,
            y=outlier_y,
            size=5,
            brush=pg.mkBrush(239, 68, 68, 175),
            pen=pg.mkPen(None),
        )
        plot.addItem(out_scatter)

    bottom_axis = plot.getAxis("bottom")
    bottom_axis.setTicks([ticks])
    plot.setXRange(-0.7, len(ticks) - 0.3)
    if normalized:
        plot.setYRange(-0.08, 1.08)
    else:
        plot.autoRange()


def render_histogram(
    layout_widget: pg.GraphicsLayoutWidget,
    df: pd.DataFrame,
    col: str,
    bins: int = 25,
    show_kde: bool = True,
    show_stats: bool = True,
    light_mode: bool = False,
) -> None:
    """Render an interactive histogram with optional KDE overlay and mean/median lines."""
    layout_widget.clear()
    plot = layout_widget.addPlot(row=0, col=0)

    title = f"Histograma — {col}"
    _, fg = _apply_plot_theme(plot, layout_widget, title, "Frequência", col, light_mode)

    if df.empty or col not in df.columns:
        return

    vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return

    counts, edges = np.histogram(vals, bins=max(3, int(bins)))
    widths = np.diff(edges)
    centers = edges[:-1] + widths / 2.0

    fill_color = QColor(56, 189, 248, 150) if not light_mode else QColor(77, 131, 163, 170)
    border_color = QColor("#38BDF8") if not light_mode else QColor("#1E3A5F")
    bars = pg.BarGraphItem(
        x=centers,
        height=counts,
        width=widths * 0.92,
        brush=pg.mkBrush(fill_color),
        pen=pg.mkPen(border_color, width=1),
    )
    plot.addItem(bars)

    legend = plot.addLegend(offset=(12, 12))
    legend.setLabelTextColor(fg)

    # Optional smooth KDE scaled to histogram counts
    if show_kde and vals.size >= 5 and float(np.std(vals)) > 1e-12:
        try:
            from scipy.stats import gaussian_kde

            kde = gaussian_kde(vals)
            xs = np.linspace(float(edges[0]), float(edges[-1]), 220)
            bin_width = float(np.mean(widths))
            ys = kde(xs) * vals.size * bin_width
            plot.plot(
                xs,
                ys,
                pen=pg.mkPen("#A78BFA" if not light_mode else "#7C3AED", width=2.4),
                name="Densidade (KDE)",
            )
        except Exception:
            pass

    if show_stats:
        mean_val = float(np.mean(vals))
        med_val = float(np.median(vals))
        mean_line = pg.InfiniteLine(
            pos=mean_val,
            angle=90,
            pen=pg.mkPen("#F59E0B", width=2, style=Qt.PenStyle.DashLine),
        )
        med_line = pg.InfiniteLine(
            pos=med_val,
            angle=90,
            pen=pg.mkPen("#10B981", width=2, style=Qt.PenStyle.DotLine),
        )
        plot.addItem(mean_line)
        plot.addItem(med_line)
        # Add dummy curves for clean legend entries
        plot.plot([], [], pen=pg.mkPen("#F59E0B", width=2, style=Qt.PenStyle.DashLine), name=f"Média: {mean_val:.4g}")
        plot.plot([], [], pen=pg.mkPen("#10B981", width=2, style=Qt.PenStyle.DotLine), name=f"Mediana: {med_val:.4g}")

    plot.autoRange()


def render_parallel_coordinates(
    layout_widget: pg.GraphicsLayoutWidget,
    df: pd.DataFrame,
    var_cols: list[str],
    color_col: str = "Score",
    colormap_name: str = "viridis",
    min_values: list | None = None,
    max_values: list | None = None,
    all_var_names: list[str] | None = None,
    opacity: float = 0.45,
    top_percent: int = 100,
    objective: str = "minimize",
    best_row: pd.Series | None = None,
    light_mode: bool = False,
    metric_col: str | None = None,
) -> None:
    """Render high-speed vectorized Parallel Coordinates in PyQtGraph with ColorBar & Best highlight."""
    layout_widget.clear()
    plot = layout_widget.addPlot(row=0, col=0)

    cols = [c for c in var_cols if c in df.columns]
    has_metric_axis = False
    if metric_col and metric_col in df.columns and metric_col not in cols:
        cols.append(metric_col)
        has_metric_axis = True

    title = f"Curvas Paralelas (cor: {color_col})" + (f" · Top {top_percent}%" if top_percent < 100 else "")
    _, fg = _apply_plot_theme(plot, layout_widget, title, "Escala Normalizada [0, 1]", "Variáveis / Métrica", light_mode)

    if df.empty or len(cols) < 2:
        return

    work_df = df.copy()
    if top_percent < 100 and "fit" in work_df.columns:
        n_keep = max(1, int(round(len(work_df) * (top_percent / 100.0))))
        work_df = work_df.sort_values("fit", ascending=(objective != "maximize")).head(n_keep)

    # Cap max polylines for ultra-smooth interactivity while preserving best rows
    max_lines = 2500
    if len(work_df) > max_lines:
        work_df = work_df.sample(n=max_lines, random_state=42)

    bounds_map: dict[str, tuple[float, float]] = {}
    if all_var_names and min_values and max_values:
        for name, lo, hi in zip(all_var_names, min_values, max_values):
            bounds_map[name] = (float(lo), float(hi))

    num_axes = len(cols)
    norm_matrix = np.zeros((len(work_df), num_axes), dtype=float)
    axis_ranges: list[tuple[float, float]] = []

    for j, col in enumerate(cols):
        raw = pd.to_numeric(work_df[col], errors="coerce").to_numpy(dtype=float)
        finite = raw[np.isfinite(raw)]
        if col in bounds_map:
            lo, hi = bounds_map[col]
        elif finite.size > 0:
            lo, hi = float(np.min(finite)), float(np.max(finite))
        else:
            lo, hi = 0.0, 1.0
        axis_ranges.append((lo, hi))
        # Clamp +/-inf (e.g. Score = inf when fit == 0) onto [lo, hi] so perfect points stay plotted
        raw_clamped = np.where(np.isposinf(raw), hi, np.where(np.isneginf(raw), lo, raw))
        if hi > lo:
            norm_matrix[:, j] = np.clip((raw_clamped - lo) / (hi - lo), 0.0, 1.0)
        else:
            norm_matrix[:, j] = 0.5

    # Determine coloring vector
    if color_col in work_df.columns:
        cvals = pd.to_numeric(work_df[color_col], errors="coerce").to_numpy(dtype=float)
        c_finite = cvals[np.isfinite(cvals)]
        if c_finite.size > 0:
            c_lo, c_hi = float(np.min(c_finite)), float(np.max(c_finite))
            cvals = np.where(np.isposinf(cvals), c_hi, np.where(np.isneginf(cvals), c_lo, cvals))
    else:
        cvals = np.linspace(0.0, 1.0, len(work_df))

    valid_rows = np.all(np.isfinite(norm_matrix), axis=1) & np.isfinite(cvals)
    norm_matrix = norm_matrix[valid_rows]
    cvals = cvals[valid_rows]
    if norm_matrix.shape[0] == 0:
        return

    # Vertical axis guides + physical range labels
    axis_pen = pg.mkPen("#475569" if not light_mode else "#64748B", width=1.4)
    metric_axis_pen = pg.mkPen("#38BDF8" if not light_mode else "#0284C7", width=2.2)
    label_color = "#CBD5E1" if not light_mode else "#334155"
    metric_label_color = "#38BDF8" if not light_mode else "#0369A1"
    for j, (lo, hi) in enumerate(axis_ranges):
        is_metric = has_metric_axis and (j == num_axes - 1)
        plot.plot([j, j], [0.0, 1.0], pen=metric_axis_pen if is_metric else axis_pen)
        lbl_col = metric_label_color if is_metric else label_color
        top_txt = pg.TextItem(f"{hi:.4g}", color=lbl_col, anchor=(0.5, 1.0))
        top_txt.setPos(j, 1.03)
        bot_txt = pg.TextItem(f"{lo:.4g}", color=lbl_col, anchor=(0.5, 0.0))
        bot_txt.setPos(j, -0.03)
        plot.addItem(top_txt)
        plot.addItem(bot_txt)

    # Vectorized color-bucketed polylines
    cmap = _get_colormap(colormap_name)
    vmin, vmax = float(np.min(cvals)), float(np.max(cvals))
    c_norm = (cvals - vmin) / (vmax - vmin) if vmax > vmin else np.full_like(cvals, 0.5)

    n_buckets = 24
    alpha_byte = int(max(15, min(255, round(opacity * 255))))
    x_template = np.arange(num_axes, dtype=float)
    x_with_sep = np.append(x_template, np.nan)

    bucket_ids = np.clip((c_norm * (n_buckets - 1)).astype(int), 0, n_buckets - 1)
    for b in range(n_buckets):
        rows_b = norm_matrix[bucket_ids == b]
        if rows_b.shape[0] == 0:
            continue
        t = b / max(n_buckets - 1, 1)
        rgba = cmap.map(t, mode="byte")
        pen = pg.mkPen(QColor(int(rgba[0]), int(rgba[1]), int(rgba[2]), alpha_byte), width=1.2)
        # Concatenate polylines separated by NaN for instant single-call drawing
        xs = np.tile(x_with_sep, rows_b.shape[0])
        ys = np.hstack([rows_b, np.full((rows_b.shape[0], 1), np.nan)]).ravel()
        plot.addItem(pg.PlotCurveItem(x=xs, y=ys, pen=pen, connect="finite"))

    # Highlight Best Individual polyline
    if best_row is not None:
        best_y: list[float] = []
        ok = True
        for j, col in enumerate(cols):
            if col not in best_row:
                ok = False
                break
            val = float(best_row[col])
            lo, hi = axis_ranges[j]
            if np.isposinf(val):
                val = hi
            elif np.isneginf(val):
                val = lo
            if not np.isfinite(val):
                ok = False
                break
            best_y.append(float(np.clip((val - lo) / (hi - lo), 0.0, 1.0)) if hi > lo else 0.5)
        if ok:
            best_color = "#10B981" if not light_mode else "#059669"
            plot.plot(
                x_template,
                best_y,
                pen=pg.mkPen(best_color, width=3.2),
                symbol="o",
                symbolSize=7,
                symbolBrush=pg.mkBrush(best_color),
                symbolPen=pg.mkPen("#FFFFFF" if not light_mode else "#0F172A", width=1.2),
            )

    display_map = {"fit": "Fitness", "Score": "Pontuação"}
    ticks = [(j, display_map.get(col, col)) for j, col in enumerate(cols)]
    plot.getAxis("bottom").setTicks([ticks])
    plot.setXRange(-0.4, num_axes - 0.6)
    plot.setYRange(-0.14, 1.14)
    _add_colorbar(layout_widget, cmap, vmin, vmax, color_col, fg)


def render_sensitivity(
    layout_widget: pg.GraphicsLayoutWidget,
    sens_df: pd.DataFrame,
    light_mode: bool = False,
) -> None:
    """Render one-at-a-time sensitivity curves normalized over each variable's sweep [0, 1]."""
    layout_widget.clear()
    plot = layout_widget.addPlot(row=0, col=0)

    _, fg = _apply_plot_theme(
        plot,
        layout_widget,
        "Análise de Sensibilidade (em torno do Melhor Indivíduo)",
        "Fitness",
        "Posição Normalizada da Variável [0 = mín, 1 = máx]",
        light_mode,
    )
    if sens_df is None or sens_df.empty:
        return

    legend = plot.addLegend(offset=(12, 12))
    legend.setLabelTextColor(fg)

    colors = [
        "#38BDF8", "#10B981", "#F59E0B", "#A78BFA", "#F472B6",
        "#FB7185", "#2DD4BF", "#FBBF24", "#60A5FA", "#34D399",
    ]
    group_col = "var_name" if "var_name" in sens_df.columns else "nvar"

    for idx, (var_label, grp) in enumerate(sens_df.groupby(group_col, sort=False)):
        vals = pd.to_numeric(grp["value"], errors="coerce").to_numpy(dtype=float)
        fits = pd.to_numeric(grp["fit"], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(vals) & np.isfinite(fits)
        vals, fits = vals[mask], fits[mask]
        if vals.size < 2:
            continue
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        x_norm = (vals - vmin) / (vmax - vmin) if vmax > vmin else np.linspace(0.0, 1.0, vals.size)
        color = colors[idx % len(colors)]
        plot.plot(x_norm, fits, pen=pg.mkPen(color, width=2.2), name=str(var_label))

    plot.autoRange()
