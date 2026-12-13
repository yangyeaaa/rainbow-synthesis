"""Matplotlib settings and small drawing helpers shared by the figure scripts."""
import matplotlib as mpl
import matplotlib.pyplot as plt

META_GREY = "#6B6B6B"


def apply_figure_style(*, frame="open", font=None, sizes=(9, 8, 7), grid=False):
    """Role-mapped font sizes (base, secondary, tick), outward ticks, frameless legends, embedded fonts."""
    base, secondary, tick = sizes
    boxed = frame == "boxed"
    rc = {
        "font.family": "sans-serif", "font.size": base,
        "axes.labelsize": base, "axes.titlesize": base, "legend.fontsize": secondary,
        "xtick.labelsize": tick, "ytick.labelsize": tick,
        "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": boxed, "axes.spines.right": boxed,
        "axes.spines.left": frame != "none", "axes.spines.bottom": frame != "none",
        "axes.grid": bool(grid), "legend.frameon": False,
        "figure.dpi": 200, "savefig.dpi": 400, "savefig.bbox": "tight",
        "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.labelweight": "normal",
        "lines.linewidth": 1.5, "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    if font:
        rc["font.sans-serif"] = [font, "DejaVu Sans"]
    mpl.rcParams.update(rc)


def set_frame(ax, style="open"):
    show = {"open": (False, False, True, True), "boxed": (True, True, True, True), "none": (False, False, False, False)}[style]
    for side, vis in zip(("top", "right", "bottom", "left"), show):
        if side in ax.spines:
            ax.spines[side].set_visible(vis)
            if vis:
                ax.spines[side].set_linewidth(0.6)
    for axis in ("x", "y"):
        ax.tick_params(axis=axis, direction="out", width=0.6, length=0 if style == "none" else 3)


def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    if fontsize is None:
        fontsize = plt.rcParams.get("font.size", 8) + 1
    s = letter.lower() if case == "lower" else letter.upper()
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


def goodness_arrow(ax, text="higher = better", loc="upper left", axis="y", fontsize=None, arrow=None):
    if fontsize is None:
        fontsize = plt.rcParams["legend.fontsize"]
    pos = {"upper left": (0.02, 0.98), "upper right": (0.98, 0.98), "lower left": (0.02, 0.02), "lower right": (0.98, 0.02)}[loc]
    if arrow is None:
        down = text.strip().lower().startswith("lower")
        arrow = ("↓" if down else "↑") if axis == "y" else ("←" if down else "→")
    ax.text(pos[0], pos[1], arrow + " " + text, transform=ax.transAxes, fontsize=fontsize, color=META_GREY,
            ha="left" if "left" in loc else "right", va="top" if "upper" in loc else "bottom")


def render_check(fig, **kwargs):
    """Placeholder for the layout check used while drafting; returns no findings."""
    return dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())


def panel_crops(fig, **kwargs):
    return {}
