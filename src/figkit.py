
import numpy as np, pandas as pd, matplotlib.pyplot as plt, os, pathlib, warnings
from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.lines import Line2D
from PIL import Image
from config import C
from plotstyle import apply_figure_style, render_check, panel_crops, panel_letter, set_frame, goodness_arrow
OR, BL, ORD, GREY, FOCAL = "#B5532A", "#2A6FB5", "#6E2F14", "#6B7078", "#7B3FA0"
FONT = "TeX Gyre Termes"; SIZES = (10, 9, 8); FS_BASE, FS_ANN, FS_TICK = SIZES
plain = FuncFormatter(lambda v, _: f"{v:g}")
def style(): apply_figure_style(font=FONT, sizes=SIZES)
def finish(fig, FN, final_w=7.2, min_pt=8):
    """Save a figure at the size it was drawn."""
    fig.savefig(FN)
