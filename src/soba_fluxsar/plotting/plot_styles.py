import matplotlib as mpl
from typing import Literal
from functools import wraps
from contextlib import contextmanager

_STYLES = {
    "paper": {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.8,
        "lines.linewidth": 2.0,
    },
    "presentation": {
        "font.family": "sans-serif",
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 18,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "lines.linewidth": 3.0,
    },
    "map": {
        # Fonts
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "font.size": 9,
        "mathtext.fontset": "stix",
        # "font.weight" : "bold",

        # Axes / ticks (important for lat/lon)
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.linewidth": 0.6,

        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",

        # Gridlines (lat/lon grids)
        "grid.color": "0.7",
        "grid.linestyle": ":",
        "grid.linewidth": 0.5,
        "axes.grid": True,

        # Lines and markers (tracks, coastlines)
        "lines.linewidth": 1.2,
        "lines.markersize": 4,

        # Legends
        "legend.fontsize": 8,
        "legend.frameon": False,

        # Savefig
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    },
}

StyleName = Literal["paper", "map", "presentation"]

def set_style(name: StyleName = "paper") -> None:
    """
    Apply a named plotting style globally.

    Parameters
    ----------
    name : str
        Name of the style ("paper", "presentation", ...)
    """
    try:
        mpl.rcParams.update(_STYLES[name])
    except KeyError:
        raise ValueError(
            f"Unknown style '{name}'. Available styles: {list(_STYLES)}"
        )

@contextmanager
def style_context(name: str = "paper"):
    """
    Temporarily apply a named plotting style.

    Usage
    -----
    >>> with style_context("paper"):
        ...
    """
    try:
        with mpl.rc_context(_STYLES[name]):
            yield
    except KeyError:
        raise ValueError(
            f"Unknown style '{name}'. Available styles: {list(_STYLES)}"
        )

def plot_style(style_name):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with style_context(style_name):
                return func(*args, **kwargs)
        return wrapper
    return decorator


def available_styles():
    """Return a list of available style names."""
    return list(_STYLES)
