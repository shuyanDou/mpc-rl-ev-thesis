import shutil
import subprocess
from contextlib import contextmanager
from typing import Any, Iterator

from matplotlib import pyplot as plt


def _type1ec_available() -> bool:
    """True if LaTeX can load ``type1ec`` (i.e. cm-super fonts are installed).

    matplotlib's usetex preamble pulls in ``type1ec`` for the Computer Modern
    font families; without cm-super that compile fails. When it is missing we
    fall back to the PostScript fonts (Times/Helvetica/Courier) shipped with
    texlive-fonts-recommended so usetex still renders.
    """
    kpsewhich = shutil.which("kpsewhich")
    if kpsewhich is None:
        return False
    try:
        out = subprocess.run(
            [kpsewhich, "type1ec.sty"], capture_output=True, text=True, timeout=10
        )
        return bool(out.stdout.strip())
    except Exception:
        return False


_HAVE_CMSUPER = _type1ec_available()


@contextmanager
def latex_plot_context(**kw: Any) -> Iterator[None]:
    """A context manager that temporarily applies LaTeX-style settings to Matplotlib plots.

    Parameters:
        **kw: Any additional Matplotlib rcParams to override the LaTeX defaults.

    Automatically disables 'text.usetex' if LaTeX is not available in PATH.

    Usage:
        with latex_plot_context():
            # LaTeX-styled plot

        with latex_plot_context(font_size=14, axes_titlesize=16):
            # override some defaults
    """
    text_usetex = shutil.which("latex") is not None

    base_config = {
        "text.latex.preamble": r"\usepackage{gensymb} \usepackage{amsmath}",
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "text.usetex": text_usetex,
        "font.family": "serif",
    }

    if text_usetex and not _HAVE_CMSUPER:
        # cm-super (type1ec) missing: matplotlib's default Computer Modern
        # usetex preamble would fail to compile, so fall back to the PostScript
        # fonts that ship with texlive-fonts-recommended (mathptmx/helvet/
        # courier). All three families must be set, since the preamble always
        # pulls in serif + sans-serif + monospace.
        base_config["font.serif"] = ["Times"]
        base_config["font.sans-serif"] = ["Helvetica"]
        base_config["font.monospace"] = ["Courier"]

    base_config.update(kw)

    with plt.rc_context(base_config):
        yield


def latex_plot_decorator(**kw: Any):
    """A decorator that applies LaTeX-style to Matplotlib plots within the decorated function.

    Usage:
        @latex_plot_decorator()
        def plot():
            # LaTeX-styled plot

        @latex_plot_decorator(font_size=14)
        def plot_custom():
            # override some defaults
    """

    def decorator(func):
        def wrapper(*args, **kwargs):
            with latex_plot_context(**kw):
                return func(*args, **kwargs)

        return wrapper

    return decorator
