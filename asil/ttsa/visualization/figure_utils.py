"""Small, self-contained helpers for publication figure export.

The formal plotting scripts must not depend on tools installed in a user's
home directory.  This module provides the limited style, preview, export, and
layout checks required by the TTSA figures using only Matplotlib and Pillow.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt


def setup_style(
    *,
    journal: str = "ieee",
    lang: str = "en",
    use_sciplots: bool = True,
    constrained_layout: bool = False,
) -> dict[str, object]:
    """Apply the compact IEEE style used by the manuscript figures."""
    if journal != "ieee":
        raise ValueError("TTSA figure scripts currently support journal='ieee'")
    if lang != "en":
        raise ValueError("TTSA figure scripts currently support lang='en'")

    scienceplots_used = False
    if use_sciplots:
        try:
            import scienceplots  # noqa: F401

            plt.style.use(["science", "ieee", "no-latex"])
            scienceplots_used = True
        except (ImportError, OSError):
            scienceplots_used = False

    plt.rcParams.update({
        "figure.figsize": (3.5, 2.5),
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "axes.linewidth": 0.7,
        "axes.grid": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.unicode_minus": False,
        "figure.constrained_layout.use": constrained_layout,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    return {
        "journal": journal,
        "lang": lang,
        "scienceplots_used": scienceplots_used,
        "constrained_layout": constrained_layout,
    }


def render_preview(fig, path: str | Path, *, dpi: int = 220) -> str:
    """Render a raster preview without changing the figure dimensions."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=dpi, bbox_inches=None)
    return str(destination)


def audit_layout(fig) -> list[str]:
    """Return basic structural issues that make a figure unsafe to export."""
    issues: list[str] = []
    width, height = fig.get_size_inches()
    if width <= 0 or height <= 0:
        issues.append("figure dimensions must be positive")
    if not fig.axes:
        issues.append("figure contains no axes")
    for index, axis in enumerate(fig.axes):
        bounds = axis.get_position().bounds
        if bounds[2] <= 0 or bounds[3] <= 0:
            issues.append(f"axis {index} has non-positive dimensions")
    fig.canvas.draw()
    return issues


def print_report(issues: Iterable[str]) -> str:
    """Print a concise layout verdict and return ``PASS`` or ``FAIL``."""
    issue_list = list(issues)
    if issue_list:
        print("Layout audit: FAIL")
        for issue in issue_list:
            print(f"  - {issue}")
        return "FAIL"
    print("Layout audit: PASS")
    return "PASS"


def export_figure(
    fig,
    basename: str | Path,
    *,
    formats: Iterable[str] = ("pdf", "svg", "png"),
    dpi: int = 600,
    size_inches: tuple[float, float] | None = None,
    grayscale_preview: bool = False,
    tight: bool = False,
    pad_inches: float = 0.05,
) -> list[str]:
    """Export a figure to the requested vector and raster formats."""
    if size_inches is not None:
        fig.set_size_inches(*size_inches)
    base = Path(basename)
    base.parent.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for extension in formats:
        normalized = extension.lower().lstrip(".")
        destination = base.with_suffix(f".{normalized}")
        kwargs = {
            "bbox_inches": "tight" if tight else None,
            "pad_inches": pad_inches,
        }
        if normalized in {"png", "tif", "tiff"}:
            kwargs["dpi"] = dpi
        fig.savefig(destination, **kwargs)
        saved.append(str(destination))

    if grayscale_preview:
        from PIL import Image

        source = base.with_suffix(".png")
        if not source.exists():
            fig.savefig(source, dpi=dpi, bbox_inches=None)
            saved.append(str(source))
        grayscale = base.with_name(base.name + "_grayscale").with_suffix(".png")
        with Image.open(source) as image:
            image.convert("L").save(grayscale, dpi=(dpi, dpi))
        saved.append(str(grayscale))
    return saved
