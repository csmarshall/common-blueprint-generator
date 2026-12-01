"""The drawing sheet: paper, border, title block, revision and tolerance blocks, notes, stamp, and View for placing projected geometry with dimensions.

Coordinates are sheet millimetres from the lower-left paper corner. A repo with a hand-laid-out drawing (section views, chain dimensions, callouts)
builds a Sheet, places Views on it and annotates them; layout.auto_sheet does the same for the standard six-view drawing.
"""

from __future__ import annotations

import logging
import math
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib.artist import Artist  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from .geometry import Polyline, Projection, cross, simplify_polyline  # noqa: E402
from .licences import NONCOMMERCIAL_NOTE, Licence, icon  # noqa: E402
from .readme import PROJECT_NAME, PROJECT_URL  # noqa: E402
from .style import PT_PER_MM, SHEET_SIZES, SheetSize, Style, fmt, scale_label  # noqa: E402

log = logging.getLogger(__name__)

PAPER_PX_PER_MM = 4  # resolution of the aged paper texture
TITLE_BLOCK_W = 170.0
TITLE_ROW_H = 9.0
TITLE_HEAD_H = 14.0
TITLE_ROWS = 6  # STARTED/UPDATED/SHEET, DRAWN BY/DWG NO./SIZE, SCALE/UNITS/MATERIAL, SOURCE, FOR, LICENCE
SIDE_COLUMN_W = 92.0  # tolerance block and projection symbol, left of the title block
REV_COL_W = (12.0, 76.0, 26.0)  # REV, DESCRIPTION, DATE
REV_ROW_H = 6.0
STAMP_R = 19.0
CELL_PAD = 1.5  # mm from a title-block cell's left and right edges to its text
CELL_HEAD_TOP = 1.2  # mm from a cell's top to its label
CELL_BODY_BOTTOM = 1.3  # mm from a cell's bottom to its text baseline
FIT_MIN_FRACTION = 0.25  # fitting gives up below this fraction of the label size (unreadable anyway) rather than shrink forever
FIT_STEP = 0.97  # each step down when shrinking text to fit a cell; smaller steps fit tighter but measure more often
MIN_CUT_LENGTH = 1e-6  # mm; a cutting-plane line shorter than this has no direction
MIN_SIGHT = 1e-9  # a sight (or its unit component across the line) smaller than this says no side
TEXT_HEIGHT_EM = 1.2  # a line of lettering is this many font sizes tall, ascender to descender
MIN_AXIS_SHARE = 1e-6  # an axis whose share in the view plane is smaller than this (of its length) points at the viewer: it is a point, not a line
PNG_DPI = 150  # 2550 px across an ANSI B sheet; the SVG is the scalable copy, so the PNG only needs to be a sharp preview


@dataclass(frozen=True)
class CentreLine:
    """A named axis in model coordinates: `label`, a `point` on it and its `axis` direction. View.centre_line draws it."""

    label: str
    point: tuple[float, float, float]
    axis: tuple[float, float, float]

    def __post_init__(self) -> None:
        """Refuse coordinates that are not three finite numbers, and an axis with no direction."""
        for name, v in (("point", self.point), ("axis", self.axis)):
            if len(v) != 3 or not all(isinstance(c, int | float) and not isinstance(c, bool) and math.isfinite(c) for c in v):
                raise ValueError(f"centre line {self.label!r}: {name} must be three finite numbers, not {v!r}")
        if not math.hypot(*self.axis) > 0:
            raise ValueError(f"centre line {self.label!r}: axis {self.axis} has no direction")


@dataclass
class Revision:
    """One row of the revision block."""

    rev: str
    description: str
    when: date


@dataclass
class TitleInfo:
    """Everything the title block, revision block and stamp say. Empty fields are left blank on the sheet."""

    title: str
    drawing_number: str = ""
    for_: str = ""
    material: str = ""
    source: str = ""
    drawn_by: str = ""
    company: str = ""  # appears on the stamp
    started: date | None = None
    updated: date | None = None  # the render date when None
    revisions: list[Revision] = field(default_factory=list)
    units: str = "MM"
    tolerances: Sequence[str] = ("X ±0.5", "X.X ±0.2", "X.XX ±0.1", "ANGLES ±1°")
    licence: Licence | None = None  # printed in the title block's LICENCE row with its icons or badge
    licence_note: str | None = None  # after the licence name; None means NOT FOR RESALE for non-commercial licences, nothing otherwise
    copyright: str = ""  # e.g. "© 2026 Charles Marshall", from the REUSE annotation that licences the drawing


def _date(d: date | None) -> str:
    """A title-block date: 18 NOV 2026."""
    return d.strftime("%d %b %Y").upper() if d else ""


class Canvas:
    """A figure at true size in millimetres, in the house style: the paper, the drawing primitives and byte-stable output.

    Sheet adds the border and the drawing furniture; a preview (blueprint.preview) draws views straight onto a bare Canvas.
    """

    def __init__(self, width: float, height: float, style: Style | None = None, inner: tuple[float, float, float, float] | None = None) -> None:
        """Create the figure `width` x `height` mm and lay the paper; `inner` is the drawable region (the whole canvas when None)."""
        self.style = style or Style()
        self.w, self.h = width, height
        self.fig: Figure = plt.figure(figsize=(self.w / 25.4, self.h / 25.4))
        self.ax: Axes = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, self.w)
        self.ax.set_ylim(0, self.h)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.inner = inner or (0.0, 0.0, self.w, self.h)
        self._paper()

    # ------------------------------------------------------------------ primitives
    def text(self, x: float, y: float, s: str, size: float, color: str | None = None, **kw: object) -> None:
        """Lettering in the house face."""
        self.ax.text(x, y, s, fontsize=size, fontfamily=self.style.type.family, color=color or self.style.palette.ink, **kw)  # type: ignore[arg-type]

    def line(self, xs: Sequence[float], ys: Sequence[float], width: float, color: str | None = None, **kw: object) -> None:
        """A plain line."""
        self.ax.plot(xs, ys, color=color or self.style.palette.ink, lw=width, **kw)  # type: ignore[arg-type]

    def centre_line(self, a: tuple[float, float], b: tuple[float, float]) -> None:
        """A long-dash-dot chain line from a to b."""
        ln = self.style.lines
        self.ax.plot([a[0], b[0]], [a[1], b[1]], color=self.style.palette.ink, lw=ln.centre, dashes=ln.centre_dash, alpha=0.85)

    def dimension(self, a: tuple[float, float], b: tuple[float, float], text: str, vertical: bool = False) -> None:
        """A dimension line with arrows at both ends and its value on a paper patch at the middle."""
        pal, ln = self.style.palette, self.style.lines
        self.ax.annotate(
            "", xy=a, xytext=b, arrowprops={"arrowstyle": "<|-|>", "color": pal.dim, "lw": ln.dim, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6}
        )
        self.text(
            (a[0] + b[0]) / 2,
            (a[1] + b[1]) / 2,
            text,
            self.style.type.dim,
            pal.dim,
            ha="center",
            va="center",
            rotation=90 if vertical else 0,
            bbox={"boxstyle": "square,pad=0.15", "fc": pal.paper, "ec": "none"},
        )

    def cut_plane(self, a: tuple[float, float], b: tuple[float, float], letter: str, sight: tuple[float, float]) -> None:
        """A cutting-plane line from a to b (sheet mm) for section `letter`, viewed in the direction `sight`.

        Drawn the ASME Y14.2 way: a thick long-dash-two-short line whose ends bend 90 degrees toward the side the section is seen from, each
        ending in an arrowhead pointing along the line of sight, with the letter beyond the arrow. Only the side of `sight` matters (its component
        across the line); a sight along the line has no side and is refused.
        """
        st, ln, sp = self.style, self.style.lines, self.style.spacing
        pa, pb = np.asarray(a, float), np.asarray(b, float)
        run = pb - pa
        length = float(np.hypot(*run))
        if length < MIN_CUT_LENGTH:
            raise ValueError(f"cutting plane {letter}: the line from {a} to {b} has no length")
        normal = np.array([-run[1], run[0]]) / length
        look = np.asarray(sight, float)
        if not np.all(np.isfinite(look)) or not np.hypot(*look) >= MIN_SIGHT:
            raise ValueError(f"cutting plane {letter}: sight {sight} has no direction (a section seen along this view's own line of sight can't be drawn)")
        across = float(np.dot(look, normal)) / float(np.hypot(*look))
        if not abs(across) >= MIN_SIGHT:
            raise ValueError(f"cutting plane {letter}: sight {sight} runs along the line, so it says neither side")
        side = normal * math.copysign(1.0, across)  # unit vector across the line toward the side the section looks at
        self.ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=st.palette.ink, lw=ln.cutting, dashes=ln.cutting_dash, solid_capstyle="butt")
        letter_gap = st.type.caption / PT_PER_MM * TEXT_HEIGHT_EM
        for end in (pa, pb):
            tip = end + side * sp.cut_leg
            self.ax.annotate(
                "",
                xy=(float(tip[0]), float(tip[1])),
                xytext=(float(end[0]), float(end[1])),
                arrowprops={"arrowstyle": "-|>", "color": st.palette.ink, "lw": ln.cutting, "shrinkA": 0, "shrinkB": 0, "mutation_scale": ln.cutting_arrow},
            )
            at = tip + side * letter_gap
            self.text(float(at[0]), float(at[1]), letter, st.type.caption, ha="center", va="center", weight="bold")

    def leader(self, at: tuple[float, float], text_at: tuple[float, float], text: str, ha: str = "left") -> None:
        """A callout: text with a thin arrow to the feature."""
        pal = self.style.palette
        self.ax.annotate(
            text,
            xy=at,
            xytext=text_at,
            color=pal.dim,
            fontsize=self.style.type.dim,
            fontfamily=self.style.type.family,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-|>", "color": pal.dim, "lw": self.style.lines.dim, "shrinkA": 1.5, "shrinkB": 0, "mutation_scale": 6},
        )

    def caption(self, x: float, y: float, name: str, detail: str = "") -> None:
        """A view caption: bold name, with an optional explanation in brackets."""
        self.text(x, y, f"{name} ({detail})" if detail else name, self.style.type.caption, ha="center", va="top", weight="bold")

    # ------------------------------------------------------------------ measuring lettering
    def text_width(self, s: str, size: float) -> float:
        """Width in mm of `s` set in the house face at `size` points, as wide as either output sets it.

        The SVG draws the glyph outlines, measured here exactly. The PNG is rasterised by Agg, which rounds glyph advances to whole pixels at
        PNG_DPI, so at some sizes it sets the same text a few percent wider; text fitted to the larger of the two fits both.
        """
        if not s:
            return 0.0
        # Spaces have an advance but no outline, so text that is only whitespace is measured by the raster alone.
        prop = FontProperties(family=self.style.type.family)
        outline = float(TextPath((0, 0), s, size=size, prop=prop).get_extents().x1) / PT_PER_MM if s.strip() else 0.0
        dpi = self.fig.dpi
        self.fig.set_dpi(PNG_DPI)
        probe = self.ax.text(0, 0, s, fontsize=size, fontfamily=self.style.type.family)
        try:
            renderer = cast(FigureCanvasAgg, self.fig.canvas).get_renderer()  # type: ignore[no-untyped-call]
            box = probe.get_window_extent(renderer).transformed(self.ax.transData.inverted())
        finally:
            probe.remove()
            self.fig.set_dpi(dpi)
        return max(outline, float(box.x1 - box.x0))

    def text_height(self, size: float) -> float:
        """Height in mm of one line of lettering at `size` points, ascender to descender."""
        return size / PT_PER_MM * TEXT_HEIGHT_EM

    def fit_text(self, s: str, width: float, height: float, size: float, floor: float) -> tuple[list[str], float]:
        """Lines and point size that set all of `s` inside width x height mm. Nothing is ever cut.

        `size` if it fits on one line; else smaller, down to `floor`, still on one line; else wrapped at word breaks at `floor`; else wrapped and
        shrunk further, step by step, until every word is shown. Going below `floor` logs a warning, since the text gets hard to read.
        """
        if width <= 0 or height <= 0:
            raise ValueError(f"cannot fit {s!r} into {width:g} x {height:g} mm: the space must have a positive width and height")
        if self.text_width(s, size) <= width:
            return [s], size
        floor = min(floor, size)  # never set text larger than asked
        shrunk = size * width / self.text_width(s, size)
        while shrunk >= floor and self.text_width(s, shrunk) > width:
            shrunk *= FIT_STEP  # the raster width is not proportional to the size, so step down until both outputs fit
        if shrunk >= floor:
            return [s], shrunk
        size, smallest = floor, floor * FIT_MIN_FRACTION
        while True:
            lines = self._wrap(s, width, size)
            if len(lines) * self.text_height(size) <= height and all(self.text_width(line, size) <= width for line in lines):
                break
            if size * FIT_STEP < smallest:
                log.warning("%r does not fit a %.0f x %.0f mm space even at %.1f pt: shown in full, overflowing", s, width, height, size)
                return lines, size
            size *= FIT_STEP
        if size < floor:
            log.warning("%r needs %.1f pt (below the %.1f pt label size) to fit a %.0f x %.0f mm cell: consider shortening it", s, size, floor, width, height)
        return lines, size

    def _wrap(self, s: str, width: float, size: float) -> list[str]:
        """Greedy word wrap of `s` to `width` mm at `size` points (a single word wider than `width` stays on its own line)."""
        lines: list[str] = []
        for word in s.split():
            if lines and self.text_width(f"{lines[-1]} {word}", size) <= width:
                lines[-1] += f" {word}"
            else:
                lines.append(word)
        return lines or [""]

    # ------------------------------------------------------------------ paper
    def _paper(self) -> None:
        """Flat blue paper, aged with grain, blotches, two fold creases and a vignette if the toggle is on, and the grid if that one is."""
        st = self.style
        rgb = np.array(mcolors.to_rgb(st.palette.paper))
        if st.toggles.aged:
            wpx, hpx = int(self.w * PAPER_PX_PER_MM), int(self.h * PAPER_PX_PER_MM)
            rng = np.random.default_rng(st.seed)
            grain = rng.normal(0, 0.03, (hpx, wpx))
            blotches = gaussian_filter(rng.normal(0, 1, (hpx, wpx)), sigma=min(wpx, hpx) / 12)
            blotches *= 0.09 / max(1e-9, float(np.abs(blotches).max()))
            yy, xx = np.mgrid[0:hpx, 0:wpx]
            nx, ny = xx / wpx - 0.5, yy / hpx - 0.5
            vignette = -0.5 * (nx**2 + ny**2) ** 1.4
            creases = 0.05 * np.exp(-(((xx - wpx / 2) / 3.0) ** 2)) + 0.04 * np.exp(-(((yy - hpx / 2) / 3.0) ** 2))
            shade = 1.0 + grain + blotches + vignette + creases
            self.ax.imshow(
                np.clip(rgb[None, None, :] * shade[:, :, None], 0, 1), extent=(0, self.w, 0, self.h), origin="lower", interpolation="bilinear", zorder=-10
            )
        else:
            self.ax.add_patch(Rectangle((0, 0), self.w, self.h, fc=st.palette.paper, ec="none", zorder=-10))
        if st.toggles.grid:
            x0, y0, x1, y1 = self.inner
            for x in np.arange(math.ceil(x0 / 10) * 10, x1, 10):
                self.line([x, x], [y0, y1], st.lines.grid, st.palette.grid, zorder=-9)
            for y in np.arange(math.ceil(y0 / 10) * 10, y1, 10):
                self.line([x0, x1], [y, y], st.lines.grid, st.palette.grid, zorder=-9)

    # ------------------------------------------------------------------ output
    def save(self, stem: Path, formats: Sequence[str] = ("png", "svg"), dpi: int = PNG_DPI) -> list[Path]:
        """Write the canvas as stem.<format> for each format and close the figure.

        No randomness or file metadata dates (fixed SVG id salt, no creation date), so two renders of the same drawing on the same day, commit and
        toolchain are byte-identical. The title block's UPDATED date and RENDERED FROM sha still change per day and commit, by design, so a re-render
        on a new day or after any commit differs.
        """
        stem.parent.mkdir(parents=True, exist_ok=True)
        written = []
        no_dates: dict[str, dict[str, str | None]] = {"svg": {"Date": None}, "pdf": {"CreationDate": None, "ModDate": None}, "png": {}}
        for ext in formats:
            path = stem.with_name(f"{stem.name}.{ext}")  # not with_suffix: an output name may contain dots (part-v1.2)
            with plt.rc_context({"svg.hashsalt": "common-blueprint-generator"}):
                self.fig.savefig(path, dpi=dpi if ext == "png" else None, facecolor=self.style.palette.paper, metadata=no_dates.get(ext, {}))
            log.info("wrote %s (%d KiB)", path, path.stat().st_size // 1024)
            written.append(path)
        plt.close(self.fig)
        return written


class Sheet(Canvas):
    """One drawing sheet with its border and furniture, ready for views."""

    def __init__(self, size: str = "B", style: Style | None = None) -> None:
        """Create the figure at true size and draw the paper and border."""
        self.size: SheetSize = SHEET_SIZES[size]
        st = style or Style()
        sp, w, h = st.spacing, self.size.width, self.size.height
        inset = sp.margin + sp.border_gap
        super().__init__(w, h, st, (inset, inset, w - inset, h - inset))
        self._border()

    # ------------------------------------------------------------------ regions the furniture occupies, for layouts to avoid
    @property
    def title_block_box(self) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) of the title block plus the tolerance and projection column beside it."""
        x1, y0 = self.inner[2], self.inner[1]
        return x1 - TITLE_BLOCK_W - SIDE_COLUMN_W, y0, x1, y0 + TITLE_HEAD_H + TITLE_ROWS * TITLE_ROW_H

    def rev_block_box(self, rows: int) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) of a revision block with `rows` rows, in the top-right corner."""
        x1, y1 = self.inner[2], self.inner[3]
        return x1 - sum(REV_COL_W), y1 - REV_ROW_H * (rows + 2), x1, y1

    @property
    def stamp_centre(self) -> tuple[float, float]:
        """Where the stamp sits: in the open band left of the title block, its ring just clear of the border."""
        x0, y0, _, _ = self.title_block_box
        return x0 - STAMP_R - 8, y0 + STAMP_R + 6

    # ------------------------------------------------------------------ border
    def _border(self) -> None:
        """Double border, with centring marks at the middle of each edge (the top one says which way is up when winks are on)."""
        st, sp = self.style, self.style.spacing
        m = sp.margin
        self.ax.add_patch(Rectangle((m, m), self.w - 2 * m, self.h - 2 * m, fc="none", ec=st.palette.ink, lw=st.lines.border_outer))
        x0, y0, x1, y1 = self.inner
        self.ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=st.palette.ink, lw=st.lines.border_inner))
        mark = m * 0.6
        cx, cy = self.w / 2, self.h / 2
        for xs, ys in (
            ([cx, cx], [m - mark, m + sp.border_gap]),
            ([cx, cx], [self.h - m - sp.border_gap, self.h - m + mark]),
            ([m - mark, m + sp.border_gap], [cy, cy]),
            ([self.w - m - sp.border_gap, self.w - m + mark], [cy, cy]),
        ):
            self.line(xs, ys, st.lines.border_outer)
        if st.toggles.winks:
            self.text(cx + 2.5, self.h - m + mark / 2, "↑ THIS WAY UP", st.type.label, st.palette.dim, ha="left", va="center")

    # ------------------------------------------------------------------ furniture
    def title_block(self, info: TitleInfo, scale: float, detail_scales: Sequence[float] = ()) -> None:
        """Title block, tolerance block, projection symbol, revision block, standards footer and stamp."""
        st, pal, ty, ln = self.style, self.style.palette, self.style.type, self.style.lines
        x1, y0 = self.inner[2], self.inner[1]
        x0 = x1 - TITLE_BLOCK_W
        top = y0 + TITLE_HEAD_H + TITLE_ROWS * TITLE_ROW_H
        self.ax.add_patch(Rectangle((x0, y0), TITLE_BLOCK_W, top - y0, fc="none", ec=pal.ink, lw=1.0))

        def cell(x: float, y: float, w: float, head: str, body: str, size: float = ty.body) -> None:
            self.ax.add_patch(Rectangle((x, y), w, TITLE_ROW_H, fc="none", ec=pal.ink, lw=ln.table))
            self.text(x + CELL_PAD, y + TITLE_ROW_H - CELL_HEAD_TOP, head, ty.label, pal.dim, va="top")
            # Below the label, the body may use the cell's height less the label line and the paddings.
            room_h = TITLE_ROW_H - CELL_HEAD_TOP - self.text_height(ty.label) - CELL_BODY_BOTTOM
            lines, fitted = self.fit_text(body, w - 2 * CELL_PAD, room_h, size, min(size, ty.label))
            if len(lines) == 1:  # set exactly as before fitting existed, so sheets whose values fit are byte-identical
                self.text(x + CELL_PAD, y + CELL_BODY_BOTTOM, lines[0], fitted, va="bottom")
            else:
                self.text(x + CELL_PAD, y + CELL_BODY_BOTTOM, "\n".join(lines), fitted, va="bottom", linespacing=TEXT_HEIGHT_EM)

        third = TITLE_BLOCK_W / 3
        scale_text = scale_label(scale)
        if detail_scales:
            scale_text += f" · DETAIL{'S' if len(detail_scales) > 1 else ''} " + ", ".join(scale_label(s) for s in detail_scales)
        rows = [
            [("STARTED", _date(info.started)), ("UPDATED", _date(info.updated or date.today())), ("SHEET", "1 OF 1")],
            [("DRAWN BY", info.drawn_by), ("DWG NO.", info.drawing_number), ("SIZE", self.size.name + (f" ({self.size.wink})" if st.toggles.winks else ""))],
            [("SCALE", scale_text), ("UNITS", info.units), ("MATERIAL", info.material)],
        ]
        for r, row in enumerate(rows):
            for c, (head, body) in enumerate(row):
                size = ty.label + 0.6 if head == "SIZE" and st.toggles.winks else ty.body
                cell(x0 + c * third, y0 + r * TITLE_ROW_H, third, head, body, size)
        cell(x0, y0 + 3 * TITLE_ROW_H, TITLE_BLOCK_W, "SOURCE", info.source)
        cell(x0, y0 + 4 * TITLE_ROW_H, TITLE_BLOCK_W, "FOR", info.for_)
        self._licence_row(x0, y0 + 5 * TITLE_ROW_H, info)
        self.text(x0 + 3, top - TITLE_HEAD_H / 2, info.title, ty.title, va="center", weight="bold")
        if st.toggles.winks:
            self.text(x1, y0 - st.spacing.border_gap - 1.2, "DRAWN PER ASME Y14.5 (MOSTLY)", ty.label, pal.dim, ha="right", va="top")
        if st.toggles.credit:
            url = PROJECT_URL.removeprefix("https://")
            self.text(
                self.inner[0],
                y0 - st.spacing.border_gap - 1.2,
                f"DRAWN WITH {PROJECT_NAME.upper()} · {url}",
                ty.label,
                pal.dim,
                ha="left",
                va="top",
                url=PROJECT_URL,
            )
        self._side_column(info)
        self._revision_block(info)
        if st.toggles.stamp and info.company:
            self.stamp(*self.stamp_centre, info.company)

    def _licence_row(self, x: float, y: float, info: TitleInfo) -> None:
        """LICENCE row: name, note and deed URL on the left (the URL linked in SVG), the licence's icons or SPDX badge on the right."""
        pal, ty, ln = self.style.palette, self.style.type, self.style.lines
        self.ax.add_patch(Rectangle((x, y), TITLE_BLOCK_W, TITLE_ROW_H, fc="none", ec=pal.ink, lw=ln.table))
        self.text(x + 1.5, y + TITLE_ROW_H - 1.2, "LICENCE", ty.label, pal.dim, va="top")
        lic = info.licence
        if lic is None:
            raise ValueError("every drawing states its licence: set TitleInfo.licence (blueprint.reuse_lookup.licence_for reads it from REUSE.toml)")
        note = info.licence_note if info.licence_note is not None else (NONCOMMERCIAL_NOTE if lic.noncommercial else "")
        self.text(x + 1.5, y + 1.3, " · ".join(s for s in (lic.name, note, info.copyright) if s), ty.body, va="bottom", weight="bold")
        size = TITLE_ROW_H - 1.6
        right = x + TITLE_BLOCK_W - 1.0
        if lic.icons:
            left = right - len(lic.icons) * (size + 0.6)
            for i, name in enumerate(lic.icons):
                self._cc_icon(name, left + i * (size + 0.6), y + 0.8, size, lic.url)
        else:
            left = self._spdx_badge(lic.spdx, right, y + 0.8, size, lic.url)
        url = lic.url.removeprefix("https://")
        self.text(left - 2.0, y + 1.3, url, ty.label, pal.dim, ha="right", va="bottom", url=lic.url)

    def _cc_icon(self, name: str, x: float, y: float, size: float, url: str) -> None:
        """One Creative Commons icon mark, unmodified and in its original colours (white disc, black glyph), linked to the deed in SVG."""
        mark = icon(name)
        to_sheet = Affine2D().scale(size).translate(x, y)
        cx, cy = to_sheet.transform(mark.disc_centre)
        disc = Circle((float(cx), float(cy)), mark.disc_radius * size, fc="#FFFFFF", ec="none", zorder=6)
        disc.set_url(url)
        self.ax.add_patch(disc)
        glyph = PathPatch(mark.glyph.transformed(to_sheet), fc="#000000", ec="none", zorder=7)
        glyph.set_url(url)
        self.ax.add_patch(glyph)

    def _spdx_badge(self, spdx: str, right: float, y: float, height: float, url: str) -> float:
        """A plain drawn badge with the SPDX id, right-aligned at `right`, for licences without marks we may use. Returns its left edge."""
        pal, ty = self.style.palette, self.style.type
        width = len(spdx) * ty.body / PT_PER_MM * 0.6 + 4.0  # monospace advance is 0.6 em
        badge = Rectangle((right - width, y), width, height, fc="none", ec=pal.ink, lw=self.style.lines.table * 2)
        badge.set_url(url)
        self.ax.add_patch(badge)
        self.text(right - width / 2, y + height / 2, spdx, ty.body, ha="center", va="center", weight="bold", url=url)
        return right - width

    def _side_column(self, info: TitleInfo) -> None:
        """Tolerance block above the third-angle projection symbol, to the left of the title block."""
        st, pal, ty, ln = self.style, self.style.palette, self.style.type, self.style.lines
        x1, y0 = self.inner[2] - TITLE_BLOCK_W, self.inner[1]
        x0 = x1 - SIDE_COLUMN_W
        h_total = TITLE_HEAD_H + TITLE_ROWS * TITLE_ROW_H
        h_sym = 26.0
        self.ax.add_patch(Rectangle((x0, y0), SIDE_COLUMN_W, h_sym, fc="none", ec=pal.ink, lw=ln.table))
        self.ax.add_patch(Rectangle((x0, y0 + h_sym), SIDE_COLUMN_W, h_total - h_sym, fc="none", ec=pal.ink, lw=ln.table))
        lines = ["UNLESS OTHERWISE SPECIFIED:", f"DIMENSIONS IN {info.units}", "   ".join(info.tolerances[:3]), *info.tolerances[3:]]
        if st.toggles.winks:
            lines.append("OR WHATEVER THE PRINTER GIVES")
        for i, s in enumerate(lines):
            self.text(x0 + 2, y0 + h_total - 3 - i * 4.4, s, ty.label + 0.8, pal.dim if i == len(lines) - 1 and st.toggles.winks else pal.ink, va="top")
        self._projection_symbol(x0 + 8, y0 + 10, 9.0)
        self.text(x0 + 2, y0 + h_sym - 2.2, "THIRD ANGLE PROJECTION", ty.label, pal.dim, va="top")
        if st.toggles.winks:
            self.text(x0 + 2, y0 + 2.2, "(THE AMERICAN ONE)", ty.label, pal.dim, va="bottom")

    def _projection_symbol(self, x: float, y: float, d: float) -> None:
        """The third-angle symbol: a truncated cone's end view (two circles) to the right of its side view (a trapezoid), with centre lines."""
        pal, lw = self.style.palette, self.style.lines.visible * 0.7
        h_small = d * 0.55
        side_w = d * 1.15
        self.ax.add_patch(
            Polygon([(x, y + (d - h_small) / 2), (x + side_w, y), (x + side_w, y + d), (x, y + (d + h_small) / 2)], closed=True, fc="none", ec=pal.ink, lw=lw)
        )
        cx, cy = x + side_w + d * 0.6 + d / 2, y + d / 2
        self.ax.add_patch(Circle((cx, cy), d / 2, fc="none", ec=pal.ink, lw=lw))
        self.ax.add_patch(Circle((cx, cy), h_small / 2, fc="none", ec=pal.ink, lw=lw))
        self.centre_line((x - 1.5, cy), (cx + d / 2 + 1.5, cy))
        self.centre_line((cx, y - 1.5), (cx, y + d + 1.5))

    def _revision_block(self, info: TitleInfo) -> None:
        """REV / DESCRIPTION / DATE table in the top-right corner, one row per revision, or one initial-release row when there are none."""
        pal, ty, ln = self.style.palette, self.style.type, self.style.lines
        revisions = info.revisions or [Revision("A", "INITIAL RELEASE", info.started or info.updated or date.today())]
        x0, y0, x1, y1 = self.rev_block_box(len(revisions))
        self.ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=pal.paper, ec=pal.ink, lw=1.0, zorder=2))
        self.text((x0 + x1) / 2, y1 - REV_ROW_H / 2, "REVISIONS", ty.body, ha="center", va="center", weight="bold", zorder=3)
        heads = ("REV", "DESCRIPTION", "DATE")
        rows = [heads, *[(r.rev, r.description, _date(r.when)) for r in revisions]]
        for i, row in enumerate(rows):
            ytop = y1 - REV_ROW_H * (i + 1)
            self.line([x0, x1], [ytop, ytop], ln.table, zorder=3)
            x = x0
            for w, s in zip(REV_COL_W, row, strict=True):
                self.text(x + 1.5, ytop - REV_ROW_H / 2, s, ty.label if i == 0 else ty.label + 1.2, pal.dim if i == 0 else pal.ink, va="center", zorder=3)
                x += w
        x = x0
        for w in REV_COL_W[:-1]:
            x += w
            self.line([x, x], [y0, y1 - REV_ROW_H], ln.table, zorder=3)

    def notes(self, lines: Sequence[str], x: float | None = None, y: float | None = None, right: float | None = None) -> None:
        """Numbered general notes, wrapped to the space between `x` and `right` (default: left border to the stamp)."""
        ty = self.style.type
        x = self.inner[0] + 3 if x is None else x
        top = self.title_block_box[3] if y is None else y
        right = (self.stamp_centre[0] - STAMP_R - 6) if right is None else right
        char_w = ty.note / PT_PER_MM * 0.6  # monospace advance is 0.6 em
        width = max(20, int((right - x) / char_w))
        out = ["NOTES"]
        for i, note in enumerate(lines, 1):
            wrapped = textwrap.wrap(note, width - 4) or [""]
            out.append(f"{i}. {wrapped[0]}")
            out += [f"   {w}" for w in wrapped[1:]]
        self.text(x, top, "\n".join(out), ty.note, va="top", linespacing=1.45)
        log.debug("notes: %d lines at %d chars", len(out), width)

    def stamp(self, cx: float, cy: float, company: str) -> None:
        """The approved stamp, in the house's clean lettering: a tilted double ring with the company name over APPROVED FOR PRINTING."""
        pal, ty = self.style.palette, self.style.type
        tilt = 12.0
        for r, w in ((STAMP_R, 1.3), (STAMP_R - 2.4, 0.5)):
            self.ax.add_patch(Circle((cx, cy), r, fc="none", ec=pal.dim, lw=w, alpha=0.85))
        rad = math.radians(tilt)

        def at(dy: float) -> tuple[float, float]:
            return cx - dy * math.sin(rad), cy + dy * math.cos(rad)

        for dy, s, size, weight in (
            (7.0, company.upper(), ty.label + 1.2, "normal"),
            (0.0, "APPROVED", ty.caption + 2.5, "bold"),
            (-7.0, "FOR PRINTING", ty.label + 1.2, "normal"),
        ):
            self.text(*at(dy), s, size, pal.dim, ha="center", va="center", rotation=tilt, weight=weight, alpha=0.9)


AGG_SNAP_MAX_VERTICES = 1024  # matplotlib's Agg path snapper never snaps a path with more vertices than this
AXIS_ALIGNED_TOL = 1e-6  # mm on paper; far inside the 1e-4 px the snapper itself allows


def _axis_aligned(line: np.ndarray) -> bool:
    """True if every segment of `line` is horizontal or vertical, the case matplotlib's Agg backend snaps to pixel centres."""
    d = np.abs(np.diff(line, axis=0))
    return bool(np.all((d[:, 0] <= AXIS_ALIGNED_TOL) | (d[:, 1] <= AXIS_ALIGNED_TOL)))


def _without_specks(lines: list[np.ndarray], tolerance: float) -> list[np.ndarray]:
    """`lines` less every connected group of them (lines sharing an end point) whose whole extent, as a bounding-box diagonal, is within `tolerance`.

    Such a group is too small to show and only bloats a mesh sheet. A group is judged as a whole, so a long line (or a branching network) delivered as
    many tiny pieces is kept. Order is preserved, so the output is deterministic.
    """
    parent: dict[tuple[float, float], tuple[float, float]] = {}

    def find(node: tuple[float, float]) -> tuple[float, float]:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    keys = [(tuple(np.round(ln[0], 6).tolist()), tuple(np.round(ln[-1], 6).tolist())) for ln in lines]
    for a, b in keys:
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        parent[find(a)] = find(b)
    low: dict[tuple[float, float], np.ndarray] = {}
    high: dict[tuple[float, float], np.ndarray] = {}
    for ln, (a, _) in zip(lines, keys, strict=True):
        root = find(a)
        low[root] = np.minimum(low.get(root, ln.min(axis=0)), ln.min(axis=0))
        high[root] = np.maximum(high.get(root, ln.max(axis=0)), ln.max(axis=0))
    return [ln for ln, (a, _) in zip(lines, keys, strict=True) if float(np.hypot(*(high[find(a)] - low[find(a)]))) > tolerance]


class View:
    """Projected geometry placed on a sheet (or any Canvas): model millimetres times `scale`, model origin at `origin` in sheet millimetres."""

    def __init__(self, sheet: Canvas, projection: Projection, origin: tuple[float, float], scale: float) -> None:
        """Place `projection` with model (0, 0) at sheet `origin`."""
        self.sheet, self.proj, self.origin, self.scale = sheet, projection, np.array(origin, float), scale

    @classmethod
    def at_corner(cls, sheet: Canvas, projection: Projection, corner: tuple[float, float], scale: float) -> View:
        """Place `projection` with the lower-left corner of its visible outline at sheet `corner`."""
        x0, y0, _, _ = projection.bounds()
        return cls(sheet, projection, (corner[0] - x0 * scale, corner[1] - y0 * scale), scale)

    def to_sheet(self, pts: Sequence[float] | np.ndarray) -> np.ndarray:
        """Model view-plane points (N x 2, or one point) to sheet millimetres."""
        return self.origin + np.atleast_2d(np.asarray(pts, float)) * self.scale

    def box(self) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) of the visible outline on the sheet."""
        x0, y0, x1, y1 = self.proj.bounds()
        a, b = self.to_sheet((x0, y0))[0], self.to_sheet((x1, y1))[0]
        return float(a[0]), float(a[1]), float(b[0]), float(b[1])

    def _on_paper(self, line: np.ndarray) -> np.ndarray:
        """A polyline in sheet millimetres; a mesh-sourced one is simplified to the style's tolerance, which is in the same paper millimetres."""
        s = self.to_sheet(line)
        return simplify_polyline(s, self.sheet.style.spacing.simplify_tolerance) if self.proj.from_mesh else s

    def _bulk(self, polylines: Sequence[np.ndarray], **style: object) -> None:
        """Draw `polylines` (sheet millimetres) as one line per snapping class, a subpath each: a few SVG paths instead of one per polyline.

        The subpaths are joined by NaN rows, which matplotlib's path cleaner turns into a MOVETO in both the SVG and the Agg backends. Each subpath
        starts its own dash pattern (SVG restarts stroke-dasharray at every moveto; so does Agg), as separate lines did.

        Agg snaps a path to pixel centres only if all of it is axis-aligned and it has few vertices, so a batch would lose the crisp look the
        rectilinear lines had on their own. The axis-aligned polylines are therefore batched apart, with snapping forced on, and the rest with it off.
        """
        groups: dict[bool, list[np.ndarray]] = {True: [], False: []}
        for s in polylines:
            groups[len(s) <= AGG_SNAP_MAX_VERTICES and _axis_aligned(s)].append(s)
        gap = np.full((1, 2), np.nan)
        for snap, parts in groups.items():
            if parts:
                joined = np.concatenate([part for s in parts for part in (s, gap)][:-1])
                self.sheet.ax.plot(joined[:, 0], joined[:, 1], snap=snap, **style)  # type: ignore[arg-type]

    def draw(self, hidden: bool = True, centre_marks: bool = True) -> View:
        """Draw the hidden lines, then the visible lines, then a centre mark through every circle seen face on, then any section hatching.

        A cropped projection (Projection.cropped) is clipped to its circle, so everything drawn ends on it.
        """
        st = self.sheet.style
        ln, pal = st.lines, st.palette
        first_line, first_patch = len(self.sheet.ax.lines), len(self.sheet.ax.patches)
        if hidden:
            drawn = [self._on_paper(line) for line in self.proj.hidden]
            if self.proj.from_mesh:
                drawn = _without_specks(drawn, self.sheet.style.spacing.simplify_tolerance)
            self._bulk(drawn, color=pal.ink, lw=ln.hidden, alpha=ln.hidden_alpha, dashes=ln.hidden_dash, solid_capstyle="butt")
        self._bulk([self._on_paper(line) for line in self.proj.visible], color=pal.ink, lw=ln.visible, solid_capstyle="round")
        if centre_marks:
            for cx, cy, r in self.proj.circles:
                c = self.to_sheet((cx, cy))[0]
                reach = r * self.scale + st.spacing.centre_overrun
                self.sheet.centre_line((c[0] - reach, c[1]), (c[0] + reach, c[1]))
                self.sheet.centre_line((c[0], c[1] - reach), (c[0], c[1] + reach))
        if self.proj.section:
            self.hatch(self.proj.section)
        self._clip(self.sheet.ax.lines[first_line:], self.sheet.ax.patches[first_patch:])
        if self.proj.clip is not None:  # frame the detail, so its edge reads as a crop and not as part outline
            cx, cy, r = self.proj.clip
            c = self.to_sheet((cx, cy))[0]
            self.sheet.ax.add_patch(Circle((float(c[0]), float(c[1])), r * self.scale, fc="none", ec=pal.dim, lw=ln.dim))
        return self

    def _clip(self, *groups: Sequence[Artist]) -> None:
        """Clip these artists to the projection's crop circle, if it has one."""
        if self.proj.clip is None:
            return
        cx, cy, r = self.proj.clip
        c = self.to_sheet((cx, cy))[0]
        circle = Circle((float(c[0]), float(c[1])), r * self.scale, transform=self.sheet.ax.transData)
        for group in groups:
            for artist in group:
                artist.set_clip_path(circle)

    def detail_circle(self, centre: tuple[float, float], r: float, letter: str) -> None:
        """Mark the area an enlarged detail shows: a circle of radius r (model mm) about centre on this view, lettered outside its upper right.

        Drawn in the cutting-plane line's weight and dash, the ASME Y14.3 boundary for a detail.
        """
        st = self.sheet.style
        c = self.to_sheet(centre)[0]
        rs = r * self.scale
        self.sheet.ax.add_patch(Circle((float(c[0]), float(c[1])), rs, fc="none", ec=st.palette.ink, lw=st.lines.cutting, linestyle=(0, st.lines.cutting_dash)))
        at = c + (rs + st.type.caption / PT_PER_MM * TEXT_HEIGHT_EM) * np.array([math.cos(math.pi / 4), math.sin(math.pi / 4)])
        self.sheet.text(float(at[0]), float(at[1]), letter, st.type.caption, ha="center", va="center", weight="bold")

    def centre_line(self, point: tuple[float, float, float], axis: tuple[float, float, float], label: str = "") -> bool:
        """Draw the axis through model `point` along `axis` as a chain line across this view, labelled `CL label` inside the outline. True if drawn.

        The point and direction go through the frame the view was projected with (x = up x toward_viewer, y = up), so the line lands where the
        part's own edges do. The line runs the full width of the view's outline and a centre mark's overrun beyond it. An axis pointing at the
        viewer projects to a single point, and nothing is drawn: a cross at an arbitrary size would be a new mark the style does not define, and
        a circle seen face on already gets its own centre mark. A line that misses the outline entirely is not drawn either.
        """
        if self.proj.frame is None:
            raise ValueError("this projection does not record its frame, so model axes cannot be placed on it (build it with project())")
        toward, up = self.proj.frame
        x_dir = np.asarray(cross(up, toward), float)
        d = np.asarray(axis, float)
        if not np.all(np.isfinite(d)) or not np.all(np.isfinite(point)) or not np.linalg.norm(d) > 0:
            raise ValueError(f"centre line {label!r}: point {point} and axis {axis} must be finite, with a direction")
        d = d / np.linalg.norm(d)
        p2 = np.array([np.dot(point, x_dir), np.dot(point, up)]) * self.proj.unit
        d2 = np.array([np.dot(d, x_dir), np.dot(d, up)])
        if float(np.hypot(*d2)) < MIN_AXIS_SHARE:
            log.debug("centre line %r points at the viewer: not drawn", label)
            return False
        x0, y0, x1, y1 = self.proj.bounds()
        lo, hi = -math.inf, math.inf  # parameter range of the line inside the outline's box (Liang-Barsky)
        for p, v, a, b in ((p2[0], d2[0], x0, x1), (p2[1], d2[1], y0, y1)):
            if abs(v) < MIN_AXIS_SHARE:
                if not a <= p <= b:
                    return False
                continue
            t0, t1 = sorted(((a - p) / v, (b - p) / v))
            lo, hi = max(lo, t0), min(hi, t1)
        if not lo < hi:
            return False
        st = self.sheet.style
        gap = st.spacing.centre_overrun
        ends = self.to_sheet(p2 + lo * d2)[0], self.to_sheet(p2 + hi * d2)[0]  # where the line meets the outline's box
        run = (ends[1] - ends[0]) / float(np.hypot(*(ends[1] - ends[0])))
        a, b = ends[0] - run * gap, ends[1] + run * gap
        first_line, first_text = len(self.sheet.ax.lines), len(self.sheet.ax.texts)
        self.sheet.centre_line((float(a[0]), float(a[1])), (float(b[0]), float(b[1])))
        if label:
            # The label stays inside the outline's box, so it never reaches a neighbouring view's dimension or caption. A line that is nearer
            # vertical gets it just under its top end, on the side of the line with more room; a nearer-horizontal one just inside its right end, above it.
            x0s, _, x1s, _ = self.box()
            if abs(run[1]) > abs(run[0]):
                top = ends[1] if ends[1][1] >= ends[0][1] else ends[0]
                right_half = top[0] > (x0s + x1s) / 2
                at, ha, va = (top[0] + (-gap if right_half else gap), top[1] - gap), ("right" if right_half else "left"), "top"
            else:
                right = ends[1] if ends[1][0] >= ends[0][0] else ends[0]
                at, ha, va = (right[0] - gap, right[1] + gap), "right", "bottom"
            # A knockout in the paper colour behind the lettering, so the part's lines stop short of it (it is drawn with the text, above all lines).
            pad = st.spacing.label_knockout / (st.type.dim / PT_PER_MM)  # boxstyle pad is in font sizes
            self.sheet.text(
                float(at[0]),
                float(at[1]),
                f"CL {label}",
                st.type.dim,
                st.palette.dim,
                ha=ha,
                va=va,
                bbox={"boxstyle": f"square,pad={pad}", "fc": st.palette.paper, "ec": "none"},
            )
        texts = self.sheet.ax.texts[first_text:]
        for t in texts:
            t.set_clip_on(True)  # text is unclipped by default; a detail's crop circle has to cut the label as it cuts the line
        self._clip(self.sheet.ax.lines[first_line:], texts)
        return True

    def dim_h(self, x0: float, x1: float, y_ref: float, offset: float, text: str | None = None, ext: bool = True) -> None:
        """Horizontal dimension between model x0 and x1, drawn `offset` sheet mm above (positive) or below model y_ref."""
        sp = self.sheet.style.spacing
        a, b = self.to_sheet((x0, y_ref))[0], self.to_sheet((x1, y_ref))[0]
        y = a[1] + offset
        self.sheet.dimension((a[0], y), (b[0], y), text or fmt(abs(x1 - x0)))
        if ext:
            sign = math.copysign(1, offset)
            for p in (a, b):
                self.sheet.line(
                    [p[0], p[0]],
                    [p[1] + sign * sp.extension_gap, y + sign * sp.extension_overrun],
                    self.sheet.style.lines.extension,
                    self.sheet.style.palette.dim,
                )

    def dim_v(self, y0: float, y1: float, x_ref: float, offset: float, text: str | None = None, ext: bool = True) -> None:
        """Vertical dimension between model y0 and y1, drawn `offset` sheet mm right (positive) or left of model x_ref."""
        sp = self.sheet.style.spacing
        a, b = self.to_sheet((x_ref, y0))[0], self.to_sheet((x_ref, y1))[0]
        x = a[0] + offset
        self.sheet.dimension((x, a[1]), (x, b[1]), text or fmt(abs(y1 - y0)), vertical=True)
        if ext:
            sign = math.copysign(1, offset)
            for p in (a, b):
                self.sheet.line(
                    [p[0] + sign * sp.extension_gap, x + sign * sp.extension_overrun],
                    [p[1], p[1]],
                    self.sheet.style.lines.extension,
                    self.sheet.style.palette.dim,
                )

    def overall_dims(self) -> None:
        """Overall width below the view and overall height to its left, measured from the projection."""
        x0, y0, x1, y1 = self.proj.bounds()
        off = self.sheet.style.spacing.dim_offset
        self.dim_h(x0, x1, y0, -off)
        self.dim_v(y0, y1, x0, -off)

    def leader(self, model_xy: tuple[float, float], text_at: tuple[float, float], text: str, ha: str = "left") -> None:
        """A callout from a model point to text at a sheet position."""
        at = self.to_sheet(model_xy)[0]
        self.sheet.leader((float(at[0]), float(at[1])), text_at, text, ha)

    def cut_plane(self, a: tuple[float, float], b: tuple[float, float], letter: str, sight: tuple[float, float]) -> None:
        """A cutting-plane line between model view-plane points a and b, for section `letter` seen along `sight` (view-plane direction).

        `sight_direction(this view's toward_viewer, up, the section's toward_viewer)` gives it. See Canvas.cut_plane for how it is drawn.
        """
        pa, pb = self.to_sheet(a)[0], self.to_sheet(b)[0]
        self.sheet.cut_plane((float(pa[0]), float(pa[1])), (float(pb[0]), float(pb[1])), letter, sight)

    def caption(self, name: str, detail: str = "", below: float | None = None) -> None:
        """Caption centred under the view, `below` sheet mm under its outline (default: clear of an overall dimension)."""
        sp = self.sheet.style.spacing
        x0, y0, x1, _ = self.box()
        drop = sp.dim_offset + sp.caption_drop if below is None else below
        self.sheet.caption((x0 + x1) / 2, y0 - drop, name, detail)

    def hatch(self, loops: Sequence[Polyline]) -> None:
        """Section hatching over closed loops given in this view's model coordinates."""
        verts: list[list[float]] = []
        codes: list[np.uint8] = []
        for loop in loops:
            s = self._on_paper(loop)
            verts.extend(s.tolist())
            codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(s) - 2) + [MplPath.CLOSEPOLY])
        if verts:
            self.sheet.ax.add_patch(PathPatch(MplPath(verts, codes), fc="none", ec=self.sheet.style.palette.dim, lw=0, hatch="////", alpha=0.9))
