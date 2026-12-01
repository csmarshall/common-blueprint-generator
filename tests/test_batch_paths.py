"""One SVG path per line class per view, not one per polyline (#29).

The dash and path-count checks read the SVG and the raster, so they do not share code with the drawing under test. They cannot show that a
batched sheet looks identical on a real part: that was judged by pixel diff and by eye on real sheets.
"""

from __future__ import annotations

import io
import re

import matplotlib.pyplot as plt
import numpy as np

from blueprint.geometry import Projection
from blueprint.sheet import Sheet, View


def _zigzag(i: int, n: int = 8) -> np.ndarray:
    x = np.arange(n, dtype=float)
    return np.column_stack([x * 3 + i * 0.5, i * 2.0 + (x % 2)])


def _svg(sheet: Sheet) -> str:
    buf = io.StringIO()
    with plt.rc_context({"svg.hashsalt": "common-blueprint-generator"}):
        sheet.fig.savefig(buf, format="svg", metadata={"Date": None})
    return buf.getvalue()


def _draw(hidden: list[np.ndarray], visible: list[np.ndarray]) -> Sheet:
    sheet = Sheet("B")
    View(sheet, Projection(visible, hidden), (100, 100), 1.0).draw()
    return sheet


def test_a_dense_view_draws_one_line_per_class() -> None:
    sheet = Sheet("B")
    before = len(sheet.ax.lines)
    View(sheet, Projection([_zigzag(i) for i in range(500)], [_zigzag(i + 1000) for i in range(500)]), (100, 100), 1.0).draw()
    assert len(sheet.ax.lines) - before == 2  # hidden and visible, not 1000


def test_the_svg_path_count_does_not_grow_with_the_polylines() -> None:
    def paths(n: int) -> int:
        return len(re.findall(r"<path ", _svg(_draw([_zigzag(i) for i in range(n)], [_zigzag(i + 1000) for i in range(n)]))))

    assert paths(400) == paths(5)


def test_each_polyline_is_its_own_subpath_in_the_svg() -> None:
    svg = _svg(_draw([_zigzag(i) for i in range(30)], []))
    data = max(re.findall(r' d="([^"]*)"', svg), key=lambda d: d.count("M"))
    assert data.count("M") == 30 and "nan" not in data.lower()


def test_dashes_restart_at_each_polyline() -> None:
    """Two separate collinear hidden lines: the second, drawn after the first, rasterises exactly as it does alone, so its dash phase starts afresh."""
    a, b = np.array([[0.0, 0.0], [6.0, 0.0]]), np.array([[6.5, 0.0], [12.5, 0.0]])

    def raster(hidden: list[np.ndarray]) -> tuple[np.ndarray, float, float]:
        sheet = Sheet("B")
        view = View(sheet, Projection([], hidden), (100, 100), 1.0).draw()
        sheet.fig.canvas.draw()
        (x0, _), (x1, _) = view.to_sheet(b[0])[0], view.to_sheet(b[1])[0]
        img = np.asarray(sheet.fig.canvas.buffer_rgba())[..., :3].astype(int)  # type: ignore[attr-defined]
        return img, x0 / sheet.w * img.shape[1], x1 / sheet.w * img.shape[1]

    both, x0, x1 = raster([a, b])
    alone, _, _ = raster([b])
    cols = slice(int(x0) - 1, int(x1) + 2)
    assert np.array_equal(both[:, cols], alone[:, cols])
    dark = (765 - alone[:, int(x0) : int(x0) + 6].sum(axis=2)).max()
    assert dark > 100  # and it opens on a dash, not a gap


def test_output_is_deterministic() -> None:
    hidden, visible = [_zigzag(i) for i in range(50)], [_zigzag(i + 100) for i in range(50)]
    assert _svg(_draw(hidden, visible)) == _svg(_draw(hidden, visible))


def test_axis_aligned_lines_are_batched_apart_and_snapped() -> None:
    """Agg snaps an all-horizontal/vertical path to pixel centres; batched with curves it would not be, so the crisp edges of a box would blur."""
    box = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0], [0.0, 0.0]])
    sheet = Sheet("B")
    View(sheet, Projection([box, _zigzag(1), _zigzag(2)], []), (100, 100), 1.0).draw()
    snaps = sorted(line.get_snap() for line in sheet.ax.lines if len(line.get_xydata()) in (5, 17))
    assert snaps == [False, True]


def test_a_box_rasterises_the_same_among_other_lines() -> None:
    box = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0], [0.0, 0.0]])

    def raster(visible: list[np.ndarray]) -> np.ndarray:
        sheet = Sheet("B")
        view = View(sheet, Projection(visible, []), (100, 100), 1.0).draw()
        sheet.fig.canvas.draw()
        img = np.asarray(sheet.fig.canvas.buffer_rgba())[..., :3].astype(int)  # type: ignore[attr-defined]
        (x0, y0), (x1, y1) = view.to_sheet(box[0])[0], view.to_sheet(box[2])[0]
        sx, sy = img.shape[1] / sheet.w, img.shape[0] / sheet.h
        return img[int((sheet.h - y1) * sy) - 3 : int((sheet.h - y0) * sy) + 3, int(x0 * sx) - 3 : int(x1 * sx) + 3]

    assert np.array_equal(raster([box]), raster([box, *[_zigzag(i) + 200 for i in range(40)]]))


def _staircase(n: int) -> np.ndarray:
    """An axis-aligned polyline of n vertices (alternating horizontal and vertical steps)."""
    k = np.arange(n)
    return np.column_stack([(k + 1) // 2 * 0.1, k // 2 * 0.1])


def test_axis_aligned_polylines_over_the_snap_vertex_limit_are_not_snapped() -> None:
    """Agg never snaps a path of more than 1024 vertices, so a long staircase goes to the unsnapped group.

    The 1500 vertices are a literal, so the test does not follow the constant.
    """
    sheet = Sheet("B")
    View(sheet, Projection([_staircase(1500), _staircase(20) + 100], []), (100, 100), 1.0).draw()
    by_size = {len(line.get_xydata()): line.get_snap() for line in sheet.ax.lines}
    assert by_size[1500] is False and by_size[20] is True


def test_matplotlib_simplification_merges_or_drops_no_subpath() -> None:
    """Batching puts every polyline through matplotlib's path simplifier; short ones, on both sides of its threshold, must all survive as subpaths."""
    short = [np.array([[i * 0.7, 0.0], [i * 0.7 + 0.05, 0.02]]) for i in range(150)]
    svg = _svg(_draw(short, short))
    data = max(re.findall(r' d="([^"]*)"', svg), key=lambda d: d.count("M"))
    assert data.count("M") == 150
