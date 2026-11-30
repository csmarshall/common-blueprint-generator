"""Douglas-Peucker simplification of mesh-sourced polylines, in paper millimetres, at draw time.

The checks are against hand-made polylines whose answer is known (a straight run, a circle of known radius), so they do not share code with the function
under test. They cannot show that 0.02 mm is visually fine: that was judged by eye on real sheets.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from matplotlib.lines import Line2D

import blueprint.geometry as geometry
from blueprint.geometry import Projection, load_shape, project, section_view, simplify_polyline
from blueprint.mesh import MeshModel
from blueprint.sheet import Sheet, View
from blueprint.style import Style


def _subpaths(lines: Sequence[Line2D]) -> list[np.ndarray]:
    """The polylines drawn, one per subpath: a view draws each line class as one Line2D whose polylines are separated by NaN rows."""
    out: list[np.ndarray] = []
    for line in lines:
        xy = line.get_xydata()
        cuts = np.flatnonzero(np.isnan(xy[:, 0]))
        out.extend(part for part in np.split(xy, cuts) if len(part))
    return [p[~np.isnan(p[:, 0])] for p in out]


def _drawn_points(sheet: Sheet) -> int:
    return sum(len(p) for p in _subpaths(sheet.ax.lines))


def _circle(n: int, r: float = 40.0) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def _max_deviation(original: np.ndarray, simplified: np.ndarray) -> float:
    """Largest distance from any original point to the simplified polyline's segments."""
    worst = 0.0
    for p in original:
        best = np.inf
        for a, b in zip(simplified[:-1], simplified[1:], strict=True):
            ab = b - a
            t = 0.0 if not ab.any() else float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1))
            best = min(best, float(np.linalg.norm(p - (a + t * ab))))
        worst = max(worst, best)
    return worst


def test_collinear_points_are_removed_and_endpoints_kept() -> None:
    line = np.column_stack([np.linspace(0, 10, 50), np.linspace(0, 5, 50)])
    out = simplify_polyline(line, 0.02)
    assert np.array_equal(out, line[[0, -1]])


def test_endpoints_are_kept_exactly_and_deviation_is_within_tolerance() -> None:
    pts = _circle(2000)
    out = simplify_polyline(pts, 0.02)
    assert len(out) < len(pts) / 10
    assert np.array_equal(out[0], pts[0]) and np.array_equal(out[-1], pts[-1])
    assert _max_deviation(pts, out) <= 0.02 + 1e-12


def test_a_corner_is_kept() -> None:
    pts = np.array([[0, 0], [5, 0], [10, 0], [10, 5], [10, 10.0]])
    assert np.array_equal(simplify_polyline(pts, 0.02), pts[[0, 2, 4]])


def test_is_idempotent_and_deterministic() -> None:
    pts = _circle(1500)
    once = simplify_polyline(pts, 0.02)
    assert np.array_equal(simplify_polyline(pts, 0.02).tobytes(), once.tobytes())
    assert np.array_equal(simplify_polyline(once, 0.02), once)


def test_short_polylines_and_loops_are_safe() -> None:
    two = np.array([[0, 0], [1.0, 1]])
    assert np.array_equal(simplify_polyline(two, 0.02), two)
    loop = _circle(500)
    loop[-1] = loop[0]
    out = simplify_polyline(loop, 0.02)
    assert np.array_equal(out[0], loop[0]) and np.array_equal(out[-1], loop[-1]) and len(out) > 4


def _sheet_with(points: np.ndarray, from_mesh: bool, scale: float = 1.0) -> Sheet:
    sheet = Sheet("B")
    View(sheet, Projection([points], [], from_mesh=from_mesh), (150, 150), scale).draw()
    return sheet


def test_a_mesh_sheet_draws_fewer_points_and_a_step_sheet_is_untouched() -> None:
    pts = _circle(5000)
    base = Sheet("B")
    n_base = _drawn_points(base)
    step, mesh = _sheet_with(pts, False), _sheet_with(pts, True)
    assert _drawn_points(step) - n_base >= 5000
    assert _drawn_points(mesh) - n_base < 500


def test_the_tolerance_is_in_paper_millimetres() -> None:
    """The same 0.03 mm wobble (view mm) survives at 1:1 and disappears at 1:10, where it is 0.003 mm on the paper."""
    x = np.linspace(0, 50, 201)
    wobble = np.column_stack([x, 0.03 * (np.arange(201) % 2)])
    keep_full = _drawn_points(_sheet_with(wobble, True, 1.0)) - _drawn_points(Sheet("B"))
    keep_tenth = _drawn_points(_sheet_with(wobble, True, 0.1)) - _drawn_points(Sheet("B"))
    assert keep_full > 100 and keep_tenth == 2


def test_the_tolerance_comes_from_the_style() -> None:
    pts = _circle(2000)
    sheet = Sheet("B", replace(Style(), spacing=replace(Style().spacing, simplify_tolerance=1.0)))
    View(sheet, Projection([pts], [], from_mesh=True), (150, 150), 1.0).draw()
    assert _drawn_points(sheet) < _drawn_points(_sheet_with(pts, True))


def test_scaled_and_cropped_projections_keep_their_source() -> None:
    proj = Projection([_circle(10)], [], from_mesh=True)
    assert proj.scaled(2.0).from_mesh and proj.cropped((0, 0), 5.0).from_mesh


def test_projection_source_flag(block_stl: Path, block_step: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    up, toward = (0, 1, 0), (0, 0, 1)
    assert not project(load_shape(block_step), toward, up).from_mesh  # exact geometry
    occ = load_shape(block_stl)
    assert not isinstance(occ, MeshModel) and project(occ, toward, up).from_mesh  # sewn STL
    assert section_view(occ, (12, 0, 0), (1, 0, 0), up).from_mesh
    assert not section_view(load_shape(block_step), (12, 0, 0), (1, 0, 0), up).from_mesh
    monkeypatch.setattr(geometry, "MESH_FAST_MIN_TRIANGLES", 10)
    assert project(load_shape(block_stl), toward, up).from_mesh  # fast path


def test_hidden_specks_are_dropped_from_a_mesh_sheet_only() -> None:
    """A hidden fragment shorter than the tolerance cannot show (butt caps); a visible one is kept, as its round cap does."""
    speck, real = np.array([[10.0, 10.0], [10.01, 10.0]]), np.array([[0.0, 0.0], [5.0, 0.0]])
    for from_mesh, expected in ((True, 2), (False, 3)):
        sheet = Sheet("B")
        before = len(sheet.ax.lines)
        View(sheet, Projection([speck], [speck, real], from_mesh=from_mesh), (100, 100), 1.0).draw()
        assert len(_subpaths(sheet.ax.lines[before:])) == expected


def _abutting(total: float, pieces: int, y: float = 0.0) -> list[np.ndarray]:
    xs = np.linspace(0, total, pieces + 1)
    return [np.array([[a, y], [b, y]]) for a, b in zip(xs[:-1], xs[1:], strict=True)]


def test_chain_polylines_joins_abutting_pieces_keeping_the_outer_ends() -> None:
    from blueprint.mesh import chain_polylines

    pieces = _abutting(2.0, 200)
    pieces[7], pieces[40] = pieces[7][::-1], pieces[40][::-1]  # direction and order must not matter
    chained = chain_polylines(pieces[::-1])
    assert len(chained) == 1 and len(chained[0]) == 201
    assert {tuple(chained[0][0]), tuple(chained[0][-1])} == {(0.0, 0.0), (2.0, 0.0)}
    t_junction = [*_abutting(2.0, 2), np.array([[1.0, 0.0], [1.0, 1.0]])]
    assert len(chain_polylines(t_junction)) == 3  # three lines meet: nothing is joined
    assert [c.tobytes() for c in chain_polylines(pieces)] == [c.tobytes() for c in chain_polylines(pieces)]


def test_abutting_sub_tolerance_hidden_fragments_survive_as_one_line() -> None:
    """A 2 mm hidden line delivered as 200 pieces of 0.01 mm is one line, not 200 specks to drop."""
    from blueprint.mesh import chain_polylines

    pieces = _abutting(2.0, 200)
    far = np.array([[50.0, 50.0], [50.01, 50.0]])  # a real, isolated speck
    sheet = Sheet("B")
    before = len(sheet.ax.lines)
    View(sheet, Projection([np.array([[0.0, 9.0], [5.0, 9.0]])], chain_polylines(pieces) + [far], from_mesh=True), (100, 100), 1.0).draw()
    drawn = _subpaths(sheet.ax.lines[before:])
    assert len(drawn) == 2  # the visible line and the chained hidden one; the speck is gone
    assert abs(float(np.ptp(drawn[0][:, 0])) - 2.0) < 1e-9


def test_hidden_lines_are_simplified_too() -> None:
    sheet = Sheet("B")
    before = _drawn_points(sheet)
    View(sheet, Projection([_circle(10)], [_circle(3000)], from_mesh=True), (150, 150), 1.0).draw()
    assert _drawn_points(sheet) - before < 600


def test_sewn_stl_sheet_is_smaller_than_unsimplified(block_stl: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The OCC-from-STL path: HLR gives one polyline per facet edge; chained and thinned the sheet draws fewer, and the same overall outline."""
    from blueprint.layout import auto_sheet

    def draw(simplify: bool) -> tuple[int, int, tuple[float, float]]:
        with monkeypatch.context() as m:
            if not simplify:  # the sheet as it was drawn before this change: one polyline per facet edge, nothing thinned
                m.setattr(geometry, "_chained", lambda view: replace(view, from_mesh=False))
            sheet = Sheet("B")
            layout = auto_sheet(sheet, load_shape(block_stl), views=("FRONT", "TOP", "RIGHT"))
        first = len(sheet.ax.lines)
        for v in layout.views.values():
            v.draw()
        lines = _subpaths(sheet.ax.lines[first:])
        xs = np.concatenate([ln[:, 0] for ln in lines])
        return len(lines), sum(len(ln) for ln in lines), (float(xs.min()), float(xs.max()))

    on, off = draw(True), draw(False)
    assert on[0] < off[0] and on[1] < off[1]
    assert on[2] == pytest.approx(off[2])


def test_step_render_is_identical_with_simplification_in_the_code(block_step: Path, tmp_path: Path) -> None:
    """A STEP model drawn with the mesh gate forced off and left as it is give the same lines, point for point."""
    from blueprint.layout import auto_sheet

    def lines(force_off: bool) -> list[bytes]:
        sheet = Sheet("B")
        layout = auto_sheet(sheet, load_shape(block_step), views=("FRONT", "TOP", "RIGHT", "ISOMETRIC"))
        for v in layout.views.values():
            assert not v.proj.from_mesh
            if force_off:
                v.proj = replace(v.proj, from_mesh=False)
            v.draw()
        return [ln.get_xydata().tobytes() for ln in sheet.ax.lines]

    assert lines(True) == lines(False)


def test_cropped_and_sectioned_mesh_views_draw(block_stl: Path) -> None:
    sheet = Sheet("B")
    occ = load_shape(block_stl)
    section = section_view(occ, (12, 0, 0), (1, 0, 0), (0, 1, 0))
    assert section.from_mesh and section.section
    View(sheet, section, (100, 100), 2.0).draw()
    crop = project(occ, (0, 0, 1), (0, 1, 0)).cropped((12, 12), 6.0)
    assert crop.from_mesh and crop.clip is not None
    View(sheet, crop, (100, 100), 2.0).draw()
    assert sheet.ax.patches  # the hatch of the mesh section went through the same simplification


def _hidden_drawn(hidden: list[np.ndarray]) -> list[np.ndarray]:
    sheet = Sheet("B")
    before = len(sheet.ax.lines)
    View(sheet, Projection([np.array([[0.0, 9.0], [5.0, 9.0]])], hidden, from_mesh=True), (100, 100), 1.0).draw()
    return _subpaths(sheet.ax.lines[before:-1])  # hidden is drawn first and the one visible line last


def test_a_branching_network_of_sub_tolerance_pieces_survives() -> None:
    """A 2 mm hidden line of 0.01 mm pieces with a 0.01 mm tick at every node: every node has degree 3, so nothing chains, yet the whole shows."""
    spine = _abutting(2.0, 200)
    ticks = [np.array([[x, 0.0], [x, 0.01]]) for x in np.linspace(0, 2.0, 201)]
    assert len(_hidden_drawn(spine + ticks)) == 401


def test_a_duplicated_network_of_sub_tolerance_pieces_survives() -> None:
    pieces = _abutting(2.0, 200)
    assert len(_hidden_drawn(pieces + [p[::-1].copy() for p in pieces])) == 400


def test_a_tiny_isolated_network_is_dropped_as_a_whole() -> None:
    tiny = [np.array([[10.0, 10.0], [10.01, 10.0]]), np.array([[10.01, 10.0], [10.01, 10.01]]), np.array([[10.01, 10.01], [10.0, 10.0]])]
    assert _hidden_drawn(tiny) == []  # a 0.01 mm triangle of three pieces


def test_a_section_of_a_sewn_stl_has_its_pieces_chained(block_stl: Path) -> None:
    """section_view must chain the mesh result like project() does: nothing left in it still joins end to end."""
    from blueprint.mesh import chain_polylines

    occ = load_shape(block_stl)
    section = section_view(occ, (12, 0, 0), (1, 0, 0), (0, 1, 0))
    assert len(chain_polylines(section.visible)) == len(section.visible)
    unchained = geometry.project(occ, (1, 0, 0), (0, 1, 0))
    assert not unchained.from_mesh or len(unchained.visible) <= len(section.visible) + 50  # project() chains too, so the two are comparable


def test_the_hatch_of_a_mesh_section_is_simplified() -> None:
    loop = _circle(3000)
    counts = {}
    for from_mesh in (True, False):
        sheet = Sheet("B")
        View(sheet, Projection([_circle(10)], [], from_mesh=from_mesh), (150, 150), 1.0).hatch([loop])
        counts[from_mesh] = len(sheet.ax.patches[-1].get_path().vertices)
    assert counts[True] < 600 < counts[False]
