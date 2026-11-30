"""Douglas-Peucker simplification of mesh-sourced polylines, in paper millimetres, at draw time.

The checks are against hand-made polylines whose answer is known (a straight run, a circle of known radius), so they do not share code with the function
under test. They cannot show that 0.02 mm is visually fine: that was judged by eye on real sheets.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import blueprint.geometry as geometry
from blueprint.geometry import Projection, load_shape, project, section_view, simplify_polyline
from blueprint.mesh import MeshModel
from blueprint.sheet import Sheet, View
from blueprint.style import Style


def _drawn_points(sheet: Sheet) -> int:
    return sum(len(line.get_xdata()) for line in sheet.ax.lines)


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
        assert len(sheet.ax.lines) - before == expected
