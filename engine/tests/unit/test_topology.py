import numpy as np
import pytest

from scan_engine.geometry.cut import cap, keep_above
from scan_engine.geometry.mesh import Mesh
from scan_engine.geometry.repair import crossing_faces
from scan_engine.geometry.topology import analyse, components, edges_of, non_manifold_vertices
from tests.fixtures import synthetic as syn

TETRA = Mesh(
    np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float),
    np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]),
)


def join(*meshes: Mesh) -> Mesh:
    offsets = np.cumsum([0] + [len(m.vertices) for m in meshes[:-1]])
    return Mesh(
        np.vstack([m.vertices for m in meshes]),
        np.vstack([m.faces + o for m, o in zip(meshes, offsets, strict=True)]),
    )


def test_clean_mesh_has_no_findings():
    t = analyse(syn.body_scan())
    assert t.watertight and not t.inside_out
    assert (t.boundary_loops, t.non_manifold_edges, t.duplicate_faces, t.components) == (0, 0, 0, 1)


def test_each_defect_is_counted():
    body = syn.body_scan()
    holes = syn.punch_hole(syn.punch_hole(body, (0, 1200, 105), 40), (0, 1200, -105), 40)
    t = analyse(holes)
    assert t.boundary_loops == 2 and not t.watertight

    t = analyse(syn.add_islands(body, 7))
    assert (t.components, t.small_components) == (8, 7)

    faces = body.faces.copy()
    faces[100:103] = faces[100:103, ::-1]
    assert analyse(Mesh(body.vertices, faces)).inconsistent_edges > 0

    t = analyse(Mesh(body.vertices, np.vstack([body.faces, body.faces[:4], body.faces[9:11, ::-1]])))
    assert t.duplicate_faces == 6 and t.non_manifold_edges > 0

    t = analyse(Mesh(body.vertices, np.vstack([body.faces, [[5, 5, 9], [3, 4, 3]]])))
    assert t.degenerate_faces == 2

    assert analyse(Mesh(body.vertices, body.faces[:, ::-1])).inside_out


def test_joining_close_points_keeps_a_closed_mesh_closed():
    from scan_engine.geometry.io import weld

    t = analyse(weld(syn.soup(syn.body_scan(step=8.0)), 0.05))
    assert t.degenerate_faces > 0 and t.watertight


def test_edges_match_a_plain_count():
    m = syn.face_scan(step=10.0)
    e = edges_of(m.faces)
    plain: dict[tuple[int, int], int] = {}
    for f in m.faces.tolist():
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            plain[min(a, b), max(a, b)] = plain.get((min(a, b), max(a, b)), 0) + 1
    assert {tuple(k): c for k, c in zip(e.ends.tolist(), e.count.tolist(), strict=True)} == plain


def test_component_labels_start_with_the_largest():
    count, label = components(join(TETRA, syn.face_scan(step=10.0)))
    assert count == 2 and set(label[:4]) == {1} and set(label[4:]) == {0}


def test_vertex_shared_by_two_solids_is_non_manifold():
    other = TETRA.vertices[1:] * -1
    m = Mesh(
        np.vstack([TETRA.vertices, other]),
        np.vstack([TETRA.faces, [[0, 4, 5], [0, 6, 4], [0, 5, 6], [4, 6, 5]]]),
    )
    assert analyse(m).non_manifold_edges == 0
    assert non_manifold_vertices(m) == 1
    assert non_manifold_vertices(TETRA) == 0


def test_self_intersection():
    assert not crossing_faces(syn.body_scan()).any()
    moved = Mesh(TETRA.vertices + 0.2, TETRA.faces)
    assert crossing_faces(join(TETRA, moved)).any()


@pytest.mark.parametrize("height", [30.0, 400.0, 1200.0, 1605.0])
def test_cut_and_cap_stays_watertight(height):
    body = syn.body_scan()
    above, rim = keep_above(body, height)
    closed = cap(above, rim)
    t = analyse(closed)
    assert t.watertight and not t.inside_out
    assert closed.bounds[0][1] == pytest.approx(height)
    below, rim2 = keep_above(body.transformed(np.diag([1.0, -1, -1, 1])), -height)
    assert closed.volume() + cap(below, rim2).volume() == pytest.approx(body.volume(), rel=1e-6)


def test_cap_with_a_hole_in_it():
    """A tube: the cap must be a ring, not a disc."""
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ring = np.column_stack([np.cos(a), np.sin(a)])
    vs, fs = [], []
    for r, flip in ((10.0, False), (6.0, True)):
        n = sum(len(v) for v in vs)
        vs += [np.insert(ring * r, 1, y, axis=1) for y in (0.0, 5.0)]
        i = np.arange(40)
        j = (i + 1) % 40
        quad = np.vstack([np.column_stack([i, i + 40, j]), np.column_stack([j, i + 40, j + 40])]) + n
        fs.append(quad[:, ::-1] if flip else quad)
    above, rim = keep_above(Mesh(np.vstack(vs), np.vstack(fs)), 2.0)
    closed = cap(above, rim)
    bottom = closed.triangles[(closed.triangles[:, :, 1] == 2.0).all(axis=1)]
    area = (
        np.linalg.norm(np.cross(bottom[:, 1] - bottom[:, 0], bottom[:, 2] - bottom[:, 0]), axis=1).sum() / 2
    )
    assert area == pytest.approx(np.pi * (100 - 36), rel=0.01)
    assert analyse(closed).boundary_loops == 2  # only the open top remains
