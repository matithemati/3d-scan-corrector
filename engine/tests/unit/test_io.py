import numpy as np
import pytest

from scan_engine.geometry.io import StlError, detect_encoding, read_stl, weld, write_stl, write_stl_soup
from scan_engine.geometry.mesh import Mesh
from tests.fixtures import synthetic as syn


def edge_counts(mesh: Mesh):
    e = np.sort(np.vstack([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0, return_counts=True)[1]


@pytest.mark.parametrize("encoding", ["binary", "ascii"])
def test_round_trip_and_weld(tmp_path, encoding):
    mesh = syn.body_scan(step=20.0)
    p = tmp_path / "body.stl"
    write_stl(p, mesh, encoding)
    s = read_stl(p)
    assert s.encoding == encoding
    assert s.triangles.shape == (len(mesh.faces), 3, 3)
    np.testing.assert_allclose(s.triangles, mesh.triangles, atol=1e-3)
    w = weld(s.triangles)
    assert len(w.vertices) == len(np.unique(mesh.vertices.astype(np.float32), axis=0))
    assert (edge_counts(w) == 2).all()


def test_binary_file_whose_header_says_solid(tmp_path):
    p = tmp_path / "trap.stl"
    write_stl(p, syn.face_scan(step=10.0))
    raw = bytearray(p.read_bytes())
    raw[:5] = b"solid"
    p.write_bytes(raw)
    assert detect_encoding(p) == "binary"
    assert len(read_stl(p).triangles) > 0


def test_exporter_quirks_in_ascii(tmp_path):
    p = tmp_path / "quirk.stl"
    p.write_bytes(
        b"  SOLID x\r\nFACET NORMAL 0 0 1\r\nOUTER LOOP\r\nVERTEX 0 0 0\r\n"
        b"\tVERTEX 1e1 0 0\r\nVERTEX 0 +1.0E+1 0\r\n"
        b"ENDLOOP\r\nENDFACET\r\nENDSOLID\r\n"
    )
    np.testing.assert_allclose(read_stl(p).triangles[0], [[0, 0, 0], [10, 0, 0], [0, 10, 0]])


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"not an stl",
        b"solid empty\nendsolid\n",
        b"solid x\nvertex 0 0 0\nvertex 1 0 0\n",
        b"solid x\nvertex 0 0 0\nvertex 1 0 zz\nvertex 1 1 0\n",
        b" " * 80 + (1000).to_bytes(4, "little") + b"\0" * 50,  # cut short
    ],
)
def test_bad_files_raise_a_readable_error(tmp_path, data):
    p = tmp_path / "bad.stl"
    p.write_bytes(data)
    with pytest.raises(StlError):
        read_stl(p)


def test_nan_is_rejected(tmp_path):
    tris = syn.soup(syn.face_scan(step=10.0))
    tris[3, 1, 2] = np.nan
    p = tmp_path / "nan.stl"
    write_stl_soup(p, tris)
    with pytest.raises(StlError, match="invalid"):
        read_stl(p)


def test_tolerance_weld_closes_jittered_soup():
    mesh = syn.body_scan(step=20.0)
    tris = syn.jitter_soup(syn.soup(mesh), 0.002)
    assert (edge_counts(weld(tris)) == 1).any()  # exact matching is not enough
    w = weld(tris, tolerance=0.02)
    assert (edge_counts(w) == 2).all()
    assert abs(w.volume() / mesh.volume() - 1) < 1e-3


def test_negative_zero_welds_with_zero():
    t = np.array([[[0.0, 0, 0], [1, 0, 0], [0, 1, 0]], [[-0.0, 0, 0], [0, 1, 0], [-1, 0, 0]]], np.float32)
    assert len(weld(t).vertices) == 4
