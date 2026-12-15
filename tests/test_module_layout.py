"""Regression coverage for public imports after the module split."""
import importlib

import numpy as np
import pytest
import simplestoragering as ssr


@pytest.mark.parametrize("module,names", [
    ("lattice_utils", ["element_index"]),
    ("lattice_io.opa", ["output_opa_file", "read_opa_file"]),
    ("lattice_io.elegant", ["output_elegant_file"]),
    ("lattice_io.native", ["read_lattice_file", "write_lattice_file"]),
    ("lattice_io.python_writer", ["write_python_lattice_file"]),
    ("correction", ["adjust_tunes", "chromaticity_correction"]),
    ("longitudinal", ["track_alpha_c", "calculate_eta_from_alpha"]),
    ("find_aperture.dynamic_aperture", ["XDeltaLines", "XDeltaGrid", "XYGrid", "NLine"]),
    ("find_aperture.momentum_aperture", ["LocalMomentumAperture", "DynamicAperturePolyhedron"]),
    ("tune", ["tune_analysis", "tune_shift", "TuneScan"]),
    ("normal_form", ["NormalForm", "compute_normal_form"]),
])
def test_public_imports_resolve_to_implementation(module, names):
    implementation = importlib.import_module("simplestoragering." + module)
    for name in names:
        assert getattr(ssr, name) is getattr(implementation, name)


def test_format_constants_live_in_lattice_io_modules_only():
    from simplestoragering.lattice_io import native, opa

    for name in ("FORMAT_NAME", "FORMAT_VERSION", "DEFAULT_EXTENSION",
                 "THIN_MULTIPOLE_LENGTH"):
        assert not hasattr(ssr, name)

    assert native.FORMAT_NAME == "simplestoragering-lattice"
    assert native.FORMAT_VERSION == 1
    assert native.DEFAULT_EXTENSION == ".slr"
    assert opa.THIN_MULTIPOLE_LENGTH == 0.001


@pytest.mark.parametrize("grid", [
    lambda: ssr.XYGrid(xlist=[0, 0.002], ylist=[1e-6]),
    lambda: ssr.XDeltaGrid(xlist=[0, 0.002], delta_list=[0]),
])
def test_moved_grids_track_survival_and_loss(grid):
    ssr.set_ref_energy(2200)
    ring = ssr.CSLattice([ssr.Drift("D", length=1, Ax=0.001, Ay=0.001)])
    scan = grid()
    scan.search(ring, n_turns=2)
    assert scan.data.shape == (2, 5)
    np.testing.assert_array_equal(scan.data[:, 2], [0, 1])


def test_element_index_groups_repeated_names():
    ssr.set_ref_energy(2200)
    ring = ssr.CSLattice([ssr.Mark("A"), ssr.Mark("B"), ssr.Mark("A")])
    indices = ssr.element_index(ring)
    assert indices["A"] == [0, 2]
    assert indices["B"] == [1]


def test_lattice_name_is_used_for_default_export_file_names(tmp_path, monkeypatch):
    ssr.set_ref_energy(2200)
    ring = ssr.CSLattice([ssr.Drift("D", length=1, Ax=0.001, Ay=0.001)], name="test_ring")
    assert ring.name == "test_ring"
    assert (ring * 2).name == "test_ring"

    monkeypatch.chdir(tmp_path)
    ssr.output_opa_file(ring)
    ssr.output_elegant_file(ring)
    assert (tmp_path / "test_ring.opa").is_file()
    assert (tmp_path / "test_ring.lte").is_file()
