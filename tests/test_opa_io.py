import copy

import numpy as np
import pytest

import simplestoragering as ssr
from simplestoragering.components import LineEnd
from simplestoragering.globalvars import refEnergy
from simplestoragering.lattice_io.opa import THIN_MULTIPOLE_LENGTH


def test_read_opa_converts_thin_multipole_to_1mm_octupole(tmp_path):
    opa = """
    energy = 2.200000;
    d : drift, l = 0.010000;
    ok : multipole, n = 4, k = -1.000000;
    slice : d, ok, d;
    ring : 2*slice;
    """
    path = tmp_path / "thin.opa"
    path.write_text(opa, encoding="utf-8")

    ring = ssr.read_opa_file(path)

    assert ring.n_periods == 2
    assert refEnergy() == pytest.approx(2200.0)
    assert ring.length == pytest.approx(2 * 0.020)
    assert not any(ele.length < 0 for ele in ring.elements)
    assert all(a.s <= b.s + 1e-12 for a, b in zip(ring.elements, ring.elements[1:]))

    elements = [ele for ele in ring.elements if not isinstance(ele, LineEnd)]
    assert [type(ele) for ele in elements] == [ssr.Drift, ssr.Octupole, ssr.Drift]
    assert elements[0].length == pytest.approx(0.0095)
    assert elements[1].length == pytest.approx(THIN_MULTIPOLE_LENGTH)
    assert elements[1].k3 == pytest.approx(6 * (-1.0) / THIN_MULTIPOLE_LENGTH)
    assert elements[2].length == pytest.approx(0.0095)


def test_read_opa_rejects_unsupported_multipole_order(tmp_path):
    opa = """
    d : drift, l = 0.010000;
    m : multipole, n = 5, k = 1.0;
    ring : d, m, d;
    """
    path = tmp_path / "unsupported.opa"
    path.write_text(opa, encoding="utf-8")

    with pytest.raises(NotImplementedError):
        ssr.read_opa_file(path)


def test_read_opa_rejects_thin_multipole_without_adjacent_drift(tmp_path):
    opa = """
    m : multipole, n = 4, k = 1.0;
    ring : m;
    """
    path = tmp_path / "no_drift.opa"
    path.write_text(opa, encoding="utf-8")

    with pytest.raises(ValueError, match="adjacent drift"):
        ssr.read_opa_file(path)


def test_output_then_read_opa_preserves_length_and_octupole_strength(tmp_path):
    ssr.set_ref_energy(2200)

    octupole = ssr.Octupole("O", length=0.1, k3=1000.0, n_slices=4)
    ring = ssr.CSLattice(
        [ssr.Drift("D1", length=0.2), octupole, ssr.Drift("D2", length=0.2)],
        name="test_ring",
    )
    original_length = ring.length
    original_octupole_strength = sum(
        ele.k3 * ele.length for ele in ring.elements if isinstance(ele, ssr.Octupole))

    ssr.output_opa_file(ring, str(tmp_path / "test_ring"))
    read_ring = ssr.read_opa_file(tmp_path / "test_ring.opa")

    assert read_ring.length == pytest.approx(original_length)
    assert not any(ele.length < 0 for ele in read_ring.elements)
    assert all(a.s <= b.s + 1e-12 for a, b in zip(read_ring.elements, read_ring.elements[1:]))

    read_octupole_strength = sum(
        ele.k3 * ele.length for ele in read_ring.elements if isinstance(ele, ssr.Octupole))
    assert read_octupole_strength == pytest.approx(original_octupole_strength)
    assert all(isinstance(ele, ssr.Octupole) and ele.length == pytest.approx(0.001)
               for ele in read_ring.elements if isinstance(ele, ssr.Octupole))


def test_opa_roundtrip_hoa7ba_ring_parameters_and_driving_terms(HOA7BA, tmp_path):
    """Export HOA7BA to OPA, read it back, and compare physical observables.

    OPA files contain no RF cavity, so the known RF cavity is re-attached to
    the loaded lattice only to make the longitudinal ring parameters
    comparable.  The rest of the comparison is a pure OPA round-trip.
    """
    original = copy.deepcopy(HOA7BA)
    original.linear_optics()

    ssr.output_opa_file(original, str(tmp_path / "hoa7ba"))
    loaded = ssr.read_opa_file(tmp_path / "hoa7ba.opa")

    assert not any(ele.length < 0 for ele in loaded.elements)
    assert all(a.s <= b.s + 1e-12 for a, b in zip(loaded.elements, loaded.elements[1:]))
    assert loaded.RFCavity is None
    loaded.RFCavity = original.RFCavity.copy()
    loaded.linear_optics()

    ring_parameter_names = [
        "length", "angle", "abs_angle", "nux", "nuy",
        "I1", "I2", "I3", "I4", "I5", "U0",
        "Jx", "Jy", "Js", "sigma_e", "emittance",
        "tau0", "tau_s", "tau_x", "tau_y",
        "alpha", "etap", "f_c",
        "natural_xi_x", "natural_xi_y", "xi_x", "xi_y",
        "nuz", "sigma_z",
    ]
    for name in ring_parameter_names:
        assert getattr(loaded, name) == pytest.approx(
            getattr(original, name), rel=1e-9, abs=0.0), name

    original_terms = original.driving_terms(verbose=False)
    loaded_terms = loaded.driving_terms(verbose=False)
    term_names = [
        "f21000", "f30000", "f10110", "f10020", "f10200",
        "f31000", "f40000", "f20110", "f11200",
        "f20020", "f20200", "f00310", "f00400",
        "h22000", "h11110", "h00220",
    ]
    for name in term_names:
        np.testing.assert_allclose(
            complex(getattr(loaded_terms, name)),
            complex(getattr(original_terms, name)),
            rtol=1e-8, atol=1e-12, err_msg=name,
        )
    np.testing.assert_allclose(
        loaded_terms.adts(), original_terms.adts(), rtol=1e-8, atol=1e-6)
