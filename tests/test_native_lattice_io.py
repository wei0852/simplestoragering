import ast
import copy

import numpy as np
import pytest

import simplestoragering as ssr
from simplestoragering.components import LineEnd
from simplestoragering.lattice_io.native import FORMAT_NAME, FORMAT_VERSION


def test_write_then_read_native_hoa7ba_roundtrip(HOA7BA, tmp_path):
    """A native .slr round-trip preserves ring parameters and RDTs."""
    original = copy.deepcopy(HOA7BA)
    original.linear_optics()

    path = ssr.write_lattice_file(original, tmp_path / "hoa7ba")
    assert path.suffix == ".slr"

    loaded = ssr.read_lattice_file(path)
    assert loaded.n_periods == original.n_periods
    assert loaded.length == pytest.approx(original.length, rel=1e-12, abs=0.0)
    assert loaded.RFCavity is not None
    assert not any(ele.length < 0 for ele in loaded.elements)
    assert all(a.s <= b.s + 1e-12 for a, b in zip(loaded.elements, loaded.elements[1:]))

    loaded.linear_optics()
    parameter_names = [
        "length", "angle", "abs_angle", "nux", "nuy",
        "I1", "I2", "I3", "I4", "I5", "U0",
        "Jx", "Jy", "Js", "sigma_e", "emittance",
        "tau0", "tau_s", "tau_x", "tau_y",
        "alpha", "etap", "f_c",
        "natural_xi_x", "natural_xi_y", "xi_x", "xi_y",
        "nuz", "sigma_z",
    ]
    for name in parameter_names:
        assert getattr(loaded, name) == pytest.approx(
            getattr(original, name), rel=1e-12, abs=0.0), name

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
            rtol=1e-10, atol=1e-14, err_msg=name,
        )
    np.testing.assert_allclose(
        loaded_terms.adts(), original_terms.adts(), rtol=1e-10, atol=1e-8)


def test_native_file_is_literal_data_and_format_header(tmp_path):
    ssr.set_ref_energy(2200)
    ring = ssr.CSLattice([ssr.Drift("D", length=0.2)], name="literal")
    path = ssr.write_lattice_file(ring, tmp_path / "literal")

    text = path.read_text(encoding="utf-8")
    data = ast.literal_eval(text)
    assert data["format"] == FORMAT_NAME
    assert data["version"] == FORMAT_VERSION
    assert data["elements"]["D"]["type"] == "Drift"


def test_native_roundtrip_allows_duplicate_names_with_different_types(tmp_path):
    ssr.set_ref_energy(2200)
    ring = ssr.CSLattice(
        [ssr.Mark("X"), ssr.Drift("X", length=0.1)],
        name="duplicate_names",
    )

    path = ssr.write_lattice_file(ring, tmp_path / "duplicate_names")
    loaded = ssr.read_lattice_file(path)
    elements = [ele for ele in loaded.elements
                if not isinstance(ele, LineEnd)]

    assert [type(ele).__name__ for ele in elements] == ["Mark", "Drift"]
    assert [ele.name for ele in elements] == ["X", "X"]
    assert elements[1].length == pytest.approx(0.1)


def test_native_reader_rejects_executable_code(tmp_path):
    path = tmp_path / "malicious.slr"
    path.write_text('__import__("os").system("echo should-not-run")\n', encoding="utf-8")

    with pytest.raises(ValueError, match="literal data"):
        ssr.read_lattice_file(path)


def test_native_reader_rejects_unknown_parameter(tmp_path):
    path = tmp_path / "typo.slr"
    path.write_text(
        """
        {
            "format": "simplestoragering-lattice",
            "version": 1,
            "elements": {"D": {"type": "Drift", "length": 0.2, "lenght": 1.0}},
            "sequence": ["D"],
        }
        """,
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown parameters"):
        ssr.read_lattice_file(path)


def test_native_reader_rejects_unknown_element_type(tmp_path):
    path = tmp_path / "unknown.slr"
    path.write_text(
        """
        {
            "format": "simplestoragering-lattice",
            "version": 1,
            "elements": {"X": {"type": "NotAnElement"}},
            "sequence": ["X"],
        }
        """,
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unsupported or missing type"):
        ssr.read_lattice_file(path)


