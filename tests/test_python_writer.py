import contextlib
import copy
import importlib.util
import io
import runpy
import uuid

import numpy as np
import pytest

import simplestoragering as ssr


def _import_generated_module(path):
    module_name = f"generated_lattice_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_write_python_lattice_file_roundtrip_hoa7ba(HOA7BA, tmp_path):
    original = copy.deepcopy(HOA7BA)
    original.linear_optics()

    path = ssr.write_python_lattice_file(original, tmp_path / "hoa7ba")
    assert path.suffix == ".py"
    text = path.read_text(encoding="utf-8")
    assert "def build_ring():" in text
    assert "if __name__ == '__main__':" in text
    assert "ring.linear_optics()" in text
    assert "print(ring)" in text

    module = _import_generated_module(path)
    loaded = module.build_ring()
    loaded.linear_optics()

    assert loaded.n_periods == original.n_periods
    assert loaded.length == pytest.approx(original.length, rel=1e-12, abs=0.0)
    assert [(type(ele).__name__, ele.name) for ele in loaded.elements] == [
        (type(ele).__name__, ele.name) for ele in original.elements
    ]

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
    for name in [
        "f21000", "f30000", "f10110", "f10020", "f10200",
        "f31000", "f40000", "f20110", "f11200",
        "f20020", "f20200", "f00310", "f00400",
        "h22000", "h11110", "h00220",
    ]:
        np.testing.assert_allclose(
            complex(getattr(loaded_terms, name)),
            complex(getattr(original_terms, name)),
            rtol=1e-10, atol=1e-14, err_msg=name,
        )
    np.testing.assert_allclose(
        loaded_terms.adts(), original_terms.adts(), rtol=1e-10, atol=1e-8)

    # Running the generated module as a script executes the main block.
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        runpy.run_path(str(path), run_name="__main__")
    assert "Length =" in output.getvalue()


def test_write_python_lattice_file_handles_duplicate_names_and_keywords(tmp_path):
    ssr.set_ref_energy(2200)
    ring = ssr.CSLattice(
        [
            ssr.Mark("ring"),
            ssr.Drift("ring", length=0.1),
            ssr.Mark("class"),
            ssr.Drift("D-1", length=0.2),
        ],
        name="duplicate_names",
    )

    path = ssr.write_python_lattice_file(ring, tmp_path / "duplicate_names")
    loaded = _import_generated_module(path).build_ring()
    elements = [ele for ele in loaded.elements if type(ele).__name__ != "LineEnd"]

    assert [(type(ele).__name__, ele.name) for ele in elements] == [
        ("Mark", "ring"),
        ("Drift", "ring"),
        ("Mark", "class"),
        ("Drift", "D-1"),
    ]
    assert [ele.length for ele in elements if type(ele).__name__ == "Drift"] == [
        pytest.approx(0.1), pytest.approx(0.2)]
