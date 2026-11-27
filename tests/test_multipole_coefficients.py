import copy

import numpy as np
import pytest

import simplestoragering as ssr


def test_k_views_follow_b_coefficients_and_max_order():
    q = ssr.Quadrupole('Q', 0.2, k1=1.5, k2=3.0, k3=6.0)

    assert q.B[1] == pytest.approx(1.5)
    assert q.B[2] == pytest.approx(1.5)
    assert q.B[3] == pytest.approx(1.0)
    assert q.k1 == pytest.approx(1.5)
    assert q.k2 == pytest.approx(3.0)
    assert q.k3 == pytest.approx(6.0)
    assert q.max_order == 3

    q.k3 = 0.0
    assert q.max_order == 2
    q.k2 = 0.0
    assert q.max_order == 1


def test_python_can_modify_a_and_b_directly():
    q = ssr.Quadrupole('Q', 0.2, k1=1.0)

    q.B[4] = 2.0
    assert q.max_order == 4
    assert q.get_kn(4) == pytest.approx(48.0)

    q.B[10] = 5.0
    assert q.B[10] == pytest.approx(5.0)
    assert q.max_order == 10

    q.A[2] = 3.0
    assert q.A[2] == pytest.approx(3.0)
    assert q.max_order == 10

    q.B = [0.0, 2.0, 0.5, 0.0]
    assert q.k1 == pytest.approx(2.0)
    assert q.k2 == pytest.approx(1.0)
    assert q.k3 == 0.0
    assert q.max_order == 2

    with pytest.raises(IndexError):
        q.B[11] = 1.0
    with pytest.raises(IndexError):
        q.get_kn(11)


def test_copy_deepcopy_and_slice_keep_higher_order_coefficients():
    ssr.set_ref_energy(2200)
    q = ssr.Quadrupole('Q', 0.2, k1=0.0, n_slices=2)
    q.betax = q.betay = q.gammax = q.gammay = 1.0
    q.B[4] = 0.25

    copied = q.copy()
    deepcopied = copy.deepcopy(q)
    sliced = q.slice(2)

    for ele in [copied, deepcopied, *sliced]:
        assert ele.B[4] == pytest.approx(0.25)
        assert ele.max_order == 4

    copied.B[4] = 0.5
    assert q.B[4] == pytest.approx(0.25)


def test_higher_order_and_skew_terms_affect_tracking():
    ssr.set_ref_energy(2200)
    p = np.array([1e-3, 0.0, 5e-4, 0.0, 0.0, 0.0])

    plain = ssr.Quadrupole('Q', 0.2, k1=0.0, n_slices=1)
    normal = ssr.Quadrupole('Q', 0.2, k1=0.0, n_slices=1)
    skew = ssr.Quadrupole('Q', 0.2, k1=0.0, n_slices=1)
    normal.B[4] = 1.0e4
    skew.A[2] = 1.0e4

    out0 = ssr.symplectic_track(p.copy(), [plain], 1, record=False)
    out_normal = ssr.symplectic_track(p.copy(), [normal], 1, record=False)
    out_skew = ssr.symplectic_track(p.copy(), [skew], 1, record=False)

    assert normal.max_order == 4
    assert skew.max_order == 2
    assert np.max(np.abs(out0 - out_normal)) > 1e-10
    assert np.max(np.abs(out0 - out_skew)) > 1e-10
