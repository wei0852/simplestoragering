import copy

import numpy as np
import pytest

import simplestoragering as ssr


FRINGE_M = [1e-4, 2e-4, 3e-4, 4e-4, 5e-4]
FRINGE_P = [6e-4, 7e-4, 8e-4, 9e-4, 1e-3]

HOA7BA_FRINGE_M = [
    -0.005772312523804592,
    4.41250468033291e-05,
    -4.787169625888183e-07,
    6.715551627497556e-09,
    8.917345548597336e-08,
]
HOA7BA_FRINGE_P = [
    0.004789430951781449,
    0.0001128040953067462,
    5.806584758045332e-06,
    5.691680359138711e-07,
    2.630893399461595e-07,
]


def test_quadrupole_fringe_parameters_are_stored_and_validated():
    q = ssr.Quadrupole(
        'Q', 0.2, k1=1.2, FringeQuadEntrance=1, FringeQuadExit=2,
        fringeIntM0=FRINGE_M, fringeIntP0=FRINGE_P,
    )

    assert q.FringeQuadEntrance == 1
    assert q.FringeQuadExit == 2
    assert q.fringeIntM0 == pytest.approx(tuple(FRINGE_M))
    assert q.fringeIntP0 == pytest.approx(tuple(FRINGE_P))

    q.fringeIntM0 = None
    assert q.fringeIntM0 is None
    q.fringeIntM0 = FRINGE_M
    assert q.fringeIntM0 == pytest.approx(tuple(FRINGE_M))

    with pytest.raises(ValueError):
        ssr.Quadrupole('Q', 0.2, k1=1.2, fringeIntM0=[1.0, 2.0])


def test_hbend_fringe_parameters_are_stored_and_validated():
    b = ssr.HBend(
        'B', 0.2, theta=0.01, k1=1.2,
        FringeQuadEntrance=1, FringeQuadExit=2,
        fringeIntM0=FRINGE_M, fringeIntP0=FRINGE_P,
        FringeBendEntrance=1, FringeBendExit=2,
    )

    assert b.FringeQuadEntrance == 1
    assert b.FringeQuadExit == 2
    assert b.FringeBendEntrance == 1
    assert b.FringeBendExit == 2
    assert b.edge_method == -1
    assert b.fringeIntM0 == pytest.approx(tuple(FRINGE_M))
    assert b.fringeIntP0 == pytest.approx(tuple(FRINGE_P))

    # edge_method is a synchronous alias for both bend faces.
    b.edge_method = 1
    assert (b.FringeBendEntrance, b.FringeBendExit) == (1, 1)
    b.FringeBendExit = 2
    assert b.edge_method == -1
    b.FringeBendEntrance = 2
    assert b.edge_method == 2

    b.fringeIntP0 = None
    assert b.fringeIntP0 is None
    b.fringeIntP0 = FRINGE_P
    assert b.fringeIntP0 == pytest.approx(tuple(FRINGE_P))

    with pytest.raises(ValueError):
        ssr.HBend('B', 0.2, theta=0.01, k1=1.2, fringeIntP0=[1.0, 2.0])


def test_quadrupole_fringe_is_copied_and_sliced():
    ssr.set_ref_energy(2200)
    q = ssr.Quadrupole(
        'Q', 0.2, k1=1.2, n_slices=4,
        FringeQuadEntrance=1, FringeQuadExit=1,
        fringeIntM0=FRINGE_M, fringeIntP0=FRINGE_P,
    )
    q.betax = q.betay = q.gammax = q.gammay = 1.0

    for ele in [q.copy(), copy.deepcopy(q)]:
        assert ele.FringeQuadEntrance == 1
        assert ele.FringeQuadExit == 1
        assert ele.fringeIntM0 == pytest.approx(tuple(FRINGE_M))
        assert ele.fringeIntP0 == pytest.approx(tuple(FRINGE_P))

    sliced = q.slice(4)
    # Inner faces are disabled by zeroing both the flags and the integrals.
    assert [(ele.FringeQuadEntrance, ele.FringeQuadExit) for ele in sliced] == [
        (1, 0), (0, 0), (0, 0), (0, 1)
    ]
    zeros = (0.0, 0.0, 0.0, 0.0, 0.0)
    # The outer faces stay active, and method 2 needs both arrays there.
    assert sliced[0].fringeIntM0 == pytest.approx(tuple(FRINGE_M))
    assert sliced[0].fringeIntP0 == pytest.approx(tuple(FRINGE_P))
    assert sliced[1].fringeIntM0 == pytest.approx(zeros)
    assert sliced[1].fringeIntP0 == pytest.approx(zeros)
    assert sliced[2].fringeIntM0 == pytest.approx(zeros)
    assert sliced[2].fringeIntP0 == pytest.approx(zeros)
    assert sliced[3].fringeIntM0 == pytest.approx(tuple(FRINGE_M))
    assert sliced[3].fringeIntP0 == pytest.approx(tuple(FRINGE_P))

    single = q.slice(1)
    assert [(ele.FringeQuadEntrance, ele.FringeQuadExit) for ele in single] == [(1, 1)]
    assert single[0].fringeIntM0 == pytest.approx(tuple(FRINGE_M))
    assert single[0].fringeIntP0 == pytest.approx(tuple(FRINGE_P))


def test_hbend_fringe_is_copied_and_sliced():
    ssr.set_ref_energy(2200)
    b = ssr.HBend(
        'B', 0.2, theta=0.01, k1=1.2, n_slices=4, edge_method=2,
        FringeQuadEntrance=1, FringeQuadExit=1,
        fringeIntM0=FRINGE_M, fringeIntP0=FRINGE_P,
    )
    b.betax = b.betay = b.gammax = b.gammay = 1.0

    for ele in [b.copy(), copy.deepcopy(b)]:
        assert ele.FringeQuadEntrance == 1
        assert ele.FringeQuadExit == 1
        assert ele.FringeBendEntrance == 2
        assert ele.FringeBendExit == 2
        assert ele.edge_method == 2
        assert ele.fringeIntM0 == pytest.approx(tuple(FRINGE_M))
        assert ele.fringeIntP0 == pytest.approx(tuple(FRINGE_P))

    sliced = b.slice(4)
    assert [(ele.FringeQuadEntrance, ele.FringeQuadExit) for ele in sliced] == [
        (1, 0), (0, 0), (0, 0), (0, 1)
    ]
    assert [(ele.FringeBendEntrance, ele.FringeBendExit) for ele in sliced] == [
        (2, 0), (0, 0), (0, 0), (0, 2)
    ]
    assert [ele.edge_method for ele in sliced] == [-1, 0, 0, -1]
    zeros = (0.0, 0.0, 0.0, 0.0, 0.0)
    # The outer faces stay active, and method 2 needs both arrays there.
    assert sliced[0].fringeIntM0 == pytest.approx(tuple(FRINGE_M))
    assert sliced[0].fringeIntP0 == pytest.approx(tuple(FRINGE_P))
    assert sliced[1].fringeIntM0 == pytest.approx(zeros)
    assert sliced[1].fringeIntP0 == pytest.approx(zeros)
    assert sliced[2].fringeIntM0 == pytest.approx(zeros)
    assert sliced[2].fringeIntP0 == pytest.approx(zeros)
    assert sliced[3].fringeIntM0 == pytest.approx(tuple(FRINGE_M))
    assert sliced[3].fringeIntP0 == pytest.approx(tuple(FRINGE_P))

    single = b.slice(1)
    assert [(ele.FringeQuadEntrance, ele.FringeQuadExit) for ele in single] == [(1, 1)]
    assert [(ele.FringeBendEntrance, ele.FringeBendExit) for ele in single] == [(2, 2)]
    assert single[0].edge_method == 2
    assert single[0].fringeIntM0 == pytest.approx(tuple(FRINGE_M))
    assert single[0].fringeIntP0 == pytest.approx(tuple(FRINGE_P))


def _make_fringe_element(kind, n_slices, fringe):
    if kind == 'quadrupole':
        kwargs = {} if not fringe else dict(
            FringeQuadEntrance=2, FringeQuadExit=2,
            fringeIntM0=FRINGE_M, fringeIntP0=FRINGE_P,
        )
        return ssr.Quadrupole('Q', 0.2, k1=1.2, n_slices=n_slices, **kwargs)
    kwargs = {} if not fringe else dict(
        FringeQuadEntrance=2, FringeQuadExit=2,
        fringeIntM0=FRINGE_M, fringeIntP0=FRINGE_P,
    )
    return ssr.HBend('B', 0.2, theta=0.01, k1=1.2, n_slices=n_slices, **kwargs)


@pytest.mark.parametrize('kind', ['quadrupole', 'hbend'])
def test_fringe_methods_change_tracking(kind):
    ssr.set_ref_energy(2200)
    particle = np.array([1e-2, 0.0, 5e-3, 0.0, 0.0, 0.0])

    plain = _make_fringe_element(kind, 10, fringe=False)
    method1 = _make_fringe_element(kind, 10, fringe=False)
    method1.FringeQuadEntrance = 1
    method1.FringeQuadExit = 1
    method2 = _make_fringe_element(kind, 10, fringe=True)

    out0 = ssr.symplectic_track(particle.copy(), [plain], 1, record=False)
    out1 = ssr.symplectic_track(particle.copy(), [method1], 1, record=False)
    out2 = ssr.symplectic_track(particle.copy(), [method2], 1, record=False)

    assert np.max(np.abs(out0 - out1)) > 1e-10
    assert np.max(np.abs(out0 - out2)) > 1e-10


@pytest.mark.parametrize('kind', ['quadrupole', 'hbend'])
def test_fringe_prevents_samm_fast_path_for_single_slice(kind):
    ssr.set_ref_energy(2200)
    particle = np.array([1e-2, 0.0, 5e-3, 0.0, 0.0, 0.0])

    plain = _make_fringe_element(kind, 1, fringe=False)
    fringe = _make_fringe_element(kind, 1, fringe=False)
    fringe.FringeQuadEntrance = 1
    fringe.FringeQuadExit = 1

    out0 = ssr.symplectic_track(particle.copy(), [plain], 1, record=False)
    out1 = ssr.symplectic_track(particle.copy(), [fringe], 1, record=False)

    assert np.max(np.abs(out0 - out1)) > 1e-10


@pytest.mark.parametrize('optics', ['linear_optics', 'off_momentum_optics'])
def test_hoa7ba_q1_fringe_tune_benchmark(HOA7BA, optics):
    """Reference tunes for the HOA7BA Q1 quadrupole fringe model.

    The fringe integrals below are the elegant values for the Q1 family.
    Both the element-matrix path (``linear_optics``) and the tracked 4D
    periodic-solution path (``off_momentum_optics(delta=0)``) must reproduce
    the same fractional tunes.
    """
    ring = copy.deepcopy(HOA7BA)
    ring.RFCavity.enable = False
    n_fringe = 0
    for ele in ring.elements:
        if isinstance(ele, ssr.Quadrupole) and ele.name == 'Q1':
            n_fringe += 1
            ele.FringeQuadEntrance = 2
            ele.FringeQuadExit = 2
            ele.fringeIntM0 = HOA7BA_FRINGE_M
            ele.fringeIntP0 = HOA7BA_FRINGE_P

    assert n_fringe > 0

    if optics == 'linear_optics':
        ring.linear_optics()
    else:
        ring.off_momentum_optics(delta=0.0)
    fractional = np.array([
        ring.nux - np.floor(ring.nux),
        ring.nuy - np.floor(ring.nuy),
    ])
    np.testing.assert_allclose(fractional, [0.24016, 0.26257], atol=5e-4)


def _set_hoa7ba_fringe(ring):
    """Apply quadrupole fringe to Q1 and HBend fringe to RB/B2."""
    n_quad = 0
    n_bend = 0
    for ele in ring.elements:
        if isinstance(ele, ssr.Quadrupole) and ele.name == 'Q1':
            n_quad += 1
            ele.FringeQuadEntrance = 2
            ele.FringeQuadExit = 2
            ele.fringeIntM0 = HOA7BA_FRINGE_M
            ele.fringeIntP0 = HOA7BA_FRINGE_P
        elif isinstance(ele, ssr.HBend) and ele.name in ('RB', 'B2'):
            n_bend += 1
            ele.FringeQuadEntrance = 2
            ele.FringeQuadExit = 2
            ele.fringeIntM0 = FRINGE_M
            ele.fringeIntP0 = FRINGE_P
    assert n_quad > 0
    assert n_bend > 0


def test_sliced_ring_preserves_tune_and_chromaticity(HOA7BA):
    """Slicing must not introduce spurious fringe at the inner faces."""
    ssr.set_ref_energy(2200)
    ring = copy.deepcopy(HOA7BA)
    ring.RFCavity.enable = False
    _set_hoa7ba_fringe(ring)
    ring.linear_optics()

    ref_tune = np.array([ring.nux, ring.nuy])
    ref_xi = ring.track_chromaticity(verbose=False)

    ele_slices = ring.slice_elements(0.01, 0.01, 0.01, 0.01)
    sliced_ring = ssr.CSLattice(ele_slices)
    if sliced_ring.RFCavity is not None:
        sliced_ring.RFCavity.enable = False
    sliced_ring.linear_optics()

    np.testing.assert_allclose(
        [sliced_ring.nux, sliced_ring.nuy], ref_tune, atol=1e-6)

    sliced_xi = sliced_ring.track_chromaticity(verbose=False)
    for key, value in ref_xi.items():
        assert sliced_xi[key] == pytest.approx(value, rel=5e-3, abs=2e-3)
