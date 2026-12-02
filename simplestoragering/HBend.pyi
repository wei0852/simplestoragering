from typing import Optional, Sequence

from .components import Element
import numpy as np


class HBend(Element):
    """Horizontal bend.

    ``fringeIntM0``/``fringeIntP0`` are length-5 sequences of
    [I0, I1, I2, I3, LAMBDA2] quadrupole fringe integrals for the M and P
    faces, respectively.
    """

    FringeQuadEntrance: int
    FringeQuadExit: int
    # fringeIntM0: [I0M, I1M, I2M, I3M, LAMBDA2M]
    # fringeIntP0: [I0P, I1P, I2P, I3P, LAMBDA2P]
    fringeIntM0: Optional[tuple[float, float, float, float, float]]
    fringeIntP0: Optional[tuple[float, float, float, float, float]]

    def __init__(self, name: str = None, length: float = 0, theta: float = 0, theta_in: float = 0, theta_out: float = 0,
                 k1: float = 0, gap: float = 0, fint_in: float = 0.5, fint_out: float = 0.5,
                 n_slices: int = 10, k2: float = 0, k3: float = 0, edge_method: int = 2, Ax: float = 10, Ay: float = 10,
                 FringeQuadEntrance: int = 0, FringeQuadExit: int = 0,
                 fringeIntM0: Optional[Sequence[float]] = None,
                 fringeIntP0: Optional[Sequence[float]] = None) -> None:...
    def driving_terms(self, delta) -> np.ndarray:...
