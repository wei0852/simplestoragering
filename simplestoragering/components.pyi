import numpy as np


class Element():
    """Base class for lattice elements.

    ``B[n]`` is the normal multipole coefficient (``B[n] = k_n / n!``) and
    ``A[n]`` is the skew counterpart.  Both are writable from Python; writing
    to them updates ``max_order`` automatically.  ``k1``, ``k2`` and ``k3``
    are convenience views of ``B[1]``, ``2*B[2]`` and ``6*B[3]``.
    """

    name: str
    length: float
    h: float
    A: object  # writable skew multipole coefficient view
    B: object  # writable normal multipole coefficient view
    max_order: int
    k1: float
    k2: float
    k3: float
    Ax: float
    Ay: float
    n_slices: int

    s: float
    closed_orbit: np.ndarray
    betax: float
    alphax: float
    gammax: float
    psix: float
    betay: float
    alphay: float
    gammay: float
    psiy: float
    etax: float
    etaxp: float
    etay: float
    etayp: float

    @property
    def matrix(self):...
    
    @property
    def nux(self):...

    @property
    def nuy(self):...

    def slice(self, n_slices: int) -> list[Element]:...

    def copy(self) -> Element: ...

    def get_kn(self, n: int) -> float: ...

    def set_kn(self, n: int, value: float) -> None: ...

    def linear_optics(self) -> tuple[np.ndarray, np.ndarray]: ...

    def off_momentum_optics(self, delta) -> np.ndarray: ...


class Mark(Element):
    data: np.ndarray
    record: bool
    def __init__(self, name: str) -> None:...
