# -*- coding: utf-8 -*-
# cython: language_level=3
"""Components:
Drift:
........."""

cimport numpy as np
import numpy as np
from .globalvars cimport Cr, refgamma, pi
from .c_functions cimport next_twiss, track_matrix


cdef double _factorial(int n) noexcept:
    cdef double result = 1.0
    cdef int i
    for i in range(2, n + 1):
        result *= i
    return result


cdef class _PolyView:
    """Lightweight writable view of an element's A or B coefficient array.

    The view keeps the owning element alive.  Every write is forwarded to the
    C array and refreshes the cached multipole order, so Python code can use
    ``ele.B[3] = value`` without leaving the atintegrator's max_order stale.
    """

    cdef Element owner
    cdef double* data
    cdef int n

    def __len__(self):
        return self.n

    def __getitem__(self, key):
        cdef Py_ssize_t i
        if isinstance(key, slice):
            return [self.data[i] for i in range(*key.indices(self.n))]
        i = key
        if i < 0:
            i += self.n
        if i < 0 or i >= self.n:
            raise IndexError(key)
        return self.data[i]

    def __setitem__(self, key, value):
        cdef Py_ssize_t i, k
        cdef list indices
        cdef list values
        if isinstance(key, slice):
            indices = list(range(*key.indices(self.n)))
            values = list(value)
            if len(values) != len(indices):
                raise ValueError("length mismatch in multipole coefficient assignment")
            for k in range(len(indices)):
                self.data[indices[k]] = values[k]
        else:
            i = key
            if i < 0:
                i += self.n
            if i < 0 or i >= self.n:
                raise IndexError(key)
            self.data[i] = value
        self.owner._refresh_order()

    def __iter__(self):
        return iter([self.data[i] for i in range(self.n)])

    def __array__(self, dtype=None, copy=None):
        return np.asarray([self.data[i] for i in range(self.n)], dtype=dtype)

    def __repr__(self):
        return repr([self.data[i] for i in range(self.n)])


cdef _PolyView _make_poly_view(Element owner, double* data):
    cdef _PolyView view = _PolyView.__new__(_PolyView)
    view.owner = owner
    view.data = data
    view.n = MAX_ORDER + 1
    return view


cdef class Element():
    """parent class of magnet components

    Attributes:
        name: str 
        length: float
        type: str, type of component.
        s: float, location in a line or ring.
        h: float, curvature of the reference trajectory.
        theta_in, theta_out: float, edge angle of Bends.
        k1, k2, k3: float convenience views of the multipole strengths.
                     (q/P0) (\partial^n B_y)/(\partial x^n)
        A, B: writable normal/skew multipole coefficient arrays used by the
              AT integrators.  B[n] = k_n / n!, A[n] is the skew counterpart.
              The array length is MAX_ORDER + 1, currently 11.
        max_order: int, highest nonzero multipole order currently in A/B.
        Ax, Ay: float, aperture.
        n_slices: int, slice magnets for RDTs calculation and particle tracking.
        closed_orbit: float[6]
        betax, alphax, gammax, psix, betay, alphay, gammay, psiy, etax, etaxp, etay, etayp: float, twiss parameters and dispersion.
        nux, nuy: float, psix / 2 pi, psiy / 2 pi
        curl_H: float, dispersion H-function (curly-H function).
        matrix: 6x6 np.ndarray, transport matrix.

    Methods:
        copy(), return a same component without data about beam or lattice. 
        slice(n_slices: int) -> list[Elements]
        linear_optics() -> np.array([i1, i2, i3, i4, i5, xix, xiy]), 
                           np.array([betax, alphax, gammax, betay, alphay, gammay, etax, etaxp, etay, etayp, psix, psiy])

    Cython subclasses override the cdef method ``_matrix(double[6][6])`` to
    provide their transfer matrix.  ``linear_optics``, the ``matrix`` property
    and ``line_matrix`` all use that same implementation.
    """

    cdef void _refresh_order(self) noexcept:
        """Keep the atintegrator max_order consistent with A/B contents."""
        cdef int i
        for i in range(MAX_ORDER, 0, -1):
            if self._A[i] != 0.0 or self._B[i] != 0.0:
                self._max_order = i
                return
        self._max_order = 1

    cdef void _copy_polynom_from(self, Element other) noexcept:
        cdef int i
        for i in range(MAX_ORDER + 1):
            self._A[i] = other._A[i]
            self._B[i] = other._B[i]
        self._max_order = other._max_order

    cdef void _matrix(self, double[6][6] matrix) noexcept:
        """Default transfer matrix: identity (marks, RF cavities, ...)."""
        cdef int i, j
        for i in range(6):
            for j in range(6):
                matrix[i][j] = 1.0 if i == j else 0.0

    @property
    def A(self):
        """Writable view of the skew multipole coefficients A[0..MAX_ORDER]."""
        return _make_poly_view(self, &self._A[0])

    @A.setter
    def A(self, values):
        cdef Py_ssize_t i, n
        cdef list seq = list(values)
        n = len(seq)
        if n > MAX_ORDER + 1:
            raise ValueError(f"A accepts at most {MAX_ORDER + 1} coefficients")
        for i in range(n):
            self._A[i] = seq[i]
        for i in range(n, MAX_ORDER + 1):
            self._A[i] = 0.0
        self._refresh_order()

    @property
    def B(self):
        """Writable view of the normal multipole coefficients B[0..MAX_ORDER]."""
        return _make_poly_view(self, &self._B[0])

    @B.setter
    def B(self, values):
        cdef Py_ssize_t i, n
        cdef list seq = list(values)
        n = len(seq)
        if n > MAX_ORDER + 1:
            raise ValueError(f"B accepts at most {MAX_ORDER + 1} coefficients")
        for i in range(n):
            self._B[i] = seq[i]
        for i in range(n, MAX_ORDER + 1):
            self._B[i] = 0.0
        self._refresh_order()

    @property
    def max_order(self):
        """Highest nonzero multipole order, as passed to the atintegrators."""
        return self._max_order

    @property
    def k1(self):
        """Normal quadrupole strength k1 = B[1]."""
        return self._B[1]

    @k1.setter
    def k1(self, double value):
        self._B[1] = value
        self._refresh_order()

    @property
    def k2(self):
        """Normal sextupole strength k2 = 2 * B[2]."""
        return 2.0 * self._B[2]

    @k2.setter
    def k2(self, double value):
        self._B[2] = 0.5 * value
        self._refresh_order()

    @property
    def k3(self):
        """Normal octupole strength k3 = 6 * B[3]."""
        return 6.0 * self._B[3]

    @k3.setter
    def k3(self, double value):
        self._B[3] = value / 6.0
        self._refresh_order()

    def get_kn(self, int n):
        """Return k_n = n! * B[n]."""
        if n < 0 or n > MAX_ORDER:
            raise IndexError(n)
        return _factorial(n) * self._B[n]

    def set_kn(self, int n, double value):
        """Set k_n = n! * B[n]."""
        if n < 0 or n > MAX_ORDER:
            raise IndexError(n)
        self._B[n] = value / _factorial(n)
        self._refresh_order()

    @property
    def matrix(self):
        """matrix with coupled effects to calculate tune and bunch distribution"""
        cdef double[6][6] matrix
        self._matrix(matrix)
        return np.array(matrix)

    @property
    def next_closed_orbit(self):
        cdef double[6] p1 = self.closed_orbit
        self.symplectic_track(p1)
        return np.array(p1)

    cdef int symplectic_track(self, double[6] particle):
        """assuming that the energy is constant, the result is symplectic."""
        pass
    
    cdef int radiation_track(self, double[6] particle):
        return self.symplectic_track(particle)

    cpdef copy(self):
        """calculate integral parameters

        return: I1, I2, I3, I4, I5, xi_x, xi_y"""
        pass

    @property
    def type(self):
        """return the type of the component"""

        return self.__class__.__name__

    @property
    def nux(self):
        return self.psix / 2 / pi

    @property
    def nuy(self):
        return self.psiy / 2 / pi

    def slice(self, n_slices: int) -> list:
        """Slice a component into a list of elements. twiss data will be calculated for each element.

        return: ele_list"""
        return [self]

    cpdef linear_optics(self):
        twiss0 = np.array(
            [self.betax, self.alphax, self.gammax, self.betay, self.alphay, self.gammay, self.etax, self.etaxp,
             self.etay, self.etayp, self.psix, self.psiy])
        return np.zeros(7), twiss0
    
    cpdef off_momentum_optics(self, delta):
        cdef double[6][6] matrix
        cdef double[12] twiss0 = [self.betax, self.alphax, self.gammax, self.betay, self.alphay, self.gammay, self.etax, self.etaxp, self.etay, self.etayp, self.psix, self.psiy]
        cdef double[12] twiss1
        track_matrix(self, matrix)
        next_twiss(matrix, twiss0, twiss1)
        return twiss1

    def __repr__(self):
        return self.name

    def __str__(self):
        text = str(self.name)
        text += (' ' * max(0, 6 - len(str(self.name))))
        text += (': ' + self.type)
        text += (':   s = ' + str(self.s))
        text += f',   length = {self.length: .6f}'
        if self.h != 0:
            theta = self.length * self.h * 180 / pi
            text += f',   theta = {theta: .6f}'
        if self.k1 != 0:
            text += f',   k1 = {self.k1: .6f}'
        if self.k2 != 0:
            text += f',   k2 = {self.k2: .6f}'
        return text

    def magnets_data(self):
        """:return length, theta, k1, k2"""
        text = ''
        text += ('length = ' + str(self.length))
        if self.h != 0:
            theta = self.length * self.h * 180 / pi
            text += ',   theta = ' + str(theta)
        if self.k1 != 0:
            text += ',   k1 = ' + str(self.k1)
        if self.k2 != 0:
            text += ',   k2 = ' + str(self.k2)
        return text


cdef class Mark(Element):
    """Mark(name)
    
    Attributes:
        data: nx6 np.ndarray.
    The coordinates will be recorded every time the particle passes the Mark in function symplectic_track()"""

    def __init__(self, name: str):
        self.name = name
        self.n_slices = 1
        self.data = None
        self._data_view = None
        self._record_index = 0
        self.record = 0

    def slice(self, n_slices: int) -> list:
        """slice component to element list, return ele_list"""
        ele_list = [self]
        return ele_list

    cdef prepare_recording(self, Py_ssize_t n_records):
        """Allocate the trajectory buffer once before entering the tracking loop."""
        self.data = np.empty((n_records, 6), dtype=np.float64)
        self._data_view = self.data
        self._record_index = 0
        self.record = 1

    cdef finish_recording(self):
        """Expose only coordinates written before tracking stopped."""
        if self.data is not None and self._record_index != self.data.shape[0]:
            self.data = self.data[:self._record_index].copy()
            self._data_view = self.data

    cdef int symplectic_track(self, double[6] particle):
        cdef Py_ssize_t i
        cdef Py_ssize_t old_capacity
        cdef np.ndarray new_data
        if self.record:
            # prepare_recording() normally provides the exact capacity. Growing
            # here keeps direct/internal uses safe without reintroducing an
            # allocation and full copy for every recorded coordinate.
            if self.data is None or self._record_index >= self.data.shape[0]:
                old_capacity = 0 if self.data is None else self.data.shape[0]
                new_data = np.empty((max(1, old_capacity * 2), 6), dtype=np.float64)
                if old_capacity:
                    new_data[:old_capacity] = self.data
                self.data = new_data
                self._data_view = self.data
            for i in range(6):
                self._data_view[self._record_index, i] = particle[i]
            self._record_index += 1
        return 0
    
    cdef int radiation_track(self, double[6] particle):
        return self.symplectic_track(particle)

    def clear(self):
        """clear the particle coordinate data."""
        self.data = None
        self._data_view = None
        self._record_index = 0

    cpdef copy(self):
        return Mark(self.name)


cdef class LineEnd(Element):
    """mark the end of a line, store the data at the end."""

    def __init__(self, s, name='_END_'):
        self.name = name
        self.s = s
        self.n_slices = 1

    def slice(self, n_slices: int) -> list:
        return [self]

    cdef int symplectic_track(self, double[6] particle):
        return 0
    
    cdef int radiation_track(self, double[6] particle):
        return 0

    cpdef copy(self):
        return LineEnd(self.s, self.name)


cdef assign_twiss(Element ele,double[12] twiss):
    ele.betax = twiss[0]
    ele.alphax = twiss[1]
    ele.gammax = twiss[2]
    ele.betay = twiss[3]
    ele.alphay = twiss[4]
    ele.gammay = twiss[5]
    ele.etax = twiss[6]
    ele.etaxp = twiss[7]
    ele.etay = twiss[8]
    ele.etayp = twiss[9]
    ele.psix = twiss[10]
    ele.psiy = twiss[11]
