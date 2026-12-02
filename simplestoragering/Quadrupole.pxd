# -*- coding: utf-8 -*-
# cython: language_level=3
from .components cimport Element, assign_twiss
from .globalvars cimport Cr
from .exceptions import ParticleLost
from .c_functions cimport next_twiss
import numpy as np
cimport numpy as np
from libc.math cimport sqrt, cos, sin, sinh, cosh


cdef class Quadrupole(Element):
    """normal Quadrupole"""
    cdef public int FringeQuadEntrance, FringeQuadExit
    cdef double _fringeIntM0[5]
    cdef double _fringeIntP0[5]
    cdef bint _has_fringeIntM0
    cdef bint _has_fringeIntP0

    cdef void _copy_fringe_from(self, Quadrupole other) noexcept
    cdef void _zero_fringe_face(self, bint entrance, bint zero_integrals=*) noexcept
    cdef void _matrix(self, double[6][6] matrix) noexcept
    cdef int symplectic_track(self, double[6] particle)
    cdef int symplectic4pass(self, double[6] particle)
    cdef int radiation_track(self, double[6] particle)
    cpdef copy(self)

    cpdef linear_optics(self)

    cpdef driving_terms(self, delta)


cdef quad_matrix(double[6][6] matrix, double length, double k1)