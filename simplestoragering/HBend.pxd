# -*- coding: utf-8 -*-
# cython: language_level=3
from .components cimport Element, assign_twiss
from .globalvars cimport Cr, pi, calculate_beta
from .c_functions cimport next_twiss
from .exceptions import ParticleLost
import numpy as np
cimport numpy as np
cimport cython


cdef class HBend(Element):
    cdef public double theta_in, theta_out, gap, fint_in, fint_out
    cdef public int FringeQuadEntrance, FringeQuadExit
    cdef int _edge_method
    cdef int _FringeBendEntrance, _FringeBendExit
    cdef double _fringeIntM0[5]
    cdef double _fringeIntP0[5]
    cdef bint _has_fringeIntM0
    cdef bint _has_fringeIntP0

    cdef void _refresh_edge_method(self) noexcept
    cdef void _copy_fringe_from(self, HBend other) noexcept
    cdef void _zero_fringe_face(self, bint entrance, bint zero_integrals=*) noexcept
    cdef void _matrix(self, double[6][6] matrix) noexcept

    cdef int symplectic_track(self, double[6] particle)

    cdef int symplectic4pass(self, double[6] particle)

    cdef int radiation_track(self, double[6] particle)

    cdef __radiation_integrals(self,double length,double[7] integrals,double[12] twiss0,double[12] twiss1)

    cpdef copy(self)

    cpdef linear_optics(self)

    cpdef driving_terms(self, delta)


cdef hbend_matrix(double[6][6] matrix, double length,double h,double theta_in,double theta_out,double k1, double gap, double fint_in, double fint_out)


cdef int calculate_csd(double length, double fu, double[3] csd)