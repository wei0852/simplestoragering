# -*- coding: utf-8 -*-
# cython: language_level=3

"""Components:
Drift:
........."""

cimport numpy as np
import numpy as np
from .globalvars import Cr, refgamma


cdef extern from "<math.h>":
    double atan(double x)

cdef extern from "<math.h>":
    double tan(double x)

cdef extern from "<math.h>":
    double sin(double x)

cdef extern from "<math.h>":
    double cos(double x)

cdef extern from "<math.h>":
    double sinh(double x)

cdef extern from "<math.h>":
    double cosh(double x)

cdef extern from "<math.h>":
    double sqrt(double x)

cdef extern from "<math.h>":
    double pow(double x, double y)


cdef enum:
    # Highest multipole order stored per element.  Order 10 corresponds to a
    # 22-pole; increase this constant if a lattice needs even higher orders.
    MAX_ORDER = 10


cdef class Element():
    """Cython interface for the element base class; user-facing docs live in components.pyx."""
    cdef public str name
    cdef public double length
    cdef public double s
    cdef public double h
    cdef double _A[MAX_ORDER + 1]
    cdef double _B[MAX_ORDER + 1]
    cdef int _max_order
    cdef public double Ax, Ay
    cdef public int n_slices
    cdef public double[6] closed_orbit
    cdef public double betax
    cdef public double alphax
    cdef public double gammax
    cdef public double psix
    cdef public double betay
    cdef public double alphay
    cdef public double gammay
    cdef public double psiy
    cdef public double etax
    cdef public double etaxp
    cdef public double etay
    cdef public double etayp

    cpdef copy(self)

    cdef void _refresh_order(self) noexcept
    cdef void _copy_polynom_from(self, Element other) noexcept

    # Fill ``matrix`` with the element's 6x6 transfer matrix.  Subclasses
    # override this to provide their own (possibly nonlinear/fringe-aware)
    # linear matrix.  Both ``linear_optics`` and ``line_matrix`` go through
    # this single entry point, so the two calculations cannot drift apart.
    cdef void _matrix(self, double[6][6] matrix) noexcept

    cdef int symplectic_track(self, double[6] particle)
    cdef int radiation_track(self, double[6] particle)
    cpdef linear_optics(self)

    cpdef off_momentum_optics(self, delta)


cdef class Mark(Element):
    cdef public np.ndarray data
    cdef public bint record
    cdef Py_ssize_t _record_index
    cdef double[:, :] _data_view
    cpdef copy(self)

    cdef prepare_recording(self, Py_ssize_t n_records)
    cdef finish_recording(self)
    cdef int symplectic_track(self, double[6] particle)
    cdef int radiation_track(self, double[6] particle)

cdef class LineEnd(Element):
    cpdef copy(self)

    cdef int symplectic_track(self, double[6] particle)
    cdef int radiation_track(self, double[6] particle)

cdef assign_twiss(Element ele,double[12] twiss)
