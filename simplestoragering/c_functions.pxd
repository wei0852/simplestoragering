# -*- coding: utf-8 -*-
# cython: language_level=3

import numpy as np
cimport numpy as np
import time
from .globalvars cimport pi
from .components cimport Element

cdef int symplectic_track_ele(Element ele, double[6] particle) noexcept

cdef int radiation_track_ele(Element ele, double[6] particle) noexcept

cdef int track_matrix(Element ele, double[6][6] matrix) noexcept

cdef next_twiss(double[6][6] matrix,double[12] data0, double[12] data)
