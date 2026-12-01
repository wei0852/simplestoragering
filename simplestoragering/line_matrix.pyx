# -*- coding: utf-8 -*-
# cython: language_level=3
import numpy as np
cimport numpy as np
from .components cimport Element


cpdef line_matrix(list ele_list):
    """line_matrix(ele_list: list[Element])

    Return the 6x6 one-turn transfer matrix.

    Each element supplies its own C-level matrix through ``Element._matrix``.
    This keeps the periodic-solution calculation automatically in sync with the
    element's ``linear_optics``/``matrix`` implementation, and lets new element
    types provide a custom matrix without touching this module.
    """
    cdef double[6][6] matrix
    cdef double[6][6] ele_matrix
    cdef double[6][6] temp
    cdef Element ele
    cdef int i, j, k

    for i in range(6):
        for j in range(6):
            matrix[i][j] = 1.0 if i == j else 0.0

    for ele in ele_list:
        for j in range(6):
            ele.closed_orbit[j] = 0.0
        ele._matrix(ele_matrix)
        # temp = matrix.copy(); matrix = ele_matrix * temp
        for i in range(6):
            for j in range(6):
                temp[i][j] = matrix[i][j]
        for i in range(6):
            for j in range(6):
                matrix[i][j] = 0.0
                for k in range(6):
                    matrix[i][j] += ele_matrix[i][k] * temp[k][j]

    return np.array(matrix)
