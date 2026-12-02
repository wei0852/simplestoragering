# -*- coding: utf-8 -*-
# cython: language_level=3
# distutils: sources = simplestoragering/atintegrators/StrMPoleSymplectic4Pass.c simplestoragering/atintegrators/StrMPoleSymplectic4RadPass.c
from .components cimport Element, assign_twiss
from .globalvars cimport Cr, refgamma, refbeta, pi
from .exceptions import ParticleLost
from .c_functions cimport next_twiss, track_matrix
import numpy as np
cimport numpy as np
from libc.math cimport sqrt, cos, sin, sinh, cosh


cdef extern from "atintegrators.h":
    void StrMPoleSymplectic4Pass(double *r, double le, double bending_angle,
        double *A, double *B, int max_order, int num_int_steps,
        double entrance_angle, double exit_angle,
        int FringeBendEntrance, int FringeBendExit,
        double gK_entrance, double gK_exit,
        int FringeQuadEntrance, int FringeQuadExit,
        double *fringeIntM0, double *fringeIntP0,
        double *T1, double *T2, double *R1, double *R2,
        double *RApertures, double *EApertures,
        double scaling, int num_particles)

    void StrMPoleSymplectic4RadPass(double *r, double le, double bending_angle,
        double *A, double *B, int max_order, int num_int_steps,
        double entrance_angle, double exit_angle,
        int FringeBendEntrance, int FringeBendExit,
        double gK_entrance, double gK_exit,
        int FringeQuadEntrance, int FringeQuadExit,
        double *fringeIntM0, double *fringeIntP0,
        double *T1, double *T2, double *R1, double *R2,
        double *RApertures, double *EApertures,
        double scaling, double gamma0, double *bdiff,
        int num_particles)

cdef class Quadrupole(Element):
    """Quadrupole(name: str = None, length: float = 0, k1: float = 0, k2: float = 0, k3: float = 0, n_slices: int = 10, Ax: float = 10, Ay: float = 10, FringeQuadEntrance: int = 0, FringeQuadExit: int = 0, fringeIntM0=None, fringeIntP0=None)

    normal quadrupole.

    FringeQuadEntrance / FringeQuadExit:
        0: no fringe;
        1: nonlinear multipole fringe;
        2: elegant linear fringe, requiring fringeIntM0 and fringeIntP0,
           with nonlinear multipole fringe fallback when they are absent.

    fringeIntM0 / fringeIntP0:
        Optional length-5 sequences of fringe integrals, normalized by K1:
            fringeIntM0 = [I0M, I1M, I2M, I3M, LAMBDA2M]
            fringeIntP0 = [I0P, I1P, I2P, I3P, LAMBDA2P]
    """

    def __init__(self, name: str = None, length: float = 0, k1: float = 0, k2: float = 0, k3: float = 0, n_slices: int = 10, Ax: float = 10, Ay: float = 10,
                 FringeQuadEntrance: int = 0, FringeQuadExit: int = 0, fringeIntM0=None, fringeIntP0=None):
        self.name = name
        self.length = length
        self.k1 = k1
        self.k2 = k2
        self.k3 = k3
        self.n_slices = n_slices
        self.Ax = Ax
        self.Ay = Ay
        self.FringeQuadEntrance = FringeQuadEntrance
        self.FringeQuadExit = FringeQuadExit
        self.fringeIntM0 = fringeIntM0
        self.fringeIntP0 = fringeIntP0

    cdef void _copy_fringe_from(self, Quadrupole other) noexcept:
        cdef int i
        self.FringeQuadEntrance = other.FringeQuadEntrance
        self.FringeQuadExit = other.FringeQuadExit
        self._has_fringeIntM0 = other._has_fringeIntM0
        self._has_fringeIntP0 = other._has_fringeIntP0
        for i in range(5):
            self._fringeIntM0[i] = other._fringeIntM0[i]
            self._fringeIntP0[i] = other._fringeIntP0[i]

    cdef void _zero_fringe_face(self, bint entrance, bint zero_integrals=True) noexcept:
        """Disable one face by zeroing its flag (and optionally its integrals).

        Method 2 uses both integral arrays for either face, so the outer
        entrance/exit faces of a slice must keep their arrays even when the
        opposite face is disabled.  Fully internal faces zero both.
        """
        cdef int i
        if entrance:
            self.FringeQuadEntrance = 0
            if zero_integrals and self._has_fringeIntM0:
                for i in range(5):
                    self._fringeIntM0[i] = 0.0
        else:
            self.FringeQuadExit = 0
            if zero_integrals and self._has_fringeIntP0:
                for i in range(5):
                    self._fringeIntP0[i] = 0.0

    @property
    def fringeIntM0(self):
        """Entrance fringe integrals [I0M, I1M, I2M, I3M, LAMBDA2M], or None."""
        if not self._has_fringeIntM0:
            return None
        return tuple(self._fringeIntM0[i] for i in range(5))

    @fringeIntM0.setter
    def fringeIntM0(self, values):
        cdef int i
        cdef list seq
        if values is None:
            self._has_fringeIntM0 = 0
            for i in range(5):
                self._fringeIntM0[i] = 0.0
            return
        seq = list(values)
        if len(seq) != 5:
            raise ValueError("fringeIntM0 must have length 5")
        for i in range(5):
            self._fringeIntM0[i] = seq[i]
        self._has_fringeIntM0 = 1

    @property
    def fringeIntP0(self):
        """Exit fringe integrals [I0P, I1P, I2P, I3P, LAMBDA2P], or None."""
        if not self._has_fringeIntP0:
            return None
        return tuple(self._fringeIntP0[i] for i in range(5))

    @fringeIntP0.setter
    def fringeIntP0(self, values):
        cdef int i
        cdef list seq
        if values is None:
            self._has_fringeIntP0 = 0
            for i in range(5):
                self._fringeIntP0[i] = 0.0
            return
        seq = list(values)
        if len(seq) != 5:
            raise ValueError("fringeIntP0 must have length 5")
        for i in range(5):
            self._fringeIntP0[i] = seq[i]
        self._has_fringeIntP0 = 1

    def slice(self, n_slices: int, delta=0.0) -> list:
        cdef double[12] twiss0 = [self.betax, self.alphax, self.gammax, self.betay, self.alphay, self.gammay, self.etax, self.etaxp, self.etay, self.etayp, self.psix, self.psiy]
        cdef double[12] twiss1
        cdef double[6][6] matrix
        cdef double[6] closed_orbit
        cdef double current_s, length
        cdef double k1 = self._B[1]
        cdef double k2 = 2.0 * self._B[2]
        cdef double k3 = 6.0 * self._B[3]
        ele_list = []
        current_s = self.s
        length = self.length / n_slices
        sub_slices = max(int(self.n_slices / n_slices), 1)
        closed_orbit = self.closed_orbit
        for i in range(n_slices):
            ele = Quadrupole(self.name, length, k1, k2, k3, sub_slices, self.Ax, self.Ay)
            ele._copy_polynom_from(self)
            ele._copy_fringe_from(self)
            if n_slices > 1:
                if i == 0:
                    # Outer entrance face stays active, so keep both integral
                    # arrays: method 2 uses M and P for either face.
                    ele._zero_fringe_face(False, False)
                elif i == n_slices - 1:
                    ele._zero_fringe_face(True, False)
                else:
                    ele._zero_fringe_face(True, True)
                    ele._zero_fringe_face(False, True)
            ele.s = current_s
            assign_twiss(ele, twiss0)
            track_matrix(ele, matrix)
            ele.closed_orbit = closed_orbit
            ele.symplectic_track(closed_orbit)
            next_twiss(matrix, twiss0, twiss1)
            for i in range(12):
                twiss0[i] = twiss1[i]
            ele_list.append(ele)
            current_s = current_s + ele.length
        return ele_list

    cdef void _matrix(self, double[6][6] matrix) noexcept:
        # Fringe fields are nonlinear maps; use tracking to linearize them
        # around the current closed orbit (zero for line_matrix).
        if self.FringeQuadEntrance != 0 or self.FringeQuadExit != 0:
            if track_matrix(self, matrix) == 0:
                return
        quad_matrix(matrix, self.length, self._B[1])

    cdef int symplectic_track(self, double[6] particle):
        # The SAMM map is only valid for a pure normal quadrupole without
        # fringe fields.  Any skew, dipole, higher-order or fringe component
        # must go through the atintegrator.
        if (self.n_slices > 1 or self._max_order > 1
                or self._B[0] != 0 or self._A[0] != 0 or self._A[1] != 0
                or self.FringeQuadEntrance != 0 or self.FringeQuadExit != 0):
            return self.symplectic4pass(particle)
        # else use faster method (SAMM)
        x0 = particle[0]
        px0 = particle[1]
        y0 = particle[2]
        py0 = particle[3]
        ct0 = particle[4]
        dp0 = particle[5]
        beta0 = refbeta

        ds = self.length
        k1 = self._B[1]
        d1_square = 1 + 2 * dp0 / beta0 + dp0 * dp0
        if d1_square <= 0:
            return -1
        d1 = sqrt(d1_square)

        w_2 = k1 / d1
        if w_2 >0:
            w = sqrt(w_2)
            xs = sin(w * ds)
            xc = cos(w * ds)
            ys = sinh(w * ds)
            yc = cosh(w * ds)
            xs2 = sin(2 * w * ds)
            ys2 = sinh(2 * w * ds)

            particle[0] = x0 * xc + px0 * xs * w / k1
            particle[1] = -k1 * x0 * xs / w + px0 * xc
            particle[2] = y0 * yc + py0 * ys * w / k1
            particle[3] = k1 * y0 * ys / w + py0 * yc

            d0 = 1 / beta0 + dp0
            d2 = -d0 / d1 / d1 / d1 / 2

            c0 = (1 / beta0 - d0 / d1) * ds
            c11 = k1 * k1 * d2 * (xs2 / w - 2 * ds) / w_2 / 4
            c12 = -k1 * d2 * xs * xs / w_2
            c22 = d2 * (xs2 / w + 2 * ds) / 4
            c33 = k1 * k1 * d2 * (ys2 / w - 2 * ds) / w_2 / 4
            c34 = k1 * d2 * ys * ys / w / w
            c44 = d2 * (ys2 / w + 2 * ds) / 4

            particle[4] = ct0 + c0 + c11 * x0 * x0 + c12 * x0 * px0 + c22 * px0 * px0 + c33 * y0 * y0 + c34 * y0 * py0 + c44 * py0 * py0

        elif w_2 < 0:
            w = sqrt(-w_2)
            xs = sinh(w * ds)
            xc = cosh(w * ds)
            ys = sin(w * ds)
            yc = cos(w * ds)
            xs2 = sinh(2 * w * ds)
            ys2 = sin(2 * w * ds)

            particle[0] = x0 * xc - px0 * xs * w / k1
            particle[1] = -k1 * x0 * xs / w + px0 * xc
            particle[2] = y0 * yc - py0 * ys * w / k1
            particle[3] = k1 * y0 * ys / w + py0 * yc

            d0 = 1 / beta0 + dp0
            d2 = -d0 / d1 / d1 / d1 / 2

            c0 = (1 / beta0 - d0 / d1) * ds
            c11 = k1 * k1 * d2 * (xs2 / w - 2 * ds) / w_2 / 4
            c12 = k1 * d2 * xs * xs / w_2
            c22 = d2 * (xs2 / w + 2 * ds) / 4
            c33 = k1 * k1 * d2 * (ys2 / w - 2 * ds) / w_2 / 4
            c34 = -k1 * d2 * ys * ys / w_2
            c44 = d2 * (ys2 / w + 2 * ds) / 4

            particle[4] = ct0 + c0 + c11 * x0 * x0 + c12 * x0 * px0 + c22 * px0 * px0 + c33 * y0 * y0 + c34 * y0 * py0 + c44 * py0 * py0
        
        else:
            d1_square = 1 - particle[1] ** 2 - particle[3] ** 2 + 2 * particle[5] / refbeta + particle[5] ** 2
            if d1_square <= 0:
                return -1
            d1 = sqrt(d1_square)
            particle[0] = x0 + ds * particle[1] / d1
            particle[2] = y0 + ds * particle[3] / d1
            particle[4] = ct0 + ds * (1 - (1 + refbeta * particle[5]) / d1) / refbeta
        if (particle[0] / self.Ax) ** 2 + (particle[2] / self.Ay) ** 2 > 1:
            return -1
        return 0

    cdef int symplectic4pass(self, double[6] particle):
        cdef double[6] r
        cdef double* fringeIntM0 = NULL
        cdef double* fringeIntP0 = NULL
        if self._has_fringeIntM0:
            fringeIntM0 = &self._fringeIntM0[0]
        if self._has_fringeIntP0:
            fringeIntP0 = &self._fringeIntP0[0]
        r[0] = particle[0]
        r[1] = particle[1]
        r[2] = particle[2]
        r[3] = particle[3]
        r[5] = -particle[4]
        r[4] = particle[5]
        StrMPoleSymplectic4Pass(<double *> &r, self.length, 0.0,
                                &self._A[0], &self._B[0], self._max_order, self.n_slices,
                                0.0, 0.0, 0, 0, 0.0, 0.0,
                                self.FringeQuadEntrance, self.FringeQuadExit,
                                fringeIntM0, fringeIntP0,
                                <double *> NULL, <double *> NULL,
                                <double *> NULL, <double *> NULL,
                                <double *> NULL, <double *> NULL,
                                1.0, 1)

        particle[0] = r[0]
        particle[1] = r[1]
        particle[2] = r[2]
        particle[3] = r[3]
        particle[4] = -r[5]
        particle[5] = r[4]
        if not (particle[0] / self.Ax) ** 2 + (particle[2] / self.Ay) ** 2 < 1:
            return -1
        return 0

    cdef int radiation_track(self, double[6] particle):
        cdef double[6] r
        cdef double* fringeIntM0 = NULL
        cdef double* fringeIntP0 = NULL
        if self._has_fringeIntM0:
            fringeIntM0 = &self._fringeIntM0[0]
        if self._has_fringeIntP0:
            fringeIntP0 = &self._fringeIntP0[0]
        r[0] = particle[0]
        r[1] = particle[1]
        r[2] = particle[2]
        r[3] = particle[3]
        r[5] = -particle[4]
        r[4] = particle[5]

        StrMPoleSymplectic4RadPass(<double *> &r, self.length, 0.0,
                                   &self._A[0], &self._B[0], self._max_order, self.n_slices,
                                   0.0, 0.0, 0, 0, 0.0, 0.0,
                                   self.FringeQuadEntrance, self.FringeQuadExit,
                                   fringeIntM0, fringeIntP0,
                                   <double *> NULL, <double *> NULL,
                                   <double *> NULL, <double *> NULL,
                                   <double *> NULL, <double *> NULL,
                                   1.0, refgamma, <double *> NULL, 1)

        particle[0] = r[0]
        particle[1] = r[1]
        particle[2] = r[2]
        particle[3] = r[3]
        particle[4] = -r[5]
        particle[5] = r[4]
        if not (particle[0] / self.Ax) ** 2 + (particle[2] / self.Ay) ** 2 < 1:
            return -1
        return 0

    cpdef copy(self):
        cdef Quadrupole ele = Quadrupole(self.name, self.length, self._B[1], 2.0 * self._B[2],
                                         6.0 * self._B[3], self.n_slices, self.Ax, self.Ay)
        ele._copy_polynom_from(self)
        ele._copy_fringe_from(self)
        return ele

    cpdef linear_optics(self):
        cdef double[12] twiss0 = [self.betax, self.alphax, self.gammax, self.betay, self.alphay, self.gammay, self.etax, self.etaxp, self.etay, self.etayp, self.psix, self.psiy]
        cdef double[7] integrals = [0, 0, 0, 0, 0, 0, 0]
        cdef double[12] twiss1
        cdef double[6][6] matrix
        # TODO: linear optics with fringe 

        self._matrix(matrix)
        next_twiss(matrix, twiss0, twiss1)
        betax0 = twiss0[0]
        betaz0 = twiss0[3]
        alphax0 = twiss0[1]
        gammax0 = twiss0[2]
        alphaz0 = twiss0[4]
        gammaz0 = twiss0[5]

        ll = self.length

        K = self._B[1]
        kx2 = K
        kz2 = -K

        alphax1 = twiss1[1]
        alphaz1 = twiss1[4]

        if K != 0.0:
            betax_ave = ((gammax0 + betax0 * kx2) + (alphax1 - alphax0) / ll) / 2 / kx2
            betaz_ave = ((gammaz0 + betaz0 * kz2) + (alphaz1 - alphaz0) / ll) / 2 / kz2
        else:
            betax_ave = betax0 - alphax0 * ll + gammax0 * ll**2 / 3
            betaz_ave = betaz0 - alphaz0 * ll + gammaz0 * ll**2 / 3

        integrals[5] += (-betax_ave * ll * kx2) / 4 / pi
        integrals[6] += (-betaz_ave * ll * kz2) / 4 / pi        
        return integrals, twiss1

    cpdef driving_terms(self, delta):
        cdef double[12] twiss0 = [self.betax, self.alphax, self.gammax, self.betay, self.alphay, self.gammay, self.etax, self.etaxp, self.etay, self.etayp, self.psix, self.psiy]
        cdef double[6][6] matrix
        cdef double[6] closed_orbit
        cdef double[12] twiss1
        cdef double length, b4l, b3l
        cdef double k1 = self._B[1]
        cdef double k2 = 2.0 * self._B[2]
        cdef double k3 = 6.0 * self._B[3]
        cdef complex h21000, h30000, h10110, h10020, h10200, jj
        cdef complex h21000j, h30000j, h10110j, h10020j, h10200j
        cdef complex  h22000, h11110, h00220, h31000, h40000, h20110, h11200, h20020, h20200, h00310, h00400
        jj = complex(0, 1)
        h21000 = h30000 = h10110 = h10020 = h10200 = 0
        h22000 = h11110 = h00220 = h31000 = h40000 = h20110 = h11200 = h20020 = h20200 = h00310 = h00400 = 0
        n_slices = 4
        length = self.length / n_slices
        sub_slices = max(int(self.n_slices / n_slices), 1)
        b4l = length * k3 / 6
        b3l_0 = length * k2 / 2
        ele_slice = Quadrupole(self.name, length, k1, k2, k3, sub_slices, self.Ax, self.Ay)
        ele_slice._copy_polynom_from(self)
        closed_orbit = self.closed_orbit
        for i in range(4):
            # Disable the internal faces of the four integration slices.
            ele_slice._copy_fringe_from(self)
            if i == 0:
                ele_slice._zero_fringe_face(False, False)
            elif i == 3:
                ele_slice._zero_fringe_face(True, False)
            else:
                ele_slice._zero_fringe_face(True, True)
                ele_slice._zero_fringe_face(False, True)
            assign_twiss(ele_slice, twiss0)
            ele_slice.closed_orbit = closed_orbit
            xco = closed_orbit[0]
            track_matrix(ele_slice, matrix)
            ele_slice.symplectic_track(closed_orbit)
            next_twiss(matrix, twiss0, twiss1)
            b3l = b4l * 3 * xco + b3l_0
            betax = (twiss0[0] + twiss1[0]) / 2
            betay = (twiss0[3] + twiss1[3]) / 2
            psix = (twiss0[10] + twiss1[10]) / 2
            psiy = (twiss0[11] + twiss1[11]) / 2

            if b3l != 0:
                h21000j = -b3l * betax ** 1.5 * (cos(psix) + jj * sin(psix)) / 8
                h30000j = -b3l * betax ** 1.5 * (cos(3 * psix) + jj * sin(3 * psix)) / 24
                h10110j = b3l * betax ** 0.5 * betay * (cos(psix) + jj * sin(psix)) / 4
                h10020j = b3l * betax ** 0.5 * betay * (cos(psix - 2 * psiy) + jj * sin(psix - 2 * psiy)) / 8
                h10200j = b3l * betax ** 0.5 * betay * (cos(psix + 2 * psiy) + jj * sin(psix + 2 * psiy)) / 8
    
                h12000j = h21000j.conjugate()
                h01110j = h10110j.conjugate()
                h01200j = h10020j.conjugate()
                h12000 = h21000.conjugate()
                h01110 = h10110.conjugate()
                h01200 = h10020.conjugate()
    
                h22000 = h22000 + jj * ((h21000 * h12000j - h12000 * h21000j) * 3 
                      + (h30000 * h30000j.conjugate() - h30000.conjugate() * h30000j) * 9)
    
                h11110 = h11110 + jj * ((h21000 * h01110j - h01110 * h21000j) * 2 
                      - (h12000 * h10110j - h10110 * h12000j) * 2 
                      - (h10020 * h01200j - h01200 * h10020j) * 4 
                      + (h10200 * h10200j.conjugate() - h10200.conjugate() * h10200j) * 4)
    
                h00220 = h00220 + jj * ((h10020 * h01200j - h01200 * h10020j) 
                      + (h10200 * h10200j.conjugate() - h10200.conjugate() * h10200j) 
                      + (h10110 * h01110j - h01110 * h10110j))
    
                h31000 = h31000 + jj * (h30000 * h12000j - h12000 * h30000j) * 6
    
                h40000 = h40000 + jj * (h30000 * h21000j - h21000 * h30000j) * 3
    
                h20110 = h20110 + jj * ((h30000 * h01110j - h01110 * h30000j) * 3 
                      - (h21000 * h10110j - h10110 * h21000j) 
                      + (h10200 * h10020j - h10020 * h10200j) * 4)
    
                h11200 = h11200 + jj * ((h10200 * h12000j - h12000 * h10200j) * 2 
                      + (h21000 * h01200j - h01200 * h21000j) * 2 
                      + (h10200 * h01110j - h01110 * h10200j) * 2 
                      - (h10110 * h01200j - h01200 * h10110j) * 2)
    
                h20020 = h20020 + jj * (-(h21000 * h10020j - h10020 * h21000j) 
                      + (h30000 * h10200j.conjugate() - h10200.conjugate() * h30000j) * 3 
                      + (h10110 * h10020j - h10020 * h10110j) * 2)
    
                h20200 = h20200 + jj * ((h30000 * h01200j - h01200 * h30000j) * 3 
                      + (h10200 * h21000j - h21000 * h10200j) 
                      - (h10110 * h10200j - h10200 * h10110j) * 2)
    
                h00310 = h00310 + jj * ((h10200 * h01110j - h01110 * h10200j) 
                      + (h10110 * h01200j - h01200 * h10110j))
    
                h00400 = h00400 + jj * (h10200 * h01200j - h01200 * h10200j)
                h21000 += h21000j
                h30000 += h30000j
                h10110 += h10110j
                h10020 += h10020j
                h10200 += h10200j

            h22000 = h22000 - 3 * b4l * betax ** 2 / 32
            h11110 = h11110 + 3 * b4l * betax * betay / 8
            h00220 = h00220 - 3 * b4l * betay ** 2 / 32
            
            h31000 = h31000 - b4l * betax ** 2 * (cos(2 * psix) + jj * sin(2 * psix)) / 16
            h40000 = h40000 - b4l * betax ** 2 * (cos(4 * psix) + jj * sin(4 * psix)) / 64
            h20110 = h20110 + 3 * b4l * betax * betay * (cos(2 * psix) + jj * sin(2 * psix)) / 16
            h11200 = h11200 + 3 * b4l * betax * betay * (cos(2 * psiy) + jj * sin(2 * psiy)) / 16
            h20020 = h20020 + 3 * b4l * betax * betay * (cos(2 * psix - 2 * psiy) + jj * sin(2 * psix - 2 * psiy)) / 32
            h20200 = h20200 + 3 * b4l * betax * betay * (cos(2 * psix + 2 * psiy) + jj * sin(2 * psix + 2 * psiy)) / 32
            h00310 = h00310 - b4l * betay ** 2 * (cos(2 * psiy) + jj * sin(2 * psiy)) / 16
            h00400 = h00400 - b4l * betay ** 2 * (cos(4 * psiy) + jj * sin(4 * psiy)) / 64
            for i in range(12):
                twiss0[i] = twiss1[i]
        return np.array([h21000, h30000, h10110, h10020, h10200,
                         h22000, h11110, h00220, h31000, h40000, h20110, h11200, h20020, h20200, h00310, h00400])


cdef quad_matrix(double[6][6] matrix, double length, double k1):
    cdef double sqk, sqkl
    for i in range(6):
        for j in range(6):
            if i == j:
                matrix[i][j] = 1
            else:
                matrix[i][j] = 0
    if k1 > 0:
        sqk = sqrt(k1)
        sqkl = sqk * length
        matrix[0][0] = cos(sqkl)
        matrix[0][1] = sin(sqkl) / sqk
        matrix[1][0] = - sqk * sin(sqkl)
        matrix[1][1] = cos(sqkl)
        matrix[2][2] = cosh(sqkl)
        matrix[2][3] = sinh(sqkl) / sqk
        matrix[3][2] = sqk * sinh(sqkl)
        matrix[3][3] = cosh(sqkl)
        matrix[4][5] = length / refgamma ** 2
    elif k1 < 0:
        sqk = sqrt(-k1)
        sqkl = sqk * length
        matrix[0][0] = cosh(sqkl)
        matrix[0][1] = sinh(sqkl) / sqk
        matrix[1][0] = sqk * sinh(sqkl)
        matrix[1][1] = cosh(sqkl)
        matrix[2][2] = cos(sqkl)
        matrix[2][3] = sin(sqkl) / sqk
        matrix[3][2] = - sqk * sin(sqkl)
        matrix[3][3] = cos(sqkl)
        matrix[4][5] = length / refgamma ** 2
    else:
        for i in range(6):
            for j in range(6):
                if i == j:
                    matrix[i][j] = 1
                else:
                    matrix[i][j] = 0
        matrix[0][1] = length
        matrix[2][3] = length
        matrix[4][5] = length / refgamma ** 2