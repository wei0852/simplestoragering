/* SPDX-License-Identifier: MIT */

/*
 * Declarations of the AT-derived integrators used by simplestoragering.
 *
 * The implementations are compiled as separate C sources into the Cython
 * extension modules.  The magnet entry points keep the full upstream
 * magnet() parameter list; callers that do not use misalignments, apertures
 * or field scaling pass NULL / 0 / 1.0.
 */

#ifndef SIMPLESTORAGERING_ATINTEGRATORS_H
#define SIMPLESTORAGERING_ATINTEGRATORS_H

void StrMPoleSymplectic4Pass(double *r, double le, double bending_angle,
                             double *A, double *B,
                             int max_order, int num_int_steps,
                             double entrance_angle, double exit_angle,
                             int FringeBendEntrance, int FringeBendExit,
                             double gK_entrance, double gK_exit,
                             int FringeQuadEntrance, int FringeQuadExit,
                             double *fringeIntM0, double *fringeIntP0,
                             double *T1, double *T2,
                             double *R1, double *R2,
                             double *RApertures, double *EApertures,
                             double scaling, int num_particles);

void StrMPoleSymplectic4RadPass(double *r, double le, double bending_angle,
                                double *A, double *B,
                                int max_order, int num_int_steps,
                                double entrance_angle, double exit_angle,
                                int FringeBendEntrance, int FringeBendExit,
                                double gK_entrance, double gK_exit,
                                int FringeQuadEntrance, int FringeQuadExit,
                                double *fringeIntM0, double *fringeIntP0,
                                double *T1, double *T2,
                                double *R1, double *R2,
                                double *RApertures, double *EApertures,
                                double scaling,
                                double gamma0, double *bdiff,
                                int num_particles);

void BndMPoleSymplectic4Pass(double *r, double le, double bending_angle,
                             double *A, double *B,
                             int max_order, int num_int_steps,
                             double entrance_angle, double exit_angle,
                             int FringeBendEntrance, int FringeBendExit,
                             double gK_entrance, double gK_exit,
                             int FringeQuadEntrance, int FringeQuadExit,
                             double *fringeIntM0, double *fringeIntP0,
                             double *T1, double *T2,
                             double *R1, double *R2,
                             double *RApertures, double *EApertures,
                             double scaling, int num_particles);

void BndMPoleSymplectic4RadPass(double *r, double le, double bending_angle,
                                double *A, double *B,
                                int max_order, int num_int_steps,
                                double entrance_angle, double exit_angle,
                                int FringeBendEntrance, int FringeBendExit,
                                double gK_entrance, double gK_exit,
                                int FringeQuadEntrance, int FringeQuadExit,
                                double *fringeIntM0, double *fringeIntP0,
                                double *T1, double *T2,
                                double *R1, double *R2,
                                double *RApertures, double *EApertures,
                                double scaling,
                                double gamma0, double *bdiff,
                                int num_particles);

void RFCavityPass(double *r_in, double le, double nv, double freq,
                  double h, double lag, double philag,
                  int nturn, double T0, int num_particles);

#endif /* SIMPLESTORAGERING_ATINTEGRATORS_H */
