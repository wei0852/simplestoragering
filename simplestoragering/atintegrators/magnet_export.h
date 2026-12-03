/* SPDX-License-Identifier: MIT */

#ifndef SIMPLESTORAGERING_MAGNET_EXPORT_H
#define SIMPLESTORAGERING_MAGNET_EXPORT_H

/*
 * Exported entry point for the templated AT magnet integrators.
 *
 * The upstream AT build compiles every pass method as its own shared object, so
 * it only needs the static magnet() function and the pyAT trackFunction().  In
 * simplestoragering the pass methods are linked into Cython extension modules
 * and called directly with a phase-space array, so a plain C entry point with
 * the full magnet() parameter list is provided here.
 *
 * MAGNET_PASS must be defined by the including pass-method file.
 */

void MAGNET_PASS(double *r, double le, double bending_angle,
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
#if defined(RADIATION)
                 double gamma0, double *bdiff,
#endif
                 int num_particles)
{
    /* Same guard as the upstream trackFunction: avoid 0/0 for zero-length elements. */
    if (le != 0.0) {
        magnet(r, le, bending_angle, A, B, max_order, num_int_steps,
               entrance_angle, exit_angle,
               FringeBendEntrance, FringeBendExit,
               gK_entrance, gK_exit,
               FringeQuadEntrance, FringeQuadExit,
               fringeIntM0, fringeIntP0,
               T1, T2, R1, R2, RApertures, EApertures,
               scaling,
#if defined(RADIATION)
               gamma0, bdiff,
#endif
               num_particles);
    }
}

#endif /* SIMPLESTORAGERING_MAGNET_EXPORT_H */
