/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Derived from Accelerator Toolbox (https://github.com/atcollab/at),
 * Copyright 2024 the Accelerator Toolbox Developers.
 * Licensed under the Apache License, Version 2.0.
 * See LICENSE in this directory.
 *
 * Modified for simplestoragering.
 */

#ifndef ATTYPES_H
#define ATTYPES_H

#ifndef OMP_PARTICLE_THRESHOLD
#define OMP_PARTICLE_THRESHOLD (10)
#endif

struct elem;

struct parameters
{
  int nturn;
  int num_turns;
  double RingLength;
  double T0;
  double s_coord;
  double energy;
  double rest_energy;
  double charge;
  double beam_current;
  int nbunch;
  double *bunch_spos;
  double *bunch_currents;
  struct pcg_state_setseq_64 *common_rng;
  struct pcg_state_setseq_64 *thread_rng;
  double *bdiff;
  double *fillpattern;
  int harmonic_number;
};

#endif /*ATTYPES_H*/
