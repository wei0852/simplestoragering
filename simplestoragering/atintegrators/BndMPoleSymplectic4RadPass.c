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

#define MAGNET_PASS BndMPoleSymplectic4RadPass
#define DEFAULT_BEND_FRINGE 1
#define INTEGRATOR_4
#define RADIATION
#define DIFFUSION

#include "drift_expanded.h"
#include "kick_h_k0h_k1h_kn.h"
#include "curved_dipole.h"

#include "magnet_template.h"

#include "magnet_export.h"
