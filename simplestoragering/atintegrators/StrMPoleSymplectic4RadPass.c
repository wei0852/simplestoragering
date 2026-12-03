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

#define MAGNET_PASS StrMPoleSymplectic4RadPass
#define INTEGRATOR_4
#define RADIATION
#define DIFFUSION

#include "drift_expanded.h"
#include "kick_kn.h"
#include "straight_multipole.h"

#include "magnet_template.h"

#include "magnet_export.h"
