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

#define MAGNET_PASS StrMPoleSymplectic4Pass
#define INTEGRATOR_4

#include "drift_expanded.h"    /* drift */
#include "kick_kn.h"  /* kick */
#include "straight_multipole.h"

#include "magnet_template.h"

#include "magnet_export.h"
