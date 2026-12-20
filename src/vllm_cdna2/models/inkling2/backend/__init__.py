# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm_cdna2.runtime import linear_plan, profile

MINI_EXPERT_WARPS = profile().warps
MINI_PROJECTION = profile().projection
if profile().tuned:
    MINI_LINEAR = linear_plan()
    MINI_DECODE_WAVES = 3
