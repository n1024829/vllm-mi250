# SPDX-License-Identifier: Apache-2.0
"""Inkling2 capture id validation on a real gfx90a device.

The target is the only place that knows its layer-visit count, so the
fail-closed contract for draft feature ids lives in
`Inkling2ForConditionalGeneration.set_aux_hidden_state_layers` and can only
be imported on ROCm (the AMD model module queries the platform at import
time). Ids must be strictly increasing ints; every id but optionally the
last is a layer visit in `[0, num_layer_visits)`; the trailing id may be
the raw final-norm sentinel (`num_layer_visits`) or that sentinel after the
Eagle3 `+1` conversion (`num_layer_visits + 1`), both of which the capture
satisfies by appending the post-final-norm state unconditionally. Anything
else must be rejected before a batch ever runs — an out-of-range id would
otherwise never match a capture slot and silently shift every feature the
draft reads.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from vllm.platforms import current_platform

from vllm_cdna2.models.inkling2.backend.loop import Inkling2LoopForConditionalGeneration

pytestmark = [
    pytest.mark.accuracy,
    pytest.mark.skipif(
        not (current_platform.is_rocm() and current_platform.is_device_capability(90)),
        reason="capture id validation imports the ROCm inkling2 model",
    ),
]


def _target(num_visits: int = 48):
    # object.__new__ skips full model construction: the validation reads
    # only text_config and assigns onto .model.
    target = object.__new__(Inkling2LoopForConditionalGeneration)
    target.text_config = SimpleNamespace(num_layer_visits=num_visits)
    target.model = SimpleNamespace(aux_hidden_state_layers=())
    return target


@pytest.mark.parametrize(
    "ids",
    [
        (6, 24, 42, 49),  # +1-converted DFlash ids: sentinel becomes 49
        (5, 23, 41, 48),  # raw DSpark ids: sentinel stays at 48
        (6, 24, 42),  # no sentinel: plain visit features
    ],
)
def test_accepts_working_draft_feature_ids(ids):
    target = _target()
    target.set_aux_hidden_state_layers(ids)
    assert target.model.aux_hidden_state_layers == ids


@pytest.mark.parametrize(
    "ids",
    [
        (6, 24, 50),  # trailing id past the +1 sentinel
        (6, 24, 42, 49, 50),  # extra id past the sentinel
        (6, 24, 48, 49),  # a sentinel in a non-trailing slot
        (24, 6, 42, 49),  # unsorted
        (6, 6, 24, 42, 49),  # duplicates
        (-6, 24, 42, 49),  # negative visit
        (6.0, 24, 42, 49),  # non-int
        (),  # empty: no features configured
    ],
)
def test_rejects_invalid_draft_feature_ids(ids):
    with pytest.raises(ValueError):
        _target().set_aux_hidden_state_layers(ids)


pytestmark = pytest.mark.architecture
