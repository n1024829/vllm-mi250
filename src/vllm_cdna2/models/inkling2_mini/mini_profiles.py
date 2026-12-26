"""Explicit Mini DSpark context, scheduler, cache and replay profile geometry.

The profiles here are offline contracts only. They describe the existing 4K and
256K TP1 profiles plus candidate 256K/512K/1M long-context geometry for TP2/TP4/TP8
qualification. Selecting a candidate profile is explicit and does not change any
serving default or ``configs/`` file.
"""

import os
from dataclasses import dataclass

PROFILE_ENV = "VLLM_CDNA2_MINI_PROFILE"
BLOCK_SIZE = 32
POSITION_LIMIT = 1048576
SHARED_SCHEDULER = "vllm_cdna2.models.inkling2_mini.mini_shared.SharedPrefixScheduler"
ALLOWED_TP = (1, 2, 4, 8)
_1M_CAVEAT = (
    "The publisher position limit is 1,048,576 tokens. This profile reserves "
    "512 suffix, 256 reply and 32 in-flight positions inside that limit, so a "
    "full 1,048,576-token input plus any reply is not admitted and requires "
    "separate position-extension qualification."
)


def _strict_int(value, name, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid profile {name}")
    return value


@dataclass(frozen=True)
class MiniDSparkProfile:
    """One validated Mini DSpark serving profile.

    For long-context profiles, ``input_tokens + suffix_tokens + reply_tokens +
    in_flight_tokens == max_model_len``. The 4K profile is the existing combined
    input+reply limit and has no separate long-context reserves.
    """

    name: str
    max_model_len: int
    input_tokens: int
    suffix_tokens: int
    reply_tokens: int
    in_flight_tokens: int
    slots: int
    batch_tokens: int
    prefix_caching: bool
    allowed_tp: tuple[int, ...]
    implicit_tp: tuple[int, ...]
    retention_interval: int | None = None
    gpu_memory_utilization: float | None = None
    scheduler_cls: str | None = None
    async_scheduling: bool = False
    async_depth: int = 0
    long_prefill_threshold: int | None = None
    draft_sliding_window: int = 1024
    replay_boundary: int | None = None
    tp_slots: tuple[tuple[int, int], ...] = ()
    probabilistic_only: bool = False
    candidate: bool = False
    position_limit: int = POSITION_LIMIT
    caveat: str | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Invalid profile name")
        _strict_int(self.max_model_len, "max_model_len")
        _strict_int(self.input_tokens, "input_tokens")
        for name in ("suffix_tokens", "reply_tokens", "in_flight_tokens"):
            _strict_int(getattr(self, name), name, minimum=0)
        _strict_int(self.slots, "slots")
        _strict_int(self.batch_tokens, "batch_tokens")
        _strict_int(self.position_limit, "position_limit")
        if self.max_model_len > self.position_limit:
            raise ValueError("Profile exceeds the publisher position limit")
        if self.batch_tokens > self.max_model_len:
            raise ValueError("Profile batch budget exceeds max_model_len")
        if self.max_model_len == 4096:
            if (
                self.input_tokens != 4096
                or self.suffix_tokens
                or self.reply_tokens
                or self.in_flight_tokens
                or self.prefix_caching
                or self.retention_interval is not None
                or self.scheduler_cls is not None
                or self.replay_boundary is not None
                or self.async_scheduling
                or self.async_depth
            ):
                raise ValueError("Invalid 4K profile geometry")
        else:
            if self.max_model_len <= 4096:
                raise ValueError("Invalid long-context profile length")
            if (
                self.suffix_tokens < 1
                or self.reply_tokens < 1
                or self.in_flight_tokens < 1
                or self.input_tokens % BLOCK_SIZE
                or self.input_tokens + self.suffix_tokens + self.reply_tokens + self.in_flight_tokens
                != self.max_model_len
            ):
                raise ValueError("Invalid long-context profile reserve geometry")
        if self.max_model_len == self.position_limit and not self.caveat:
            raise ValueError("1M profile requires an explicit position-limit caveat")

        if (
            not self.allowed_tp
            or any(type(tp) is not int or tp not in ALLOWED_TP for tp in self.allowed_tp)
            or len(set(self.allowed_tp)) != len(self.allowed_tp)
            or (not self.implicit_tp and not self.candidate)
            or (self.implicit_tp and self.candidate)
            or any(tp not in self.allowed_tp for tp in self.implicit_tp)
        ):
            raise ValueError("Invalid profile TP admission")
        for entry in self.tp_slots:
            if (
                not isinstance(entry, tuple)
                or len(entry) != 2
                or entry[0] not in self.allowed_tp
                or type(entry[1]) is not int
                or entry[1] < 1
            ):
                raise ValueError("Invalid profile TP slot geometry")
        if len({tp for tp, _ in self.tp_slots}) != len(self.tp_slots):
            raise ValueError("Duplicate profile TP slot geometry")

        if type(self.prefix_caching) is not bool:
            raise ValueError("Invalid profile prefix caching flag")
        if self.prefix_caching:
            _strict_int(self.retention_interval, "retention_interval", minimum=0)
            if self.retention_interval > self.max_model_len:
                raise ValueError("Profile retention exceeds max_model_len")
            if self.retention_interval and self.retention_interval % BLOCK_SIZE:
                raise ValueError("Profile retention is not block aligned")
            if self.retention_interval == 0 and self.scheduler_cls is not None:
                raise ValueError("Profile scheduler requires positive retention")
            if self.retention_interval > 0 and self.scheduler_cls != SHARED_SCHEDULER:
                raise ValueError("Sparse retention requires the shared scheduler")
        elif (
            self.retention_interval is not None
            or self.scheduler_cls is not None
            or self.replay_boundary is not None
        ):
            raise ValueError("Prefix-cache disabled profile cannot retain draft history")

        if self.scheduler_cls not in (None, SHARED_SCHEDULER):
            raise ValueError("Unknown profile scheduler")
        if type(self.async_scheduling) is not bool:
            raise ValueError("Invalid profile async scheduling flag")
        if self.async_scheduling:
            _strict_int(self.async_depth, "async_depth")
        elif self.async_depth != 0:
            raise ValueError("Disabled async scheduling requires zero depth")
        if self.replay_boundary is not None:
            _strict_int(self.replay_boundary, "replay_boundary")
            if (
                self.replay_boundary != self.input_tokens
                or self.replay_boundary % BLOCK_SIZE
                or not self.prefix_caching
                or not self.retention_interval
                or self.scheduler_cls != SHARED_SCHEDULER
                or not self.async_scheduling
            ):
                raise ValueError("Invalid profile draft replay boundary")
        elif self.retention_interval and self.retention_interval > 0:
            raise ValueError("Sparse retention requires a replay boundary")

        if self.long_prefill_threshold is not None:
            _strict_int(self.long_prefill_threshold, "long_prefill_threshold")
            if self.long_prefill_threshold > self.batch_tokens:
                raise ValueError("Invalid profile long-prefill threshold")
        _strict_int(self.draft_sliding_window, "draft_sliding_window")
        if self.draft_sliding_window > self.max_model_len:
            raise ValueError("Profile draft sliding window exceeds max_model_len")
        if self.gpu_memory_utilization is not None:
            value = self.gpu_memory_utilization
            if type(value) not in (int, float) or not 0 < value <= 1:
                raise ValueError("Invalid profile GPU memory utilization")
        if type(self.probabilistic_only) is not bool or type(self.candidate) is not bool:
            raise ValueError("Invalid profile flag")
        if self.candidate and self.implicit_tp:
            raise ValueError("Candidate profiles require explicit selection")
        if self.caveat is not None and (not isinstance(self.caveat, str) or not self.caveat):
            raise ValueError("Invalid profile caveat")

    def slots_for(self, tp):
        if tp not in self.allowed_tp:
            raise ValueError(f"TP{tp} is not admitted by profile {self.name}")
        for entry_tp, slots in self.tp_slots:
            if entry_tp == tp:
                return slots
        return self.slots

    @property
    def replay_prompt_tokens(self):
        if self.replay_boundary is None:
            return None
        return self.input_tokens + self.suffix_tokens


_PROFILES = (
    MiniDSparkProfile(
        name="4k",
        max_model_len=4096,
        input_tokens=4096,
        suffix_tokens=0,
        reply_tokens=0,
        in_flight_tokens=0,
        slots=4,
        batch_tokens=512,
        prefix_caching=False,
        allowed_tp=(1, 2, 4, 8),
        implicit_tp=(1, 2, 4, 8),
    ),
    MiniDSparkProfile(
        name="256k-chat",
        max_model_len=262928,
        input_tokens=262144,
        suffix_tokens=512,
        reply_tokens=256,
        in_flight_tokens=16,
        slots=2,
        tp_slots=((2, 2), (4, 4), (8, 4)),
        batch_tokens=4096,
        prefix_caching=True,
        allowed_tp=(1, 2, 4, 8),
        implicit_tp=(1,),
        retention_interval=0,
        gpu_memory_utilization=0.92,
        async_scheduling=True,
        async_depth=2,
        long_prefill_threshold=64,
        probabilistic_only=True,
    ),
    MiniDSparkProfile(
        name="256k-shared",
        max_model_len=262928,
        input_tokens=262144,
        suffix_tokens=512,
        reply_tokens=256,
        in_flight_tokens=16,
        slots=4,
        tp_slots=((2, 2),),
        batch_tokens=4096,
        prefix_caching=True,
        allowed_tp=(1, 2, 4, 8),
        implicit_tp=(1,),
        retention_interval=16384,
        scheduler_cls=SHARED_SCHEDULER,
        async_scheduling=True,
        async_depth=2,
        replay_boundary=262144,
    ),
    MiniDSparkProfile(
        name="512k-chat",
        max_model_len=525072,
        input_tokens=524288,
        suffix_tokens=512,
        reply_tokens=256,
        in_flight_tokens=16,
        slots=4,
        tp_slots=((2, 1),),
        batch_tokens=4096,
        prefix_caching=True,
        allowed_tp=(1, 2, 4, 8),
        implicit_tp=(),
        retention_interval=0,
        gpu_memory_utilization=0.92,
        async_scheduling=True,
        async_depth=2,
        long_prefill_threshold=64,
        probabilistic_only=True,
        candidate=True,
    ),
    MiniDSparkProfile(
        name="512k-shared",
        max_model_len=525072,
        input_tokens=524288,
        suffix_tokens=512,
        reply_tokens=256,
        in_flight_tokens=16,
        slots=4,
        tp_slots=((2, 1),),
        batch_tokens=4096,
        prefix_caching=True,
        allowed_tp=(1, 2, 4, 8),
        implicit_tp=(),
        retention_interval=16384,
        scheduler_cls=SHARED_SCHEDULER,
        async_scheduling=True,
        async_depth=2,
        replay_boundary=524288,
        candidate=True,
    ),
    MiniDSparkProfile(
        name="1m-chat",
        max_model_len=1048576,
        input_tokens=1047776,
        suffix_tokens=512,
        reply_tokens=256,
        in_flight_tokens=32,
        slots=2,
        tp_slots=((2, 1),),
        batch_tokens=4096,
        prefix_caching=True,
        allowed_tp=(1, 2, 4, 8),
        implicit_tp=(),
        retention_interval=0,
        gpu_memory_utilization=0.92,
        async_scheduling=True,
        async_depth=2,
        long_prefill_threshold=64,
        probabilistic_only=True,
        candidate=True,
        caveat=_1M_CAVEAT,
    ),
    MiniDSparkProfile(
        name="1m-shared",
        max_model_len=1048576,
        input_tokens=1047776,
        suffix_tokens=512,
        reply_tokens=256,
        in_flight_tokens=32,
        slots=2,
        tp_slots=((2, 1),),
        batch_tokens=4096,
        prefix_caching=True,
        allowed_tp=(1, 2, 4, 8),
        implicit_tp=(),
        retention_interval=16384,
        scheduler_cls=SHARED_SCHEDULER,
        async_scheduling=True,
        async_depth=2,
        replay_boundary=1047776,
        candidate=True,
        caveat=_1M_CAVEAT,
    ),
)
PROFILES = {profile.name: profile for profile in _PROFILES}


def profile(name):
    if name not in PROFILES:
        raise ValueError(f"Unknown Mini DSpark profile: {name!r}")
    return PROFILES[name]


def selected_profile():
    name = os.environ.get(PROFILE_ENV)
    if name is None:
        return None
    if not name or name not in PROFILES:
        raise ValueError(f"Unknown {PROFILE_ENV} profile: {name!r}")
    return PROFILES[name]


def profiles_for_length(length):
    return tuple(profile for profile in _PROFILES if profile.max_model_len == length)


def implicit_profiles(length, tp):
    if tp not in ALLOWED_TP:
        return ()
    return tuple(
        profile for profile in _PROFILES if profile.max_model_len == length and tp in profile.implicit_tp
    )


def allows_tp(length, tp):
    if tp not in ALLOWED_TP:
        return False
    selected = selected_profile()
    if selected is not None:
        return selected.max_model_len == length and tp in selected.allowed_tp
    return bool(implicit_profiles(length, tp))
