# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import random
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.distributed as dist

from .base import BucketReplicator

__all__ = ["DelayDistribution", "SimulatedDelayReplicator"]


class DelayDistribution:
    """How many steps late each bucket's replication result is applied.

    Parsed from a spec string:

    - ``fixed:D``: every result is D steps late.
    - ``mix:p0,p1,...,pK``: each result is independently k steps late with
      probability pk.
    - ``bursty:ENTER,EXIT:q0,...,qK:r0,...,rK``: a two-state network shared by
      all buckets. Each step the network enters congestion with probability
      ENTER (from normal) or leaves it with probability EXIT; delays are drawn
      from q in normal steps and from r in congested steps, independently per
      bucket.

    Draws are pure functions of (seed, bucket, step), so every rank and node
    gets the same delays without communicating.
    """

    def __init__(self, spec: str, seed: int = 0):
        self.spec = spec
        self.seed = seed
        kind, _, rest = spec.partition(":")
        if kind == "fixed":
            delay = int(rest)
            if delay < 0:
                raise ValueError(f"negative delay in {spec!r}")
            self.normal = [0.0] * delay + [1.0]
            self.congested = None
        elif kind == "mix":
            self.normal = self._probs(rest, spec)
            self.congested = None
        elif kind == "bursty":
            parts = rest.split(":")
            if len(parts) != 3:
                raise ValueError(f"bursty spec needs ENTER,EXIT:q...:r..., got {spec!r}")
            self.p_enter, self.p_exit = (float(x) for x in parts[0].split(","))
            self.normal = self._probs(parts[1], spec)
            self.congested = self._probs(parts[2], spec)
        else:
            raise ValueError(f"unknown delay distribution {spec!r}")
        self.max_delay = max(len(self.normal), len(self.congested or [])) - 1
        self._congested_at: List[bool] = []  # Network state by step, computed lazily.

    @staticmethod
    def _probs(text: str, spec: str) -> List[float]:
        probs = [float(x) for x in text.split(",")]
        if any(p < 0 for p in probs) or abs(sum(probs) - 1.0) > 1e-6:
            raise ValueError(f"delay probabilities must be non-negative and sum to 1 in {spec!r}")
        return probs

    def mean_delay(self) -> float:
        """Expected delay in steps (for bursty: under the stationary state)."""
        mean = lambda probs: sum(k * p for k, p in enumerate(probs))
        if self.congested is None:
            return mean(self.normal)
        congested_frac = self.p_enter / (self.p_enter + self.p_exit)
        return (1 - congested_frac) * mean(self.normal) + congested_frac * mean(self.congested)

    def is_congested(self, step: int) -> bool:
        while len(self._congested_at) <= step:
            t = len(self._congested_at)
            u = random.Random(self.seed * 1_000_003 + t).random()
            prev = self._congested_at[-1] if self._congested_at else False
            self._congested_at.append(u >= self.p_exit if prev else u < self.p_enter)
        return self._congested_at[step]

    def sample(self, bucket_id: int, step: int) -> int:
        probs = self.normal
        if self.congested is not None and self.is_congested(step):
            probs = self.congested
        u = random.Random(((self.seed * 1_000_003 + bucket_id) * 1_000_003 + step) ^ 0x5DE1A7).random()
        cumulative = 0.0
        for delay, p in enumerate(probs):
            cumulative += p
            if u < cumulative:
                return delay
        return len(probs) - 1


class SimulatedDelayReplicator(BucketReplicator):
    """Wraps a synchronous replicator and applies each bucket's result a
    sampled number of steps late, to study the effect of stale updates
    independently of the network.

    The inner replicator exchanges every bucket synchronously, so its result is
    in the gradient buffer when it returns. For a delay d > 0 the result is
    moved into a queue and the buffer zeroed; results due at this step (from
    d steps ago) are then added, so the buffer holds the sum of whatever
    "arrives" this step, as with a real asynchronous replicator. No result is
    dropped. The queue (at most max_delay dense buffers per bucket) is not
    checkpointed, so results in it are lost on resume.
    """

    def __init__(self, inner: BucketReplicator, distribution: DelayDistribution):
        self.inner = inner
        self.distribution = distribution
        self.max_delay = distribution.max_delay

    def init(
        self,
        process_group: dist.ProcessGroup,
        bucket_sizes: Dict[int, int],
        dtype: torch.dtype,
        device: torch.device,
        lr_provider: Callable[[], float],
    ) -> None:
        self.inner.init(process_group, bucket_sizes, dtype, device, lr_provider)
        self._steps: Dict[int, int] = {bucket_id: 0 for bucket_id in bucket_sizes}
        # bucket_id -> {step at which to apply: summed results due then}
        self._queue: Dict[int, Dict[int, torch.Tensor]] = {b: {} for b in bucket_sizes}
        self._stats = self._empty_stats()

    def _empty_stats(self) -> Dict[str, int]:
        return {"fresh": 0, **{f"late_{k}": 0 for k in range(1, self.max_delay + 1)},
                "dropped": 0}

    def pop_stats(self) -> Dict[str, int]:
        stats, self._stats = self._stats, self._empty_stats()
        return stats

    def pre_step(self) -> None:
        self.inner.pre_step()

    def post_step(self) -> None:
        self.inner.post_step()

    def wait_pending(self, bucket_id: int) -> bool:
        return False

    def finalize_step(self, bucket_ids, get_buffer_fn, deadline_s) -> None:
        # The inner replicator is synchronous; everything happened in
        # replicate_bucket_group.
        pass

    def state_dict(self) -> Dict[str, object]:
        return {"inner": self.inner.state_dict(), "steps": dict(self._steps)}

    def load_state_dict(self, state_dict: Dict[str, object]) -> None:
        self.inner.load_state_dict(state_dict["inner"])
        self._steps = dict(state_dict["steps"])

    def replicate_bucket_group(
        self,
        bucket_group: List[int],
        get_buffer_fn: Callable[[int], torch.Tensor],
        stream: torch.cuda.Stream,
    ) -> Optional[torch.cuda.Event]:
        self.inner.replicate_bucket_group(bucket_group, get_buffer_fn, stream)
        with torch.cuda.stream(stream):
            for bucket_id in bucket_group:
                grad = get_buffer_fn(bucket_id)
                if grad.numel() == 0:
                    continue
                step = self._steps[bucket_id]
                self._steps[bucket_id] = step + 1
                delay = self.distribution.sample(bucket_id, step)
                queue = self._queue[bucket_id]
                if delay > 0:
                    due_step = step + delay
                    if due_step in queue:
                        queue[due_step].add_(grad)
                    else:
                        queue[due_step] = grad.clone()
                    grad.zero_()
                self._count_result(bucket_id, "fresh" if delay == 0 else f"late_{delay}")
                due = queue.pop(step, None)
                if due is not None:
                    grad.add_(due)
            return stream.record_event()
