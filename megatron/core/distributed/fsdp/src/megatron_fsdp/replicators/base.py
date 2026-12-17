# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional

import torch
import torch.distributed as dist


class DeltaBufferManager:
    """Manages per-bucket delta tensors for compression-based replicators.

    Delta buffers match the sharded gradient buffer layout: one tensor per bucket,
    same dtype and device as the corresponding gradient buffer.
    """

    def __init__(
        self,
        bucket_sizes: Dict[int, int],
        dtype: torch.dtype,
        device: torch.device,
    ):
        """
        Args:
            bucket_sizes: Mapping from bucket_id to the number of elements in the
                sharded gradient buffer for that bucket.
            dtype: Data type for delta buffers.
            device: Device for delta buffers.
        """
        self.deltas: Dict[int, torch.Tensor] = {}
        for bucket_id, numel in bucket_sizes.items():
            self.deltas[bucket_id] = torch.zeros(numel, dtype=dtype, device=device)

    def update_delta(
        self,
        bucket_id: int,
        grad: torch.Tensor,
        lr: float,
        decay: float,
    ) -> torch.Tensor:
        """Update and return the delta for a bucket.

        Computes: delta = decay * delta + lr * grad

        Args:
            bucket_id: Bucket identifier.
            grad: Sharded gradient tensor (must be 1-D contiguous).
            lr: Current learning rate.
            decay: Delta decay factor.

        Returns:
            The updated delta tensor.
        """
        delta = self.deltas[bucket_id]
        if decay != 1.0:
            delta.mul_(decay)
        delta.add_(grad, alpha=lr)
        return delta

    def get_delta(self, bucket_id: int) -> torch.Tensor:
        """Return the delta tensor for a bucket."""
        return self.deltas[bucket_id]

    def zero_delta(self, bucket_id: int) -> None:
        """Zero out the delta for a bucket."""
        self.deltas[bucket_id].zero_()

    def state_dict(self) -> Dict[int, torch.Tensor]:
        """This rank's delta buffers, by bucket."""
        return dict(self.deltas)

    def load_state_dict(self, state_dict: Dict[int, torch.Tensor]) -> None:
        """Restore delta buffers saved by state_dict() with the same bucket layout."""
        if state_dict.keys() != self.deltas.keys():
            raise ValueError("delta buffers were saved with a different bucket layout")
        for bucket_id, delta in state_dict.items():
            self.deltas[bucket_id].copy_(delta)


class BucketReplicator(ABC):
    """Abstract base class for bucket-level gradient replicators.

    A BucketReplicator replaces the standard DP-Outer (inter-node) communication
    in Megatron-LM's GradRed
    ucePipeline with a custom strategy that may include
    compression, delta accumulation, and asynchronous communication.

    The replicator operates on bucket groups (lists of bucket IDs) and receives
    gradient data via a callable (get_buffer_fn) rather than directly holding
    references to gradient buffers. This decouples the replicator from the
    buffer management internals.
    """

    @abstractmethod
    def init(
        self,
        process_group: dist.ProcessGroup,
        bucket_sizes: Dict[int, int],
        dtype: torch.dtype,
        device: torch.device,
        lr_provider: Callable[[], float],
    ) -> None:
        """Initialize the replicator.

        Called once after construction, once the buffer layout is known.

        Args:
            process_group: The process group for inter-node communication
                (either HSDP outer group or standalone replication group).
            bucket_sizes: Mapping from bucket_id to number of elements in the
                sharded gradient buffer for that bucket.
            dtype: Data type for internal buffers (delta, communication).
            device: Device for internal buffers.
            lr_provider: Callable that returns the current learning rate.
        """
        pass

    # Set by SimulatedDelayReplicator: the synchronous path then records this
    # node's own share of each bucket's result, for pop_local_contribution().
    record_local = False

    def _store_local(self, bucket_id: int, local: torch.Tensor) -> None:
        if not hasattr(self, "_local"):
            self._local: Dict[int, torch.Tensor] = {}
        self._local[bucket_id] = local

    def pop_local_contribution(self, bucket_id: int) -> Optional[torch.Tensor]:
        """This node's own share of the bucket's last synchronous result (the
        result minus what came from the other nodes), if record_local is set.
        None if nothing was recorded, e.g. on a single node."""
        return getattr(self, "_local", {}).pop(bucket_id, None)

    def pre_step(self) -> None:
        """Called at the beginning of each training step, before gradient reduction."""
        pass

    def pop_stats(self) -> Dict[str, int]:
        """Counts of replication results since the last call, by delay: "fresh"
        (applied in the step they were sent), "late_k" (applied k steps later)
        and "dropped" (arrived too late to apply). Empty for replicators that
        apply every result immediately."""
        return {}

    def _count_result(self, bucket_id: int, kind: str) -> None:
        """Count a replication result of a bucket for pop_stats() and bucket_stats()."""
        self._stats[kind] += 1
        if not hasattr(self, "_bucket_stats"):
            self._bucket_stats: Dict[int, Dict[str, int]] = {}
        per_bucket = self._bucket_stats.setdefault(bucket_id, {})
        per_bucket[kind] = per_bucket.get(kind, 0) + 1

    def bucket_stats(self) -> Dict[int, Dict[str, int]]:
        """The pop_stats() counts per bucket, accumulated since init."""
        return getattr(self, "_bucket_stats", {})

    def finalize_step(
        self,
        bucket_ids: List[int],
        get_buffer_fn: Callable[[int], torch.Tensor],
        deadline_s: float,
    ) -> None:
        """Apply the replication results of this step that have arrived by the
        time the optimizer needs the gradients.

        Called once per step after all bucket groups have replicated and right
        before the optimizer runs, with the current stream ordered after the
        step's gradient computation. An asynchronous replicator should wait for
        the current stream (the CPU usually runs ahead of the GPU, and the
        cutoff is when the gradients exist, not when the CPU gets here), then
        apply every result that has completed, polling for up to
        ``deadline_s`` more seconds for the rest (0: check once, no waiting).
        Anything still in flight is left for the delayed-application path.
        Default is a no-op, which is correct for synchronous and stateless
        replicators.
        """
        pass

    def post_step(self) -> None:
        """Called after optimizer.step() completes."""
        pass

    def state_dict(self) -> Dict[str, object]:
        """This rank's replicator state for resuming training: the delta buffers
        of compression-based replicators. Results still in flight are not
        included, so they are lost on resume. Call between training steps."""
        delta_manager = getattr(self, "_delta_manager", None)
        return {"deltas": delta_manager.state_dict()} if delta_manager is not None else {}

    def load_state_dict(self, state_dict: Dict[str, object]) -> None:
        """Restore state saved by state_dict() on the same rank, after init()."""
        delta_manager = getattr(self, "_delta_manager", None)
        if ("deltas" in state_dict) != (delta_manager is not None):
            raise ValueError("replicator state was saved by a different replicator type")
        if delta_manager is not None:
            delta_manager.load_state_dict(state_dict["deltas"])

    @abstractmethod
    def replicate_bucket_group(
        self,
        bucket_group: List[int],
        get_buffer_fn: Callable[[int], torch.Tensor],
        stream: torch.cuda.Stream,
    ) -> Optional[torch.cuda.Event]:
        """Replicate gradients across the inter-node group for a bucket group.

        This is called from the DP-Outer phase of
        GradReducePipeline._bucket_group_gradient_reduce(). The replicator
        should handle inter-node gradient exchange, possibly with compression.

        For async replicators: resolve pending results from the previous step
        first, then post new async communications. Return a CUDA event that
        will be used to synchronize the pipeline. On the first step when no
        result is available yet, the gradient buffer should be zero-filled
        (the caller handles this).

        Args:
            bucket_group: List of bucket IDs being reduced together.
            get_buffer_fn: Callable that returns the sharded gradient tensor
                for a given bucket_id. The returned tensor is 1-D.
            stream: CUDA stream to use for communication operations.

        Returns:
            Optional CUDA event to wait on for completion, or None if the
            operation is synchronous or the caller should use its own event.
        """
        pass

    @abstractmethod
    def wait_pending(self, bucket_id: int) -> bool:
        """Wait for any pending async replication result for the given bucket.

        Called at the start of replicate_bucket_group() to resolve results
        from the previous step before posting new communications.

        Args:
            bucket_id: The bucket to check for pending results.

        Returns:
            True if a replicated gradient was applied to the buffer.
        """
        pass
