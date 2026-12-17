# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import time
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from .base import BucketReplicator, DeltaBufferManager
from .compression_utils import DCTBufferCompress, DCTBufferTransform

__all__ = ["DeMoBucketReplicator"]


class DeMoBucketReplicator(BucketReplicator):
    """DeMo (Decoupled Momentum) replication with DCT compression.

    For each bucket, maintains a delta buffer:
        delta = decay * delta + lr * grad
    Then DCT-encodes the delta, selects top-k coefficients per chunk,
    and asynchronously all_gathers sparse indices/values across nodes.

    On the next step, the gathered sparse data from all nodes is decoded
    to produce the replicated gradient. This introduces a one-step delay.
    With ``synchronous=True`` the all_gather is waited on and the result is
    used in the same step, as in the reference DeToNATION implementation.
    """

    def __init__(
        self,
        compression_decay: float = 0.999,
        compression_topk: int = 32,
        compression_chunk: int = 64,
        synchronous: bool = False,
    ):
        if compression_topk <= 0:
            raise ValueError("compression_topk must be positive")
        if compression_chunk <= 0:
            raise ValueError("compression_chunk must be positive")
        if compression_decay < 0:
            raise ValueError("Negative compression_decay is not supported")
        if compression_decay >= 1:
            raise ValueError("compression_decay >= 1.0 is not supported")

        self.compression_decay = compression_decay
        self.compression_topk = compression_topk
        self.compression_chunk = compression_chunk
        self.synchronous = synchronous

    def init(
        self,
        process_group: dist.ProcessGroup,
        bucket_sizes: Dict[int, int],
        dtype: torch.dtype,
        device: torch.device,
        lr_provider: Callable[[], float],
    ) -> None:
        self._process_group = process_group
        self._world_size = dist.get_world_size(process_group)
        self._lr_provider = lr_provider
        self._device = device
        self._dtype = dtype

        # Delta buffers
        self._delta_manager = DeltaBufferManager(bucket_sizes, dtype, device)

        # DCT transform (one set of basis matrices per unique chunk size)
        self._transform = DCTBufferTransform(
            buffer_sizes=bucket_sizes,
            compression_chunk=self.compression_chunk,
            dtype=dtype,
            device=device,
        )

        # Pending async operations: bucket_id -> (idx_handle, val_handle,
        # idx_gather_bufs, val_gather_bufs, result_buffer, bucket_id_for_numel)
        self._pending: Dict[
            int, Tuple[dist.Work, dist.Work, list, list, torch.Tensor, int]
        ] = {}
        self._stats = {"fresh": 0, "late_1": 0, "dropped": 0}

    def pre_step(self) -> None:
        pass

    def post_step(self) -> None:
        pass

    def wait_pending(self, bucket_id: int) -> bool:
        if bucket_id not in self._pending:
            return False
        self._decode_pending(bucket_id)
        return True

    def pop_stats(self) -> Dict[str, int]:
        stats, self._stats = self._stats, {"fresh": 0, "late_1": 0, "dropped": 0}
        return stats

    def _decode_pending(self, bucket_id: int, target: Optional[torch.Tensor] = None) -> None:
        """Decode a completed gather and add it to `target` (defaults to the
        gradient buffer that was current when the gather was posted; pass the
        current buffer explicitly, as bucket storage may have been reallocated
        since)."""
        idx_handle, val_handle, idx_bufs, val_bufs, result_buf, numel = self._pending.pop(
            bucket_id
        )
        idx_handle.wait()
        val_handle.wait()
        idx_long = [b.to(torch.int64) for b in idx_bufs]
        averaged = DCTBufferCompress.batch_decompress(
            idx_long, val_bufs, numel, self._device, self._dtype
        )
        if target is None:
            target = result_buf
        target.add_(self._transform.decode(bucket_id, averaged))

    def finalize_step(
        self,
        bucket_ids: List[int],
        get_buffer_fn: Callable[[int], torch.Tensor],
        deadline_s: float,
    ) -> None:
        """Decode this step's gathers and add them to the gradient if they
        complete in time, making the replicator synchronous whenever the
        network keeps up. A result that misses the deadline is added at the
        next step instead, so every transmitted update is applied once."""
        if self.synchronous or self._world_size <= 1:
            return
        # Cutoff: when the step's gradients exist on the GPU, which the CPU
        # usually reaches early. The replication collectives run on their own
        # streams, so this does not wait for them.
        torch.cuda.current_stream().synchronize()
        end = time.monotonic() + deadline_s
        remaining = [b for b in bucket_ids if b in self._pending]
        while remaining:
            still_pending = []
            for bucket_id in remaining:
                idx_handle, val_handle = self._pending[bucket_id][:2]
                if idx_handle.is_completed() and val_handle.is_completed():
                    self._decode_pending(bucket_id, get_buffer_fn(bucket_id))
                    self._count_result(bucket_id, "fresh")
                else:
                    still_pending.append(bucket_id)
            remaining = still_pending
            if remaining and time.monotonic() >= end:
                break

    def replicate_bucket_group(
        self,
        bucket_group: List[int],
        get_buffer_fn: Callable[[int], torch.Tensor],
        stream: torch.cuda.Stream,
    ) -> Optional[torch.cuda.Event]:
        if self._world_size <= 1:
            # Single node: just use the delta directly
            event = None
            with torch.cuda.stream(stream):
                for bucket_id in bucket_group:
                    grad = get_buffer_fn(bucket_id)
                    delta = self._delta_manager.update_delta(
                        bucket_id, grad, self._lr_provider(), self.compression_decay
                    )
                    grad.copy_(delta)
                    delta.zero_()
            return event

        event = None
        with torch.cuda.stream(stream):
            for bucket_id in bucket_group:
                grad = get_buffer_fn(bucket_id)
                lr = self._lr_provider()

                # Update delta
                delta = self._delta_manager.update_delta(
                    bucket_id, grad, lr, self.compression_decay
                )

                if not self.synchronous:
                    # The gradient buffer becomes the sum of the results that
                    # arrive: a late one from the previous step now, and this
                    # step's own if finalize_step sees it complete in time.
                    grad.zero_()
                    if bucket_id in self._pending:
                        self._decode_pending(bucket_id, grad)
                        self._count_result(bucket_id, "late_1")

                # DCT encode the delta
                encoded = self._transform.encode(bucket_id, delta)

                # Top-k compress (per-chunk)
                sparse_idx, sparse_val = DCTBufferCompress.compress(
                    encoded, self.compression_topk,
                    chunk_size=self._transform.chunk_sizes[bucket_id],
                )
                sparse_idx = sparse_idx.to(torch.int32)

                # Estimate transmitted gradient and subtract from delta
                decompressed = DCTBufferCompress.decompress(
                    sparse_idx, sparse_val, encoded.numel(),
                    self._device, self._dtype,
                )
                transmit_grad = self._transform.decode(bucket_id, decompressed)
                delta.sub_(transmit_grad)

                # Post async all_gather for indices and values
                numel = encoded.numel()
                idx_gather_buf = [
                    torch.zeros_like(sparse_idx) for _ in range(self._world_size)
                ]
                val_gather_buf = [
                    torch.zeros_like(sparse_val) for _ in range(self._world_size)
                ]

                if self.synchronous:
                    # Gather, average and decode this step's sparse data now.
                    dist.all_gather(idx_gather_buf, sparse_idx, group=self._process_group)
                    dist.all_gather(val_gather_buf, sparse_val, group=self._process_group)
                    averaged = DCTBufferCompress.batch_decompress(
                        [b.to(torch.int64) for b in idx_gather_buf], val_gather_buf,
                        numel, self._device, self._dtype,
                    )
                    grad.copy_(self._transform.decode(bucket_id, averaged))
                    if self.record_local:
                        # Each coefficient is averaged over the nodes that
                        # selected it, so this node's share of a coefficient
                        # is its value divided by that count.
                        count = torch.zeros_like(decompressed)
                        for idx in idx_gather_buf:
                            count.scatter_add_(0, idx.to(torch.int64),
                                               torch.ones_like(sparse_val, dtype=count.dtype))
                        local_coeffs = decompressed / count.clamp(min=1)
                        self._store_local(bucket_id, self._transform.decode(bucket_id, local_coeffs))
                    continue
                idx_handle = dist.all_gather(
                    idx_gather_buf, sparse_idx,
                    group=self._process_group, async_op=True,
                )
                val_handle = dist.all_gather(
                    val_gather_buf, sparse_val,
                    group=self._process_group, async_op=True,
                )

                # Resolved by finalize_step if it completes within this step,
                # otherwise at the next step.
                self._pending[bucket_id] = (
                    idx_handle, val_handle,
                    idx_gather_buf, val_gather_buf,
                    grad,  # reuse grad buffer for result
                    numel,
                )

            event = stream.record_event()

        return event
