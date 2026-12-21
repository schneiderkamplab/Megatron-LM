# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Adaptive replication: each node's contribution is weighted by its quality and
latency, with the weights adapted online.

Synchronous demo and random replicators, extended with

- per-node weights w_s = N * softmax(a)_s (uniform: w_s = 1, today's average),
  either per receiver (all_gather: every node weights every other node itself;
  by default its own contribution keeps weight 1 and the other N - 1 nodes
  share N - 1) or shared (all_reduce: each node scales its own contribution,
  and all nodes hold the same weights);
- a probe: every node also sends its raw gradient on a small fixed set of
  elements, from which the weight updates are computed;
- simulated per-node latency: a contribution from node s to node r != s
  arrives max(d_r, d_s) steps late; a node's own share is never late. With
  all_reduce the whole remote part is late by the largest delay, because the
  collective waits for the slowest node.

Configured by a spec string (see AdaptiveSpec).
"""

import math
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from .compression_utils import DCTBufferCompress
from .demo import DeMoBucketReplicator
from .random import _TAG_NUMEL, RandomBucketReplicator

__all__ = ["AdaptiveSpec", "NodeWeighting", "AdaptiveDeMoReplicator", "AdaptiveRandomReplicator"]

WEIGHTINGS = ("uniform", "oracle", "rule", "learned")


class AdaptiveSpec:
    """Parsed adaptive-replication spec: comma-separated key=value pairs.

    - weights: uniform | oracle | rule | learned (default uniform)
    - comm: all_reduce | all_gather (random only; demo always gathers)
    - delays: per-node link delays in steps, colon-separated (e.g. 0:0:3:0)
    - bad: nodes the oracle gives weight 0, colon-separated (e.g. 2:3)
    - probe: fraction of each bucket in the probe set (default 0.001)
    - eta, decay: learned: logit step size and decay towards 0
    - temp, ema, gamma: rule: temperature, EMA factor of the agreement, and the
      factor per step of delay (all_gather only)
    - norm: zscore (default) | none. zscore standardizes each step's cosines
      across the compared nodes (minus their mean, divided by their standard
      deviation), so the weights depend on how the nodes compare, not on how
      large the cosines are; none uses the raw cosines (stage 1 of 2026-12-18).
    - self: fixed (default) | free. Per-receiver weights only: fixed gives a
      node's own contribution weight 1 and spreads N - 1 over the other nodes,
      which are compared only with each other; free normalizes over all N
      (stage 1). Shared weights (all_reduce) always normalize over all N.

    Defaults of eta, temp and ema depend on norm: zscore 0.01, 0.5, 0.99;
    none 0.05, 0.1, 0.9 (stage 1).
    """

    def __init__(self, spec: str):
        self.spec = spec
        self.weights = "uniform"
        self.comm: Optional[str] = None
        self.delays: List[int] = []
        self.bad: List[int] = []
        self.probe = 0.001
        self.norm, self.self_weight = "zscore", "fixed"
        self.eta: Optional[float] = None
        self.temp: Optional[float] = None
        self.ema: Optional[float] = None
        self.decay, self.gamma = 0.001, 0.5
        for item in filter(None, spec.split(",")):
            key, sep, value = item.partition("=")
            if not sep:
                raise ValueError(f"expected key=value in adaptive spec {spec!r}, got {item!r}")
            if key == "weights":
                if value not in WEIGHTINGS:
                    raise ValueError(f"weights must be one of {WEIGHTINGS}, not {value!r}")
                self.weights = value
            elif key == "comm":
                if value not in ("all_reduce", "all_gather"):
                    raise ValueError(f"comm must be all_reduce or all_gather, not {value!r}")
                self.comm = value
            elif key in ("delays", "bad"):
                setattr(self, key, [int(x) for x in value.split(":") if x != ""])
            elif key in ("probe", "eta", "decay", "temp", "ema", "gamma"):
                setattr(self, key, float(value))
            elif key == "norm":
                if value not in ("zscore", "none"):
                    raise ValueError(f"norm must be zscore or none, not {value!r}")
                self.norm = value
            elif key == "self":
                if value not in ("fixed", "free"):
                    raise ValueError(f"self must be fixed or free, not {value!r}")
                self.self_weight = value
            else:
                raise ValueError(f"unknown key {key!r} in adaptive spec {spec!r}")
        defaults = (0.01, 0.5, 0.99) if self.norm == "zscore" else (0.05, 0.1, 0.9)
        for key, default in zip(("eta", "temp", "ema"), defaults):
            if getattr(self, key) is None:
                setattr(self, key, default)
        if self.weights == "oracle" and not self.bad:
            raise ValueError("weights=oracle needs bad=<nodes>")
        if any(d < 0 for d in self.delays):
            raise ValueError(f"negative delay in adaptive spec {spec!r}")

    def link_delay(self, receiver: int, sender: int) -> int:
        """Steps a contribution from sender takes to reach receiver."""
        if receiver == sender or not self.delays:
            return 0
        return max(self._delay(receiver), self._delay(sender))

    def _delay(self, node: int) -> int:
        return self.delays[node] if node < len(self.delays) else 0

    def max_delay(self, num_nodes: int) -> int:
        return max((self._delay(n) for n in range(num_nodes)), default=0)


class NodeWeighting:
    """Per-node weights and their updates.

    Signals are cosines on the probe, accumulated over all buckets of a step as
    (dot product, squared norm, squared norm), so there is one cosine per node
    and step:

    - rule: agreement of node s's probe with the sum of the other nodes'
      probes that arrive in the same step; logits a_s = EMA(agreement) / temp,
      plus delay * log(gamma) with per-receiver weights.
    - learned: cosine between node s's probe applied at step t and the other
      nodes' probes applied at step t+1, an estimate of the hypergradient of the
      next step's loss with respect to w_s (straight-through through the sign
      step); a_s <- (1 - decay) * a_s + eta * cosine.

    With norm=zscore the cosines of a step are standardized across the
    compared nodes before they enter the update (see AdaptiveSpec).

    With shared weights (all_reduce) a node only has the signal for its own
    slot; step() sums the signals over the replication group so that every
    node runs the same update.
    """

    def __init__(self, spec: AdaptiveSpec, num_nodes: int, node: int, shared: bool,
                 device: torch.device, process_group: Optional[dist.ProcessGroup]):
        self.spec = spec
        self.num_nodes = num_nodes
        self.node = node
        self.shared = shared
        self.process_group = process_group
        self.logits = torch.zeros(num_nodes, dtype=torch.float32, device=device)
        if spec.weights == "oracle":
            bad = [b for b in spec.bad if b < num_nodes]
            if len(bad) >= num_nodes:
                raise ValueError("the oracle needs at least one good node")
            self.logits[bad] = -1e4
        self._ema = torch.zeros(num_nodes, dtype=torch.float32, device=device)
        self._have_ema = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        # Rows: rule (dot, |a|^2, |b|^2), learned (dot, |a|^2, |b|^2); columns: nodes.
        self._signals = torch.zeros(6, num_nodes, dtype=torch.float32, device=device)
        self._last_cos = torch.zeros(2, num_nodes, dtype=torch.float32, device=device)
        # Signals skipped because they were not finite (cumulative).
        self._nonfinite = torch.zeros((), dtype=torch.int64, device=device)
        # Nodes whose weights are learned: all, or all but this node when its own
        # weight is fixed.
        self.fixed_self = (not shared and spec.self_weight == "fixed" and num_nodes > 1)
        self._compared = torch.ones(num_nodes, dtype=torch.bool, device=device)
        if self.fixed_self:
            self._compared[node] = False
        self._update_weights()

    def _update_weights(self) -> None:
        logits = self.logits
        if self.spec.weights == "rule" and not self.shared and self.spec.gamma > 0:
            delays = torch.tensor([self.spec.link_delay(self.node, s)
                                   for s in range(self.num_nodes)],
                                  dtype=torch.float32, device=logits.device)
            logits = logits + delays * math.log(self.spec.gamma)
        if not self.fixed_self:
            self.weights = self.num_nodes * torch.softmax(logits, dim=0)
            return
        # Own contribution at weight 1; the other N - 1 share N - 1.
        others = logits.masked_fill(~self._compared, float("-inf"))
        weights = (self.num_nodes - 1) * torch.softmax(others, dim=0)
        weights[self.node] = 1.0
        self.weights = weights

    def _standardize(self, cos: torch.Tensor, have: torch.Tensor) -> torch.Tensor:
        """Cosines minus their mean, divided by their standard deviation, over the
        compared nodes that have a signal this step; 0 elsewhere, and 0
        everywhere if fewer than two nodes can be compared."""
        valid = have & self._compared
        count = valid.sum()
        mean = torch.where(valid, cos, 0).sum() / count.clamp(min=1)
        var = torch.where(valid, (cos - mean) ** 2, 0).sum() / count.clamp(min=1)
        z = (cos - mean) / var.sqrt().clamp(min=1e-12)
        return torch.where(valid & (count >= 2) & (var > 0), z, torch.zeros_like(z))

    def add(self, kind: int, node: int, a: torch.Tensor, b: torch.Tensor) -> None:
        """Accumulate a cosine term: kind 0 = rule, 1 = learned."""
        row = 3 * kind
        a, b = a.float(), b.float()
        self._signals[row, node] += torch.dot(a, b)
        self._signals[row + 1, node] += torch.dot(a, a)
        self._signals[row + 2, node] += torch.dot(b, b)

    def step(self) -> None:
        """Turn the step's accumulated signals into new weights."""
        signals = self._signals
        if self.shared and self.process_group is not None and self.num_nodes > 1:
            dist.all_reduce(signals, op=dist.ReduceOp.SUM, group=self.process_group)
        have = signals[[1, 4]] > 0
        cos = signals[[0, 3]] / (signals[[1, 4]] * signals[[2, 5]]).sqrt().clamp(min=1e-30)
        # A single inf in a probe (which the sign step itself tolerates) makes the
        # cosine NaN, and NaN logits would poison every weight: skip such signals.
        finite = torch.isfinite(cos)
        self._nonfinite += (have & ~finite).sum()
        have = have & finite
        cos = torch.where(have, cos, torch.zeros_like(cos))
        self._last_cos = torch.where(have, cos, self._last_cos)
        if self.spec.norm == "zscore":
            # Whether a node agrees better or worse than the others, not by how much.
            signal = torch.stack([self._standardize(cos[0], have[0]),
                                  self._standardize(cos[1], have[1])])
        else:
            signal = cos
        w = self.spec.weights
        if w == "rule":
            beta = self.spec.ema
            blended = beta * self._ema + (1 - beta) * signal[0]
            if self.spec.norm == "zscore":
                # Start from 0 (all nodes equal) rather than from the first,
                # noisy step: with beta = 0.99 that step would linger for ~100 steps.
                new_ema = blended
            else:
                new_ema = torch.where(self._have_ema, blended, signal[0])
            self._ema = torch.where(have[0], new_ema, self._ema)
            self._have_ema |= have[0]
            self.logits = self._ema / self.spec.temp
        elif w == "learned":
            step = torch.where(have[1], signal[1], torch.zeros_like(signal[1]))
            self.logits = (1 - self.spec.decay) * self.logits + self.spec.eta * step
        self._signals = torch.zeros_like(signals)
        self._update_weights()

    def log(self) -> Dict[str, float]:
        """Current weights and last signals (host sync; call at log steps only)."""
        w, cos = self.weights.tolist(), self._last_cos.tolist()
        out = {"adapt/nonfinite": int(self._nonfinite.item())}
        for s in range(self.num_nodes):
            out[f"adapt/w_{s}"] = w[s]
            out[f"adapt/agree_{s}"] = cos[0][s]
            out[f"adapt/hyper_{s}"] = cos[1][s]
        return out

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {"logits": self.logits, "ema": self._ema, "have_ema": self._have_ema}

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self.logits = state["logits"].to(self.logits.device)
        self._ema = state["ema"].to(self._ema.device)
        self._have_ema = state["have_ema"].to(self._have_ema.device)
        self._update_weights()


def _probe_indices(numel: int, fraction: float, seed: int, bucket_id: int,
                   device: torch.device) -> torch.Tensor:
    """A fixed set of about fraction * numel elements, the same on every node."""
    gen = torch.Generator(device=device)
    gen.manual_seed((seed * 7_919 + bucket_id) * 104_729 % (2**63))
    count = max(1, int(fraction * numel))
    return torch.randperm(numel, generator=gen, device=device)[:count].sort().values


class _AdaptiveMixin:
    """Shared state of the adaptive replicators: node identity, weighting,
    probes, arrival queues and the learned-signal memory."""

    def _adaptive_init(self, spec: AdaptiveSpec, process_group, bucket_sizes, device,
                       seed: int, shared: bool) -> None:
        self.spec = spec
        self._num_nodes = dist.get_world_size(process_group)
        self._node = dist.get_rank(process_group)
        self._weighting = NodeWeighting(spec, self._num_nodes, self._node, shared, device,
                                        process_group)
        self._probes = {b: _probe_indices(n, spec.probe, seed, b, device)
                        for b, n in bucket_sizes.items() if n > 0}
        # bucket -> {arrival step: [arrival, ...]}; the arrival format is per class.
        self._arrivals: Dict[int, Dict[int, list]] = {b: {} for b in bucket_sizes}
        # bucket -> {node: probe applied from that node in the previous step}
        self._prev_probes: Dict[int, Dict[int, torch.Tensor]] = {b: {} for b in bucket_sizes}
        self._stream: Optional[torch.cuda.Stream] = None

    def _signals(self, bucket_id: int, probes: Dict[int, torch.Tensor],
                 own_slot_only: bool) -> None:
        """Accumulate rule and learned signals from the probes applied this step,
        by node (for shared weights, the leave-one-out sums are computed from the
        total, which must be under key -1)."""
        w = self._weighting
        total = probes.pop(-1, None)
        if total is None:
            total = sum(probes.values())
        nodes = [self._node] if own_slot_only else list(probes)
        for s in nodes:
            if s not in probes:
                continue
            others = total - probes[s]
            w.add(0, s, probes[s], others)
            prev = self._prev_probes[bucket_id].get(s)
            if prev is not None:
                w.add(1, s, prev, others)
        self._prev_probes[bucket_id] = probes

    def finalize_step(self, bucket_ids, get_buffer_fn, deadline_s) -> None:
        # Ordered after this step's replication work on the replication stream.
        stream = self._stream or torch.cuda.current_stream()
        with torch.cuda.stream(stream):
            self._weighting.step()

    def wait_pending(self, bucket_id: int) -> bool:
        return False

    def adaptive_log(self) -> Dict[str, float]:
        # The weights are updated on the replication stream.
        if self._stream is not None:
            torch.cuda.current_stream().wait_stream(self._stream)
        return self._weighting.log()

    def _adaptive_state(self) -> Dict[str, object]:
        return {"weighting": self._weighting.state_dict()}

    def _load_adaptive_state(self, state: Dict[str, object]) -> None:
        if "weighting" in state:
            self._weighting.load_state_dict(state["weighting"])


class AdaptiveRandomReplicator(_AdaptiveMixin, RandomBucketReplicator):
    """Synchronous random replication with adaptive node weights.

    comm=all_reduce: node s sends w_s * values (shared weights) plus its raw
    probe; the average gives sum_s w_s v_s / N. comm=all_gather: raw values and
    probes are gathered and each node weights them itself. Indices come from the
    shared selection, so only values travel either way.
    """

    def __init__(self, compression_decay: float = 0.999, compression_rate: float = 0.1,
                 seed: int = 42, spec: Optional[AdaptiveSpec] = None):
        self.spec = spec or AdaptiveSpec("")
        self.comm = self.spec.comm or "all_reduce"
        # max_delay sizes the ring of recent index selections, which late
        # contributions are placed with.
        super().__init__(compression_decay=compression_decay, compression_rate=compression_rate,
                         seed=seed, max_delay=max(self.spec.delays, default=0))

    def init(self, process_group, bucket_sizes, dtype, device, lr_provider) -> None:
        super().init(process_group, bucket_sizes, dtype, device, lr_provider)
        self._adaptive_init(self.spec, process_group, bucket_sizes, device, self.seed,
                            shared=self.comm == "all_reduce")

    def state_dict(self) -> Dict[str, object]:
        return {**super().state_dict(), **self._adaptive_state()}

    def load_state_dict(self, state_dict: Dict[str, object]) -> None:
        self._load_adaptive_state(state_dict)
        super().load_state_dict({k: v for k, v in state_dict.items() if k != "weighting"})

    def replicate_bucket_group(
        self,
        bucket_group: List[int],
        get_buffer_fn: Callable[[int], torch.Tensor],
        stream: torch.cuda.Stream,
    ) -> Optional[torch.cuda.Event]:
        self._stream = stream
        n, me = self._num_nodes, self._node
        with torch.cuda.stream(stream):
            weights = self._weighting.weights
            for bucket_id in bucket_group:
                grad = get_buffer_fn(bucket_id)
                if grad.numel() == 0:
                    continue
                step = self._steps[bucket_id]
                self._steps[bucket_id] = step + 1
                probe_idx = self._probes[bucket_id]
                probe = grad.index_select(0, probe_idx).to(torch.float32)

                delta = self._delta_manager.update_delta(
                    bucket_id, grad, self._lr_provider(), self.compression_decay
                )
                indices, num_valid = self._select_indices(bucket_id, step, delta.numel())
                recent = self._recent_indices[bucket_id]
                recent[step] = indices
                while len(recent) > self.max_delay + 1:
                    recent.popitem(last=False)
                indices = indices.long()
                values = delta.index_select(0, indices).to(torch.float32)
                values[num_valid:] = 0
                delta.index_fill_(0, indices, 0)
                k = values.numel()
                arrivals = self._arrivals[bucket_id]

                if self.comm == "all_reduce":
                    payload = torch.cat([values * weights[me], probe, self._encode_tag(step)])
                    dist.all_reduce(payload, op=dist.ReduceOp.AVG, group=self._process_group)
                    tag_ok = (payload[-_TAG_NUMEL:] == self._encode_tag(step)).all()
                    result = torch.where(tag_ok, payload[:k], torch.zeros_like(payload[:k]))
                    probe_total = payload[k:k + probe.numel()] * n
                    delay = self.spec.max_delay(n) if n > 1 else 0
                    grad.zero_()
                    self._count_result(bucket_id, "fresh" if delay == 0 else f"late_{delay}")
                    if delay == 0:
                        # Apply the result as it is, rather than as own + (result - own),
                        # whose rounding can flip signs where the shares nearly cancel.
                        grad.index_add_(0, indices, result.to(grad.dtype))
                        self._signals(bucket_id, {me: probe, -1: probe_total},
                                      own_slot_only=True)
                        continue
                    own = values * (weights[me] / n)
                    arrivals.setdefault(step + delay, []).append(
                        (step, result - own, probe_total, probe))
                    grad.index_add_(0, indices, own.to(grad.dtype))
                    for sent, rem, total, own_probe in arrivals.pop(step, []):
                        grad.index_add_(0, recent[sent].long(), rem.to(grad.dtype))
                        self._signals(bucket_id, {me: own_probe, -1: total},
                                      own_slot_only=True)
                    continue

                # all_gather: raw values and probes from every node.
                send = torch.cat([values, probe])
                gathered = [torch.empty_like(send) for _ in range(n)]
                dist.all_gather(gathered, send, group=self._process_group)
                for s in range(n):
                    delay = self.spec.link_delay(me, s)
                    arrivals.setdefault(step + delay, []).append(
                        (s, step, gathered[s][:k], gathered[s][k:]))
                    if s != me:
                        self._count_result(bucket_id,
                                           "fresh" if delay == 0 else f"late_{delay}")
                grad.zero_()
                probes = {}
                for s, sent, vals, pr in arrivals.pop(step, []):
                    grad.index_add_(0, recent[sent].long(),
                                    (vals * (weights[s] / n)).to(grad.dtype))
                    probes[s] = pr
                self._signals(bucket_id, probes, own_slot_only=False)
            return stream.record_event()


class AdaptiveDeMoReplicator(_AdaptiveMixin, DeMoBucketReplicator):
    """Synchronous DeMo replication with per-receiver adaptive node weights.

    Indices and values of every node are gathered (as in DeMo); each DCT
    coefficient becomes the weighted mean over the nodes that selected it (the
    unweighted mean with uniform weights, as in DeMo). The DCT is orthonormal,
    so weighting in the coefficient domain is weighting in the parameter domain.
    """

    def __init__(self, compression_decay: float = 0.999, compression_topk: int = 32,
                 compression_chunk: int = 64, seed: int = 42,
                 spec: Optional[AdaptiveSpec] = None):
        super().__init__(compression_decay=compression_decay, compression_topk=compression_topk,
                         compression_chunk=compression_chunk, synchronous=True)
        self.spec = spec or AdaptiveSpec("")
        if self.spec.comm == "all_reduce":
            raise ValueError("demo gathers every node's coefficients; comm=all_reduce is not supported")
        self.seed = seed
        self.max_delay = max(self.spec.delays, default=0)

    def init(self, process_group, bucket_sizes, dtype, device, lr_provider) -> None:
        super().init(process_group, bucket_sizes, dtype, device, lr_provider)
        self._adaptive_init(self.spec, process_group, bucket_sizes, device, self.seed,
                            shared=False)
        self._stats = self._empty_stats()

    def _empty_stats(self) -> Dict[str, int]:
        return {"fresh": 0, **{f"late_{k}": 0 for k in range(1, self.max_delay + 1)},
                "dropped": 0}

    def pop_stats(self) -> Dict[str, int]:
        stats, self._stats = self._stats, self._empty_stats()
        return stats

    def state_dict(self) -> Dict[str, object]:
        return {"deltas": super().state_dict(), **self._adaptive_state()}

    def load_state_dict(self, state_dict: Dict[str, object]) -> None:
        self._load_adaptive_state(state_dict)
        super().load_state_dict(state_dict["deltas"])

    def replicate_bucket_group(
        self,
        bucket_group: List[int],
        get_buffer_fn: Callable[[int], torch.Tensor],
        stream: torch.cuda.Stream,
    ) -> Optional[torch.cuda.Event]:
        self._stream = stream
        n, me = self._world_size, self._node
        with torch.cuda.stream(stream):
            weights = self._weighting.weights
            for bucket_id in bucket_group:
                grad = get_buffer_fn(bucket_id)
                if grad.numel() == 0:
                    continue
                probe = grad.index_select(0, self._probes[bucket_id]).to(torch.float32)
                delta = self._delta_manager.update_delta(
                    bucket_id, grad, self._lr_provider(), self.compression_decay
                )
                encoded = self._transform.encode(bucket_id, delta)
                sparse_idx, sparse_val = DCTBufferCompress.compress(
                    encoded, self.compression_topk,
                    chunk_size=self._transform.chunk_sizes[bucket_id],
                )
                sparse_idx = sparse_idx.to(torch.int32)
                numel = encoded.numel()
                transmitted = DCTBufferCompress.decompress(
                    sparse_idx, sparse_val, numel, self._device, self._dtype)
                delta.sub_(self._transform.decode(bucket_id, transmitted))

                k = sparse_val.numel()
                send = torch.cat([sparse_val, probe.to(sparse_val.dtype)])
                idx_bufs = [torch.empty_like(sparse_idx) for _ in range(n)]
                val_bufs = [torch.empty_like(send) for _ in range(n)]
                dist.all_gather(idx_bufs, sparse_idx, group=self._process_group)
                dist.all_gather(val_bufs, send, group=self._process_group)

                step = self._step_of(bucket_id)
                arrivals = self._arrivals[bucket_id]
                for s in range(n):
                    delay = self.spec.link_delay(me, s)
                    arrivals.setdefault(step + delay, []).append(
                        (s, idx_bufs[s], val_bufs[s][:k], val_bufs[s][k:]))
                    if s != me:
                        self._count_result(bucket_id, "fresh" if delay == 0 else f"late_{delay}")

                coeffs = torch.zeros(numel, device=self._device, dtype=self._dtype)
                total_w = torch.zeros(numel, device=self._device, dtype=self._dtype)
                probes = {}
                for s, idx, vals, pr in arrivals.pop(step, []):
                    idx = idx.to(torch.int64)
                    ws = weights[s].to(self._dtype)
                    coeffs.scatter_add_(0, idx, vals * ws)
                    total_w.scatter_add_(0, idx, ws.expand(idx.numel()).contiguous())
                    probes[s] = pr.float()
                mask = total_w > 0
                coeffs[mask] /= total_w[mask]
                grad.copy_(self._transform.decode(bucket_id, coeffs))
                self._signals(bucket_id, probes, own_slot_only=False)
            return stream.record_event()

    def _step_of(self, bucket_id: int) -> int:
        if not hasattr(self, "_steps"):
            self._steps: Dict[int, int] = {}
        step = self._steps.get(bucket_id, 0)
        self._steps[bucket_id] = step + 1
        return step
