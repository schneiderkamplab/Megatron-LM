"""CPU tests of the adaptive replicators, with 4 gloo processes as 4 nodes.

    python tests/detonation_benchmarks/adaptive/test_adaptive.py

Run from the repository root (needs torch; no GPU).
"""
import contextlib
import os
import sys
import types

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
REPS = os.path.join(ROOT, "megatron/core/distributed/fsdp/src")
N = 4
SIZES = {0: 4096, 1: 2048}


class _Stream:
    def record_event(self):
        return None

    def wait_stream(self, other):
        pass


class _Done:
    """A completed collective."""

    def wait(self):
        return True

    def is_completed(self):
        return True


def _setup(rank, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=N)
    sys.path.insert(0, REPS)
    torch.cuda.stream = lambda s: contextlib.nullcontext()
    torch.cuda.current_stream = lambda: _Stream()
    real_all_reduce = dist.all_reduce

    def all_reduce(t, op=dist.ReduceOp.SUM, group=None, async_op=False):
        # Gloo has no AVG.
        if op == dist.ReduceOp.AVG:
            real_all_reduce(t, op=dist.ReduceOp.SUM, group=group)
            t.div_(dist.get_world_size(group))
            return _Done() if async_op else None
        return real_all_reduce(t, op=op, group=group, async_op=async_op)

    dist.all_reduce = all_reduce
    # Import the replicators without megatron_fsdp/__init__.py, which pulls in apex.
    pkg = types.ModuleType("megatron_fsdp")
    pkg.__path__ = [os.path.join(REPS, "megatron_fsdp")]
    sys.modules["megatron_fsdp"] = pkg
    from megatron_fsdp import replicators
    return replicators


def _run(rep, grads_fn, steps):
    """Feed grads_fn(step, bucket) to rep for `steps` steps; return the applied
    gradients per step and bucket."""
    rep.init(dist.group.WORLD, SIZES, torch.float32, torch.device("cpu"), lambda: 1.0)
    out = []
    for t in range(steps):
        bufs = {b: grads_fn(t, b).clone() for b in SIZES}
        rep.replicate_bucket_group(list(SIZES), lambda b: bufs[b], _Stream())
        rep.finalize_step(list(SIZES), lambda b: bufs[b], 0.0)
        out.append(bufs)
    return out


def _noise(rank, t, b, scale=1.0):
    g = torch.Generator().manual_seed(1000 * rank + 10 * t + b)
    return scale * torch.randn(SIZES[b], generator=g)


def _check_equivalence(reps, rank):
    """Uniform weights without delays reproduce the synchronous replicators."""
    fn = lambda t, b: _noise(rank, t, b)
    base = _run(reps.get_replicator("demo", compression_topk=4, compression_chunk=32,
                                    max_delay=0), fn, 5)
    adap = _run(reps.get_replicator("demo", compression_topk=4, compression_chunk=32,
                                    adaptive="weights=uniform"), fn, 5)
    demo_exact = all(torch.equal(x[b], y[b]) for x, y in zip(base, adap) for b in SIZES)
    base = _run(reps.get_replicator("random", compression_rate=0.25, max_delay=0), fn, 5)
    ar = _run(reps.get_replicator("random", compression_rate=0.25,
                                  adaptive="weights=uniform,comm=all_reduce"), fn, 5)
    ag = _run(reps.get_replicator("random", compression_rate=0.25,
                                  adaptive="weights=uniform,comm=all_gather"), fn, 5)
    ar_exact = all(torch.equal(x[b], y[b]) for x, y in zip(base, ar) for b in SIZES)
    ag_close = max((x[b] - y[b]).abs().max().item() for x, y in zip(base, ag) for b in SIZES)
    return {"demo_exact": demo_exact, "random_all_reduce_exact": ar_exact,
            "random_all_gather_maxdiff": ag_close}


def _check_delays(reps, rank):
    """With per-node delays every contribution is applied exactly once: applied
    plus still queued equals the undelayed total (inputs do not depend on outputs)."""
    fn = lambda t, b: _noise(rank, t, b)
    steps = 12
    res = {}
    for comm in ("all_reduce", "all_gather"):
        spec = f"weights=uniform,comm={comm}"
        ref = _run(reps.get_replicator("random", compression_rate=0.25, adaptive=spec), fn, steps)
        rep = reps.get_replicator("random", compression_rate=0.25,
                                  adaptive=spec + ",delays=0:0:3:1")
        got = _run(rep, fn, steps)
        stats = rep.pop_stats()
        worst = 0.0
        for b in SIZES:
            total = sum(x[b] for x in got)
            for due, items in rep._arrivals[b].items():
                for item in items:
                    if comm == "all_reduce":
                        sent, rem = item[0], item[1]
                        total = total.index_add(0, rep._recent_indices[b][sent].long(), rem)
                    else:
                        s, sent, vals = item[0], item[1], item[2]
                        total = total.index_add(0, rep._recent_indices[b][sent].long(), vals / N)
            ref_total = sum(x[b] for x in ref)
            worst = max(worst, (total - ref_total).abs().max().item())
        # Expected delays seen by this node (rank): max(d_r, d_s) for s != r.
        delays = [0, 0, 3, 1]
        res[comm] = {"conservation_maxdiff": worst, "stats": stats}
        if comm == "all_gather":
            expect = {}
            for s in range(N):
                if s == rank:
                    continue
                d = max(delays[rank], delays[s])
                key = "fresh" if d == 0 else f"late_{d}"
                expect[key] = expect.get(key, 0) + steps * len(SIZES)
            res[comm]["stats_ok"] = all(stats.get(k, 0) == v for k, v in expect.items())
        else:
            d = max(delays)
            res[comm]["stats_ok"] = stats.get(f"late_{d}", 0) == steps * len(SIZES)
    return res


def _toy(rank, t, b, noisy_node=3):
    """A common, slowly changing signal (AR(1) over steps) plus small per-node
    noise; noisy_node gets large noise instead (None: all nodes healthy)."""
    g = torch.Generator().manual_seed(77 + b)
    common = torch.zeros(SIZES[b])
    for tau in range(t + 1):
        common = 0.9 * common + torch.randn(SIZES[b], generator=g)
    scale = 3.0 if rank == noisy_node else 0.3
    return common + _noise(rank, t, b, scale)


def _check_learning(reps, rank):
    res = {}
    # scenario "mixed": node 2 slow, node 3 noisy; "healthy": neither.
    # variant "" is the default (norm=zscore, self=fixed); ",norm=none,self=free"
    # is stage 1 of 2026-12-18.
    cases = [(w, "mixed", "") for w in ("rule", "learned", "oracle")]
    cases += [(w, "healthy", "") for w in ("rule", "learned")]
    cases += [("learned", "mixed", ",norm=none,self=free")]
    for weights, scenario, variant in cases:
        for strategy, comm in (("random", "all_reduce"), ("random", "all_gather"),
                               ("demo", "all_gather")):
            extra = ",bad=2:3" if weights == "oracle" else ""
            delays = ",delays=0:0:3:0" if scenario == "mixed" else ""
            spec = f"weights={weights},comm={comm}{delays},probe=0.05{extra}{variant}"
            kwargs = ({"compression_rate": 0.25} if strategy == "random"
                      else {"compression_topk": 4, "compression_chunk": 32})
            rep = reps.get_replicator(strategy, adaptive=spec, **kwargs)
            noisy = 3 if scenario == "mixed" else None
            _run(rep, lambda t, b: _toy(rank, t, b, noisy), 60)
            w = rep._weighting.weights.clone()
            gathered = [torch.empty_like(w) for _ in range(N)]
            dist.all_gather(gathered, w)
            res[f"{weights}/{scenario}{variant}/{strategy}/{comm}"] = {
                "w": [round(x, 3) for x in w.tolist()],
                "all": [[round(x, 3) for x in g.tolist()] for g in gathered],
                "identical_across_nodes": all(torch.equal(gathered[0], g) for g in gathered),
            }
    return res


def worker(rank, port, out):
    torch.set_num_threads(2)
    reps = _setup(rank, port)
    res = {}
    for name, check in (("equivalence", _check_equivalence), ("delays", _check_delays),
                        ("learning", _check_learning)):
        res[name] = check(reps, rank)
        if rank == 0:
            print(f"done: {name}", flush=True)
    out[rank] = res
    dist.destroy_process_group()


def main():
    with mp.Manager() as mgr:
        out = mgr.dict()
        mp.spawn(worker, args=(29541, out), nprocs=N, join=True)
        results = dict(out)
    failures = []
    for rank in range(N):
        r = results[rank]
        eq = r["equivalence"]
        print(f"rank {rank} equivalence {eq}")
        if not (eq["demo_exact"] and eq["random_all_reduce_exact"]
                and eq["random_all_gather_maxdiff"] < 1e-5):
            failures.append(f"rank {rank}: equivalence")
        for comm, d in r["delays"].items():
            print(f"rank {rank} delays {comm}: conservation {d['conservation_maxdiff']:.2e} "
                  f"stats_ok {d['stats_ok']} {d['stats']}")
            if d["conservation_maxdiff"] > 1e-4 or not d["stats_ok"]:
                failures.append(f"rank {rank}: delays {comm}")
    for key, v in results[0]["learning"].items():
        print(f"learning {key}: node 0 {v['w']} node 2 {v['all'][2]} "
              f"identical {v['identical_across_nodes']}")
    for key in results[0]["learning"]:
        weights, scenario, strategy, comm = key.split("/")
        v = results[0]["learning"][key]
        w, all_w = v["w"], v["all"]
        shared = comm == "all_reduce"
        fixed_self = not shared and "self=free" not in scenario
        identical = all(results[r]["learning"][key]["identical_across_nodes"] for r in range(N))
        if shared and not identical:
            failures.append(f"{key}: shared weights differ across nodes")
        if fixed_self and any(abs(all_w[r][r] - 1.0) > 1e-6 for r in range(N)):
            failures.append(f"{key}: own weight is not 1 {all_w}")
        if weights == "oracle":
            good = 2.0 if not fixed_self else 3.0  # node 0's weight on node 1
            if abs(w[2]) > 1e-6 or abs(w[3]) > 1e-6 or abs(w[1] - good) > 1e-5:
                failures.append(f"{key}: oracle weights {w}")
            continue
        if scenario.startswith("healthy"):
            # Nothing to find: weights stay near uniform.
            if any(not 0.5 < x < 2.0 for row in all_w for x in row):
                failures.append(f"{key}: healthy weights far from uniform {all_w}")
            continue
        # Node 0 (a healthy, fresh receiver): the noisy node (3) loses weight
        # against the healthy fresh node 1 (and node 0 itself when it is learned).
        ref = w[1] if fixed_self else min(w[0], w[1])
        if not w[3] < ref:
            failures.append(f"{key}: noisy node not down-weighted {w}")
        # The slow node (2) can only be detected per receiver (all_gather).
        if comm == "all_gather" and not w[2] < ref:
            failures.append(f"{key}: slow node not down-weighted {w}")
        # The slow receiver (2) gets every other node equally late; with its own
        # weight fixed it must keep the healthy nodes and drop only the noisy one.
        if fixed_self:
            w2 = all_w[2]
            if not (min(w2[0], w2[1]) > 0.5 and w2[3] < min(w2[0], w2[1])):
                failures.append(f"{key}: slow receiver weights {w2}")
    print("FAILURES:" if failures else "ALL OK", *failures, sep="\n  ")


if __name__ == "__main__":
    main()
