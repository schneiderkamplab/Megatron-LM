"""Measure inter-node collective bandwidth on LUMI, as the replicators see it.

One process per GCD over two or more nodes. Ranks r, r + 8, r + 16, ... form
one inter-node group each, exactly like dp_outer in hybrid sharding. For each
collective (all_reduce: none, full, random; all_gather: demo) and payload size,
the bandwidth is measured with all 8 groups communicating at once, as in
training, and with a single group alone, which shows how much the groups
compete for the node's network. With --nccl-net Socket the RCCL network
transport is forced onto plain TCP (set before initialization), the throttled
setting of the socket experiments, while intra-node xGMI is left alone.

    sbatch --nodes=8 ... --export=...,SCRIPT=tests/detonation_benchmarks/bench_inter_bw.py,ARGS="--nccl-net Socket"

Rank 0 prints one JSON line per measurement. Bus bandwidth is the data each
rank sends over the network per second: 2 (n-1)/n of the payload for a ring
all_reduce, (n-1) times the per-rank payload for an all_gather.
"""
from __future__ import annotations

import argparse
import json
import os
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes-mb", type=float, nargs="+",
                   default=[1, 4, 16, 64, 256, 1024, 3480],
                   help="per-rank payloads (MiB); 3480 MiB is a 7B model's fp32 gradient "
                        "shard on 8 GPUs per node")
    p.add_argument("--ops", nargs="+", default=["all_reduce", "all_gather"])
    p.add_argument("--modes", nargs="+", default=["concurrent", "single"])
    p.add_argument("--target-mb", type=float, default=8192,
                   help="data per measurement; sets the iteration count (3 to 50)")
    p.add_argument("--gpus-per-node", type=int, default=8)
    p.add_argument("--nccl-net", default=None, help="e.g. Socket to force TCP")
    p.add_argument("--socket-ifname", default=None, help="e.g. hsn0 to use one NIC")
    p.add_argument("--socket-nthreads", default=None, help="NCCL_SOCKET_NTHREADS")
    p.add_argument("--nsocks-perthread", default=None, help="NCCL_NSOCKS_PERTHREAD")
    args = p.parse_args()

    if args.nccl_net:
        os.environ["NCCL_NET"] = args.nccl_net
    if args.socket_ifname:
        os.environ["NCCL_SOCKET_IFNAME"] = args.socket_ifname
    if args.socket_nthreads:
        os.environ["NCCL_SOCKET_NTHREADS"] = args.socket_nthreads
    if args.nsocks_perthread:
        os.environ["NCCL_NSOCKS_PERTHREAD"] = args.nsocks_perthread

    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")

    nodes = world // args.gpus_per_node
    assert nodes >= 2, "need at least two nodes"
    my_group = None
    for i in range(args.gpus_per_node):
        ranks = [i + n * args.gpus_per_node for n in range(nodes)]
        group = dist.new_group(ranks)
        if rank in ranks:
            my_group = group
    in_group0 = rank % args.gpus_per_node == 0

    def collective(op, tensor, out):
        if op == "all_reduce":
            dist.all_reduce(tensor, op=dist.ReduceOp.AVG, group=my_group)
        else:
            dist.all_gather_into_tensor(out, tensor, group=my_group)

    for op in args.ops:
        for size_mb in args.sizes_mb:
            numel = int(size_mb * 2**20) // 4
            tensor = torch.randn(numel, device="cuda")
            out = torch.empty(numel * nodes, device="cuda") if op == "all_gather" else None
            iters = max(3, min(50, int(args.target_mb / size_mb)))
            for mode in args.modes:
                active = mode == "concurrent" or in_group0
                if active:
                    for _ in range(2):  # Warmup; the first call also creates the communicator.
                        collective(op, tensor, out)
                torch.cuda.synchronize()
                dist.barrier()
                start = time.perf_counter()
                if active:
                    for _ in range(iters):
                        collective(op, tensor, out)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                dist.barrier()
                if rank == 0:
                    payload = numel * 4
                    sent = (2 * (nodes - 1) / nodes if op == "all_reduce" else nodes - 1) * payload
                    busbw = sent * iters / elapsed / 1e9
                    groups = args.gpus_per_node if mode == "concurrent" else 1
                    print(json.dumps({
                        "nccl_net": args.nccl_net or "default", "nodes": nodes, "op": op,
                        "mode": mode, "size_mb": size_mb, "iters": iters,
                        "ms_per_op": round(elapsed / iters * 1e3, 2),
                        "busbw_GBps_per_rank": round(busbw, 3),
                        "Gbps_per_node": round(busbw * groups * 8, 1),
                    }), flush=True)
            del tensor, out
            torch.cuda.empty_cache()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
