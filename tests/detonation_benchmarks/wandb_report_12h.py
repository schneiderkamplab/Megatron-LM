"""wandb report "DeToNATION 7B: 12 hours on a slow network". Sections:

- the 12-hour equal-time pretraining set (7B, 8 nodes, TCP), with the analysis of late
  updates in the async runs;
- SFT on the slow network, at equal time (4 h) and equal data (one epoch);
- simulated delays, first version (the whole result late) and revised (only the part from
  other nodes late, with each way of combining parts that arrive together).

Run from this directory, with wandb and wandb_workspaces installed:

    python wandb_report_12h.py --dry-run     # print the 12-hour tables only
    python wandb_report_12h.py               # create a new report
    python wandb_report_12h.py --report-url URL   # replace an existing report's contents
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import wandb
import wandb_workspaces.expr as expr
import wandb_workspaces.reports.v2 as wr

from wandb_dashboard import (BASE_TASKS, EXCLUDED_TAGS, PROJECT, backfill, fmt, hours_to,
                             loss_vs_hours, run_color)

GROUP = "olmo2-7b-pretrain-socket-12h-8n-20261204"
ORDER = ["none", "demo-sync", "demo-async", "random-sync", "random-async"]
TOKENS_PER_STEP = 8 * 8 * 2048  # 8 nodes x 8 GPUs x 1 sequence of 2048 tokens
TASK_NAMES = {"arc_e": "ARC-e", "arc_c": "ARC-c", "hswag": "HellaSwag", "piqa": "PIQA",
              "wino": "WinoGrande", "sciq": "SciQ", "boolq": "BoolQ", "obqa": "OBQA",
              "lambada": "LAMBADA"}


def results_table(runs):
    by = {r.name: r for r in runs}
    none = by["none"]
    base = none.summary["final_val_loss"]
    curves = {n: loss_vs_hours(by[n]) for n in ORDER if n in by}
    rows = ["| Run | s/step | Steps in 12 h | Tokens (B) | Final val loss | vs none | "
            "Time to reach none's final loss (h) | MC avg |",
            "|---|---|---|---|---|---|---|---|"]
    for n in ORDER:
        if n not in by:
            continue
        s = by[n].summary
        v, steps = s.get("final_val_loss"), s.get("final_step")
        reach = hours_to(curves[n], base) if n != "none" else s.get("train_hours")
        rows.append("| " + " | ".join([
            n, fmt(s.get("median_step_time_sec")), f"{steps:,}" if steps else "–",
            fmt(steps * TOKENS_PER_STEP / 1e9 if steps else None, ".2f"), fmt(v, ".3f"),
            fmt(v - base, "+.3f") if n != "none" else "–",
            fmt(reach, ".1f", "not reached"), fmt(s.get("eval/mc_avg"), ".1f"),
        ]) + " |")
    return "\n".join(rows)


def tasks_table(runs):
    by = {r.name: r for r in runs}
    head = ["Run", "MC avg"] + [TASK_NAMES[t] for t in BASE_TASKS]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n in ORDER:
        if n in by:
            s = by[n].summary
            rows.append("| " + " | ".join([n, fmt(s.get("eval/mc_avg"), ".1f")] +
                                          [fmt(s.get(f"eval/{t}"), ".1f") for t in BASE_TASKS]) + " |")
    return "\n".join(rows)


def delay_table(runs):
    by = {r.name: r for r in runs}
    rows = ["| Run | Bucket results applied on time | 1 step late | 2+ steps late | Dropped | "
            "Gradient elements 1 step late | Buckets that are mostly late |",
            "|---|---|---|---|---|---|---|"]
    for n in ORDER[1:]:
        if n not in by:
            continue
        s = by[n].summary
        if "async" not in n:
            rows.append(f"| {n} | 100% (waits for every bucket) | – | – | – | – | – |")
            continue
        late2 = sum(s.get(f"repl_total/late_{k}_frac", 0) or 0 for k in range(2, 5))
        pct = lambda x: fmt(None if x is None else 100 * x, ".1f") + "%"
        rows.append("| " + " | ".join([
            n, pct(s.get("repl_total/fresh_frac")), pct(s.get("repl_total/late_1_frac")),
            pct(late2), pct(s.get("repl_total/dropped_frac")),
            pct(s.get("repl_total/late_1_param_frac")),
            "bucket 0 (embedding, output head, final norm): late in 100% of steps",
        ]) + " |")
    return "\n".join(rows)


SUMMARY = """\
## Summary

Five OLMo-2 7B pretraining runs on 8 nodes with a slow (TCP) inter-node network, each given
the **same 12 hours of training time** instead of the same number of steps. This is the
comparison that matches a fixed compute budget.

1. **Every compressed method ends ahead of uncompressed training at equal time, and
   demo-async is best**: val loss 3.313 against none's 3.667 (-0.35), MC avg 46.9 against
   42.6. It reaches none's final loss in {reach_da} h instead of 12.
2. **The gain comes from steps.** none's 3.4 GiB all-reduce takes most of its 7.3 s step;
   demo-async takes 2.5 s per step and gets 2.9x as many steps (16,860 vs 5,890).
3. **Async beats sync for both methods**: demo-async ends 0.085 below demo-sync, and
   random-async 0.056 below random-sync, because skipping the wait buys 50% (demo) and 23%
   (random) more steps.
4. **random is fastest per step but demo learns more per step**: random-async gets 29% more
   steps than demo-async and still ends 0.17 higher.
5. **Late updates are not spread out: they are a fixed one-step delay on one bucket**
   (embedding, output head and final norm, 11.2% of gradient elements). Every other bucket
   was on time in every step; nothing was ever 2+ steps late or dropped. See the
   late-update analysis below.
"""

SETUP = """\
## Setup

- **Model and data**: OLMo-2 7B from scratch on Dolma, sequences of 2048 tokens,
  64 sequences (131k tokens) per step, seed 0, same data order for all runs.
- **Hardware**: 8 LUMI-G nodes (8 GPUs each). Megatron-FSDP shards the model across a
  node's 8 GPUs and replicates it across nodes; the replicator handles inter-node traffic.
- **Slow network**: inter-node traffic goes over TCP sockets instead of RDMA
  (`NCCL_NET=Socket`). Measured on 8 nodes with all 8 replica groups active, as in training:
  about **1.1 GB/s per GPU (72 Gbit/s per node), 9x below RDMA**, and 3.6 ms latency for a
  1 MiB all-reduce. none's full 3.4 GiB gradient all-reduce takes 5.7 s on this network.
- **Time budget**: each run stops after 12 h of summed training step time (evaluation,
  checkpointing and startup excluded). The learning rate follows the fraction of the budget
  used: linear warmup over the first 4%, then cosine decay to 0, so every run finishes its
  schedule. Peak lr 3e-4.

| Method | What each node sends per step | Optimizer |
|---|---|---|
| **none** | The full gradient (native all-reduce) | AdamW |
| **demo** | Top-1 DCT coefficient per 32-element chunk of its residual (1/32), all-gathered | Sign step, then plain SGD |
| **random** | A seeded random 1/16 of its residual, all-reduced | Sign step, then plain SGD |

**sync** waits for every bucket's exchange each step. **async** applies whatever has
arrived when the step's gradients are ready and the rest in a later step.

**MC avg** is the mean accuracy over the 8 multiple-choice tasks (LAMBADA excluded) on their first 500 examples each,
so differences under 2-3 points are noise. Colours: grey none, orange demo, pink random;
dark sync, light async.
"""

RESULTS_NOTE = """\
"Time to reach none's final loss" interpolates each run's validation curve at none's final
val loss (3.667), in hours of training time.
"""

DELAY_TEXT = """\
## Late-update analysis

**What is measured.** The gradient is exchanged in buckets (33 per step here). For every
bucket and step, the async replicator records when the exchanged result is applied: in the
step it was sent (on time), k steps later (late by k), or never, because it arrived more
than the allowed delay late (dropped; random allows 4 steps, demo 1). Counts are summed
over the whole run per bucket and also weighted by each bucket's gradient elements.

{delay_table}

**Finding: one bucket is always late, and only by one step.** In both async runs 3.03% of
bucket results were late, which is exactly 1 of the 33 buckets in every step, and the
per-window rate (plot below) is flat from the first step to the last. It is always bucket
0, which holds the token embedding, the output head and the final norm: 822M parameters,
103M gradient elements per GPU, 11.2% of the gradient. That bucket's result was late by
exactly one step in every step; all other buckets were on time in every step. No result
was ever 2 or more steps late, and none was dropped.

**Why.** The output head's gradient is computed first in the backward pass and the
embedding's last, so the bucket holding both is complete only when backward finishes. Its
exchange starts at that moment, which is also exactly when async stops waiting. It cannot
finish in time on any network, so it always lands in the next step. The other buckets are
exchanged during the rest of the backward pass, and on this network they finish in time.

**What it means.** In async mode the embedding and output head always train on a one-step-
old update, and the rest of the model never does. This did not hurt at equal time
(demo-async beats demo-sync by 0.085), and earlier equal-step runs showed async within
0.015 of sync. The share of delayed gradient depends on the model: 11% at 7B, about 28%
for the 1B model, whose large vocabulary makes the embedding a bigger share.

**Possible changes (not made).** If we want the whole gradient on time, two options are
a short grace wait for the last bucket only, or giving the embedding and output head their
own buckets so their exchange starts as soon as the output head's gradient is ready.
"""

CAVEATS = """\
## Caveats

- Single seed per method.
- none uses AdamW and the compressed methods sign + plain SGD, the best setting found for
  each in the optimizer ablation; the comparison is of complete training setups, not of the
  communication alone.
- Because the schedule follows time, runs see different numbers of steps at each learning
  rate; compare the curves by training time, not by step.
- The slow network is RCCL over TCP on LUMI's own interconnect, not a real WAN: the
  bandwidth is limited per connection, and the latency is far below a real WAN's.
"""


SFT_EPOCH = "olmo2-7b-sft-socket-8n-20261207"
SFT_4H = "olmo2-7b-sft-socket-4h-8n-20261207"
SFT_EPOCH_STEPS = 3618

SFT_TEXT = """\
## Fine-tuning on the slow network

The pretrained OLMo-2 7B (OLMo-2-1124-7B) fine-tuned on the full Tulu 3 SFT mixture for
OLMo 2 (847k conversations, 474M tokens; 2,000 held-out conversations for validation),
loss on assistant tokens only, on the same 8 nodes over TCP. Peak lr 1e-5, 3% warmup, cosine
decay to 0. Two sets:

- **One epoch each** (3,618 steps of 64 x 2048 tokens): equal data, so it shows what each
  method costs in quality and how long it takes.
- **4 hours of training time each**, with the schedule following time as in the
  pretraining runs: equal compute. Batches are drawn at random from the training set, so
  runs past one epoch see examples again.

**Findings**

1. **At equal time, demo-async ends lowest**: val loss 0.840 against none's 0.854, after
   1.5 epochs where none gets through half of one. demo-sync (0.845) is also ahead of none;
   random-async ties none (0.854).
2. **After one epoch, none ends lowest but needs 2.8x the time**: 0.838 in 7.5 h; demo
   reaches 0.845 in 2.7 h (async) or 4.0 h (sync); random ends 0.029 higher (0.867-0.868).
3. **Downstream scores are close; IFEval leans towards demo.** MC avg is within 2.5 points
   across all runs (69.9-72.4), MMLU within 2.3, GSM8K within 5.6. demo-async has the best
   IFEval in both sets (54.8 and 54.0 against none's 52.4 and 49.2); random has the lowest
   after one epoch (44.0-44.4). GSM8K and IFEval use 250 examples each (one standard error
   is about 3 points) and MMLU 20 per subject, so only differences beyond about 6 points
   on those are meaningful.
"""


def sft_table(runs, time_budget):
    by = {r.name: r for r in runs}
    base = by["none"].summary.get("final_val_loss")
    head = ["Run", "s/step", "Training time (h)"] + (["Steps", "Epochs"] if time_budget else []) + \
        ["Final val loss", "vs none", "MC avg", "MMLU", "GSM8K", "IFEval"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n in ORDER:
        if n not in by:
            continue
        s = by[n].summary
        v, steps = s.get("final_val_loss"), s.get("final_step")
        cells = [n, fmt(s.get("median_step_time_sec")), fmt(s.get("train_hours"), ".1f")]
        if time_budget:
            cells += [f"{steps:,}" if steps else "–",
                      fmt(steps / SFT_EPOCH_STEPS if steps else None, ".2f")]
        cells += [fmt(v, ".3f"), fmt(v - base, "+.3f") if n != "none" else "–",
                  fmt(s.get("eval/mc_avg"), ".1f")] + \
            [fmt(s.get(f"eval/{t}"), ".1f") for t in ("mmlu", "gsm8k", "ifeval")]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def sft_blocks(api, entity, project):
    blocks = [wr.MarkdownBlock(text=SFT_TEXT)]
    for group, heading, budget in [
        (SFT_4H, "Equal time: 4 hours each", True),
        (SFT_EPOCH, "Equal data: one epoch each", False),
    ]:
        runs = backfill(api, group)
        colors = {r.id: run_color(r.name, "sft") for r in runs}
        runset = wr.Runset(entity=entity, project=project, name=heading,
                           filters=[expr.Metric("Group") == group,
                                    expr.Tags().notin(EXCLUDED_TAGS)])
        panels = [
            wr.LinePlot(title="Validation loss vs training time (lower is better)",
                        x="perf/train_hours", y=["val/loss"], range_y=(0.83, 0.92),
                        title_x="Training time (hours)", title_y="Validation loss"),
            wr.LinePlot(title="Validation loss vs step", x="Step", y=["val/loss"],
                        range_y=(0.83, 0.92), title_y="Validation loss"),
            wr.BarPlot(title="Downstream accuracy",
                       metrics=[wr.SummaryMetric(f"eval/{t}")
                                for t in ("mc_avg", "mmlu", "gsm8k", "ifeval")],
                       orientation="h"),
        ]
        table = sft_table(runs, budget)
        print(f"\n{heading}\n{table}", flush=True)
        blocks += [wr.H3(text=heading), wr.MarkdownBlock(text=table),
                   wr.PanelGrid(runsets=[runset], panels=panels, custom_run_colors=colors),
                   wr.P(text=f"wandb group: {group}.")]
    return blocks


DELAY_GROUP = "olmo2-7b-delay-2n-20261207"
DELAY_BASE_GROUP = "olmo2-7b-pretrain-sgd-2n-20261130"
DELAY_METHODS = [("full", "none"), ("demo", "demo-sync"), ("random", "random-sync")]
# (run suffix, column label, mean delay in steps)
DELAY_KINDS = [("mix", "Realistic mix", 0.85), ("bursty", "Bursty", 0.83),
               ("fixed1", "All 1 late", 1.0), ("fixed2", "All 2 late", 2.0),
               ("fixed3", "All 3 late", 3.0)]
DELAY_COLORS = {"base": "#222222", "mix": "#3182bd", "bursty": "#756bb1",
                "fixed1": "#fdae6b", "fixed2": "#f16913", "fixed3": "#a63603"}

DELAY_SIM_TEXT = """\
## Simulated delays, first version: whole result late

*This first simulation also delays each node's own share of the result, which a real network
never does. The revised simulation in the next section applies the own share at once; its
costs are much smaller, so read the numbers here as an upper bound.*

The async runs above apply only a small, fixed part of each update late. To see what
lateness itself costs, these runs delay replication results on purpose, independently of the
network: each bucket's synchronously exchanged result is held back for d steps and then added
to the gradient of the step it "arrives" in, so nothing is dropped and several results can
land in the same step. d is drawn per bucket and step from one of these distributions:

- **All d late** (d = 1, 2, 3): every result is d steps late.
- **Realistic mix**: each result is on time with probability 50%, 1 step late 25%, 2 steps
  15%, 3 steps 10%; mean 0.85 steps.
- **Bursty**: the network is either normal or congested. Each step it becomes congested with
  probability 10% and recovers with probability 15%, so it is congested 40% of the time in
  bursts of about 7 steps. Normal: 95% on time, 5% 1 late. Congested: 10% on time, 20% 1 late,
  30% 2 late, 40% 3 late. Mean 0.83 steps, about the same as the mix.

Setup: OLMo-2 7B pretraining, 2 nodes on the fast network (time is not the point here),
10,000 steps of 16 x 2048 tokens, lr 3e-4, the same settings as the zero-delay runs they are
compared with. full exchanges the whole gradient with AdamW, so it is none plus delays: the
effect of staleness alone. demo and random use the sign step and plain SGD, as elsewhere.

**Findings**

1. **Lateness for every result is expensive, and grows quickly with d.** With all results 1
   step late full ends 0.17 higher than none, 0.43 at 2 steps and 0.90 at 3.
2. **The realistic mix costs less than all 1 late, although its mean is close to 1.** Having
   half the results on time limits the damage: +0.13 against +0.28 for demo, +0.14 against
   +0.17 for full.
3. **Bursty lateness costs more than the same average spread out.** At the same mean delay
   bursty ends above the mix by 0.11 for full, 0.06 for demo and 0.02 for random; for full it
   is even worse than all 1 late. This mostly disappears once the node's own share is applied
   at once (next section).
4. **random is the least sensitive, but starts from the worst loss.** Its loss rises least
   under every distribution; at 3 steps all three end within 0.1 of each other.
5. **The real async runs are far from these cases.** There only the embedding bucket (11% of
   the gradient) is 1 step late; demo-async ends 0.009 above demo-sync and random-async 0.003
   above random-sync in the zero-delay group.

MC avg (8 tasks, 500 examples each) follows the loss; differences under about 1.5 points are
noise. Caveats: one seed per run; lr is the one tuned without delay, and a lower lr might
tolerate staleness better.
"""


def delay_runs(api):
    runs = backfill(api, DELAY_GROUP)
    base = {r.name: r for r in backfill(api, DELAY_BASE_GROUP)}
    by = {r.name: r for r in runs}
    for _, b in DELAY_METHODS:
        by[b] = base[b]
    return by


def delay_sim_tables(by):
    head = ["Method", "No delay"] + [f"{label} ({m:g})" for _, label, m in DELAY_KINDS]
    sep = "|" + "---|" * len(head)
    loss = ["| " + " | ".join(head) + " |", sep]
    mc = ["| " + " | ".join(head) + " |", sep]
    for method, base_name in DELAY_METHODS:
        b = by[base_name].summary
        bv = b.get("final_val_loss")
        lc, mcc = [f"{method}", fmt(bv, ".3f")], [f"{method}", fmt(b.get("eval/mc_avg"), ".1f")]
        for kind, _, _ in DELAY_KINDS:
            s = by[f"{method}-{kind}"].summary
            v = s.get("final_val_loss")
            lc.append(f"{fmt(v, '.3f')} ({fmt(v - bv, '+.2f')})")
            mcc.append(fmt(s.get("eval/mc_avg"), ".1f"))
        loss.append("| " + " | ".join(lc) + " |")
        mc.append("| " + " | ".join(mcc) + " |")
    note = ("Column headers give the mean delay in steps. The no-delay runs are none, demo-sync "
            "and random-sync from the 2-node set; full without delays is equivalent to none.")
    return ("**Final validation loss (change against no delay)**\n\n" + "\n".join(loss) +
            "\n\n**MC avg**\n\n" + "\n".join(mc) + "\n\n" + note)


def delay_sim_blocks(api, entity, project):
    by = delay_runs(api)
    tables = delay_sim_tables(by)
    print("\n" + tables, flush=True)
    blocks = [wr.MarkdownBlock(text=DELAY_SIM_TEXT), wr.MarkdownBlock(text=tables)]
    for method, base_name in DELAY_METHODS:
        names = [base_name] + [f"{method}-{k}" for k, _, _ in DELAY_KINDS]
        colors = {by[base_name].id: DELAY_COLORS["base"]}
        colors.update({by[f"{method}-{k}"].id: DELAY_COLORS[k] for k, _, _ in DELAY_KINDS})
        runset = wr.Runset(entity=entity, project=project, name=f"{method} with delays",
                           filters=[expr.Metric("Group").isin([DELAY_GROUP, DELAY_BASE_GROUP]),
                                    expr.Metric("Name").isin(names),
                                    expr.Tags().notin(EXCLUDED_TAGS)])
        panels = [
            wr.LinePlot(title=f"{method}: validation loss vs step", x="Step", y=["val/loss"],
                        range_y=(3.6, 5.0), title_y="Validation loss"),
            wr.LinePlot(title=f"{method}: training loss vs step", x="Step", y=["train/loss"],
                        range_y=(3.4, 5.5), smoothing_factor=0.8, title_y="Training loss"),
            wr.LinePlot(title=f"{method}: mean delay per logging window (steps)", x="Step",
                        y=["repl/mean_delay"], range_y=(0, 3.2)),
        ]
        blocks += [wr.H3(text=f"{method}: zero delay against each distribution"),
                   wr.PanelGrid(runsets=[runset], panels=panels, custom_run_colors=colors)]
    blocks.append(wr.P(text=f"wandb groups: {DELAY_GROUP} (delays), {DELAY_BASE_GROUP} (no delay)."))
    return blocks


LOCAL_GROUP = "olmo2-7b-delay-local-2n-20261217"
COMBINES = ["sum", "mean", "norm", "newest"]
FIXED = [("fixed1", "All 1 late"), ("fixed2", "All 2 late"), ("fixed3", "All 3 late")]
# Light shade for the mix, dark for bursty.
COMBINE_COLORS = {"sum": ("#6baed6", "#08519c"), "mean": ("#74c476", "#006d2c"),
                  "norm": ("#fd8d3c", "#a63603"), "newest": ("#f768a1", "#7a0177")}
FIXED_COLORS = {"fixed1": "#fdae6b", "fixed2": "#f16913", "fixed3": "#a63603"}

LOCAL_TEXT = """\
## Simulated delays, revised: only the other nodes' share is late

The first simulation held back each bucket's whole result, including the node's own share.
A real network only delays what comes from other nodes, so here each node applies its own
share at once and only the remote part (with 2 nodes, the other node's half) is d steps
late. A zero delay gives exactly the synchronous result. Distributions, model and settings
are the same as in the first simulation.

When delays vary, remote parts sent in different steps can arrive in the same step. Four
ways of combining them:

- **sum**: add them up (as in the first simulation).
- **mean**: average them, per entry, over the parts that touch that entry.
- **norm**: add them up, then scale the sum to the parts' mean norm.
- **newest**: per entry, keep only the most recently sent part; older ones are discarded.

With a fixed delay exactly one part arrives per step, so the combine mode only matters for
the mix and bursty.

**Findings**

1. **Delaying only the remote share cuts the cost of lateness by half or more.** With all
   results 3 steps late full ends 0.35 above none (0.90 in the first simulation), demo 0.14
   (0.89) and random 0.21 (0.50). The realistic mix costs full only 0.03 (0.14).
2. **sum is the best way to combine parts that arrive together.** For full and demo, mean
   and newest end above sum in every case, by 0.01-0.07; for random they make no
   difference. Averaging or
   discarding loses updates that are never sent again: for demo and random the sender has
   already removed them from its residual.
3. **demo degrades least as delays grow:** +0.10 at 1 step to +0.14 at 3, against +0.08 to
   +0.35 for full. A likely reason (not tested) is demo's residual, which keeps feeding fresh
   gradient into the node's own share every step.
4. **Bursty is no longer clearly worse than the mix.** With sum it ends 0.03 higher for full
   and 0.02 lower for demo. The penalty for bursts in the first simulation came mostly from
   delaying the node's own share.

**norm is pending.** Its first runs were invalid: the gradient buffers contain alignment
padding that belongs to no parameter and held leftover memory (up to 4e37, sometimes inf),
which dominated the bucket norm. The padding is now zeroed before replication and the norm
runs are rerunning. sum, mean and newest work entry by entry, so they were not affected.

MC avg (8 tasks, 500 examples each) follows the loss; differences under about 1.5 points are
noise. Caveats: one seed per run, so loss differences under about 0.02 may be noise; lr is
the one tuned without delay.
"""


def local_runs(api):
    """Runs of the revised simulation by name: the finished attempt where there are several,
    plus the zero-delay runs."""
    by = {}
    for r in backfill(api, LOCAL_GROUP):
        if r.state not in ("finished", "running"):
            continue
        if r.name not in by or r.state == "finished":
            by[r.name] = r
    base = {r.name: r for r in backfill(api, DELAY_BASE_GROUP)}
    for _, b in DELAY_METHODS:
        by[b] = base[b]
    return by


def _final(by, name):
    r = by.get(name)
    if r is None or r.state != "finished":
        return None
    return r.summary.get("final_val_loss")


def local_tables(by, first):
    """first: runs of the first simulation, by name."""
    row = lambda cells: "| " + " | ".join(cells) + " |"
    delta = lambda v, b: fmt(v - b, "+.2f") if v is not None and b is not None else "pending"
    cols = FIXED + [("mix", "Realistic mix"), ("bursty", "Bursty")]
    t1 = [row(["Method", "No delay"] + [label for _, label in cols]), "|" + "---|" * (len(cols) + 2)]
    for method, base_name in DELAY_METHODS:
        b = by[base_name].summary.get("final_val_loss")
        cells = [method, fmt(b, ".3f")]
        for kind, _ in cols:
            old = first[f"{method}-{kind}"].summary.get("final_val_loss")
            new = _final(by, f"{method}-{kind}" + ("" if kind.startswith("fixed") else "-sum"))
            cells.append(f"{delta(old, b)} → **{delta(new, b)}**")
        t1.append(row(cells))
    t2 = [row(["Method"] + [f"{d} {c}" for d in ("Mix", "Bursty") for c in COMBINES]),
          "|" + "---|" * (2 * len(COMBINES) + 1)]
    for method, base_name in DELAY_METHODS:
        b = by[base_name].summary.get("final_val_loss")
        cells = [method]
        for d in ("mix", "bursty"):
            for c in COMBINES:
                v = _final(by, f"{method}-{d}-{c}")
                cells.append(f"{fmt(v, '.3f')} ({delta(v, b)})" if v is not None else "pending")
        t2.append(row(cells))
    names = [k for k, _ in FIXED] + [f"{d}-{c}" for d in ("mix", "bursty") for c in COMBINES]
    t3 = [row(["Method", "No delay", "1 late", "2 late", "3 late"] +
              [f"{d} {c}" for d in ("Mix", "Bursty") for c in COMBINES]),
          "|" + "---|" * (len(names) + 2)]
    for method, base_name in DELAY_METHODS:
        cells = [method, fmt(by[base_name].summary.get("eval/mc_avg"), ".1f")]
        for n in names:
            r = by.get(f"{method}-{n}")
            mc = r.summary.get("eval/mc_avg") if r is not None and r.state == "finished" else None
            cells.append(fmt(mc, ".1f", missing="pending"))
        t3.append(row(cells))
    return ("**Final validation loss: change against no delay, first simulation → revised**\n\n"
            "Mix and bursty use sum in both.\n\n" + "\n".join(t1) +
            "\n\n**Final validation loss by combine mode (change against no delay)**\n\n" +
            "\n".join(t2) + "\n\n**MC avg, revised simulation**\n\n" + "\n".join(t3))


def local_blocks(api, entity, project):
    by = local_runs(api)
    first = delay_runs(api)
    tables = local_tables(by, first)
    print("\n" + tables, flush=True)
    blocks = [wr.MarkdownBlock(text=LOCAL_TEXT), wr.MarkdownBlock(text=tables)]
    groups = [LOCAL_GROUP, DELAY_BASE_GROUP]
    for method, base_name in DELAY_METHODS:
        fixed_names = [f"{method}-{k}" for k, _ in FIXED] + [f"{method}-mix-sum", f"{method}-bursty-sum"]
        comb_names = [f"{method}-{d}-{c}" for d in ("mix", "bursty") for c in COMBINES]
        colors = {by[base_name].id: DELAY_COLORS["base"]}
        for k in FIXED_COLORS:
            if f"{method}-{k}" in by:
                colors[by[f"{method}-{k}"].id] = FIXED_COLORS[k]
        for i, d in enumerate(("mix", "bursty")):
            for c in COMBINES:
                if f"{method}-{d}-{c}" in by:
                    colors[by[f"{method}-{d}-{c}"].id] = COMBINE_COLORS[c][i]
        filters = lambda names: [expr.Metric("Group").isin(groups),
                                 expr.Metric("Name").isin([base_name] + names),
                                 expr.Tags().notin(EXCLUDED_TAGS)]
        rs_fixed = wr.Runset(entity=entity, project=project, name=f"{method}: delays",
                             filters=filters(fixed_names))
        rs_comb = wr.Runset(entity=entity, project=project, name=f"{method}: combine modes",
                            filters=filters(comb_names))
        loss = lambda title: wr.LinePlot(title=title, x="Step", y=["val/loss"],
                                         range_y=(3.6, 4.6), title_y="Validation loss")
        blocks += [
            wr.H3(text=f"{method}: revised simulation"),
            wr.PanelGrid(runsets=[rs_fixed], custom_run_colors=colors, panels=[
                loss(f"{method}: validation loss, fixed delays and sum (black: no delay)")]),
            wr.PanelGrid(runsets=[rs_comb], custom_run_colors=colors, panels=[
                loss(f"{method}: validation loss by combine mode (light: mix, dark: bursty)")]),
        ]
    blocks.append(wr.P(text=f"wandb groups: {LOCAL_GROUP} (revised delays), "
                            f"{DELAY_BASE_GROUP} (no delay)."))
    return blocks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report-url", default=None)
    args = p.parse_args()

    api = wandb.Api(timeout=60)
    runs = backfill(api, GROUP) if not args.dry_run else [
        r for r in api.runs(PROJECT, filters={"group": GROUP}) if not set(r.tags) & set(EXCLUDED_TAGS)]
    by = {r.name: r for r in runs}
    reach_da = hours_to(loss_vs_hours(by["demo-async"]), by["none"].summary["final_val_loss"])
    res, tasks, delays = results_table(runs), tasks_table(runs), delay_table(runs)
    print(res, tasks, delays, f"reach_da={reach_da}", sep="\n\n", flush=True)
    if args.dry_run:
        return

    entity, project = PROJECT.split("/")
    colors = {r.id: run_color(r.name, "pretrain") for r in runs}

    def runset(name, async_only=False):
        filters = [expr.Metric("Group") == GROUP, expr.Tags().notin(EXCLUDED_TAGS)]
        if async_only:
            filters.append(expr.Tags().isin(["async"]))
        return wr.Runset(entity=entity, project=project, name=name, filters=filters)

    loss_range = (3.2, 5.0)
    results_panels = [
        wr.LinePlot(title="Validation loss vs training time (lower is better)",
                    x="perf/train_hours", y=["val/loss"], range_y=loss_range,
                    title_x="Training time (hours)", title_y="Validation loss"),
        wr.LinePlot(title="Training loss vs training time", x="perf/train_hours",
                    y=["train/loss"], range_y=loss_range, smoothing_factor=0.8,
                    title_x="Training time (hours)", title_y="Training loss"),
        wr.LinePlot(title="Validation loss vs step", x="Step", y=["val/loss"],
                    range_y=loss_range, title_y="Validation loss"),
        wr.LinePlot(title="Learning rate vs training time (schedule follows time)",
                    x="perf/train_hours", y=["train/lr"], title_x="Training time (hours)"),
        wr.BarPlot(title="Steps completed in 12 hours", metrics=[wr.SummaryMetric("final_step")],
                   orientation="h"),
        wr.BarPlot(title="Downstream accuracy (MC avg)", metrics=[wr.SummaryMetric("eval/mc_avg")],
                   orientation="h"),
    ]
    delay_panels = [
        wr.LinePlot(title="Share of bucket results applied one step late, per logging window",
                    x="Step", y=["repl/late_1_frac"], range_y=(0, 0.1)),
        wr.LinePlot(title="Share of bucket results applied on time, per logging window",
                    x="Step", y=["repl/fresh_frac"], range_y=(0.9, 1.0)),
        wr.BarPlot(title="Share of gradient elements applied one step late (whole run)",
                   metrics=[wr.SummaryMetric("repl_total/late_1_param_frac")], orientation="h"),
    ]
    blocks = [
        wr.MarkdownBlock(text=SUMMARY.format(reach_da=fmt(reach_da, ".1f"))),
        wr.TableOfContents(),
        wr.MarkdownBlock(text=SETUP),
        wr.H2(text="Results at equal training time"),
        wr.MarkdownBlock(text=res + "\n\n" + RESULTS_NOTE),
        wr.PanelGrid(runsets=[runset("12 h runs")], panels=results_panels, custom_run_colors=colors),
        wr.H3(text="Downstream accuracy per task"),
        wr.MarkdownBlock(text=tasks),
        wr.MarkdownBlock(text=DELAY_TEXT.format(delay_table=delays)),
        wr.PanelGrid(runsets=[runset("async runs", async_only=True)], panels=delay_panels,
                     custom_run_colors=colors),
        wr.MarkdownBlock(text=CAVEATS),
        wr.P(text=f"wandb group: {GROUP}."),
    ]
    blocks += sft_blocks(api, entity, project)
    blocks += delay_sim_blocks(api, entity, project)
    blocks += local_blocks(api, entity, project)
    if args.report_url:
        report = wr.Report.from_url(args.report_url)
        report.blocks = blocks
    else:
        report = wr.Report(entity=entity, project=project,
                           title="DeToNATION 7B: 12 hours on a slow network",
                           blocks=blocks, width="fluid")
    report.description = ("OLMo-2 7B on 8 nodes over TCP, every method given 12 hours of training: "
                          "loss, downstream accuracy and where async updates arrive late.")
    report.save()
    print(report.url)


if __name__ == "__main__":
    main()
