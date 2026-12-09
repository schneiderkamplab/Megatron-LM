"""Build (or update) the wandb report that presents the current DeToNATION results:
key findings, setup, and one section per experiment group with a results table
generated from the runs and plots of loss against training time.

    python wandb_dashboard.py --dry-run            # print the results tables only
    python wandb_dashboard.py                      # backfill summaries, create a report
    python wandb_dashboard.py --report-url URL     # ... and update that report instead

First fills in the run summary values the tables and plots use, for runs that
lack them: train_hours (summed training step time, without evaluation,
checkpointing and startup), final_train_loss (mean of the last 10 logged
train/loss values) and final_val_loss (from the history). Downstream scores
(eval/*) come from collect_evals.py.
"""

import argparse
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import wandb
import wandb_workspaces.expr as expr
import wandb_workspaces.reports.v2 as wr

PROJECT = "kuchenpferd-org/detonation-megatron"
BASE_TASKS = ["arc_e", "arc_c", "hswag", "piqa", "wino", "sciq", "boolq", "obqa", "lambada"]
SFT_TASKS = ["mmlu", "gsm8k", "ifeval"]
# Runs kept out of the report: superseded variants and incomplete attempts.
EXCLUDED_TAGS = ["adaptive-v1", "partial", "superseded", "eval-only"]


@dataclass
class Section:
    group: str
    heading: str
    description: str
    kind: str  # "pretrain", "sft" or "ablation"
    loss_range: Tuple[Optional[float], Optional[float]] = (None, None)
    has_evals: bool = True
    order: List[str] = field(default_factory=list)  # run names, in table order


ORDER = ["none", "demo-sync", "demo-async", "random-sync", "random-async"]
SECTIONS = [
    Section(
        "olmo2-7b-socket-sgd-8n-20261127",
        "1. Bandwidth-limited network (7B, 8 nodes, TCP)",
        "OLMo-2 7B pretrained from scratch on Dolma for 10k steps. Inter-node traffic goes "
        "over TCP sockets instead of RDMA, so communication is the bottleneck: the setting "
        "DeToNATION targets. Compare runs at equal training time.",
        "pretrain", loss_range=(3.3, 5.0),
        order=["none", "demo-sync-sgd", "demo-async-sgd", "random-sync-sgd", "random-async-sgd"],
    ),
    Section(
        "olmo2-7b-pretrain-sgd-2n-20261130",
        "2. Fast network (7B, 2 nodes, RDMA)",
        "The same pretraining on 2 nodes over the regular Slingshot interconnect, where "
        "communication is cheap. This isolates the per-step quality of each method.",
        "pretrain", loss_range=(3.4, 5.0), order=ORDER,
    ),
    Section(
        "olmo2-7b-sft-sgd-2n-20261130",
        "3. Supervised fine-tuning (7B, 2 nodes)",
        "Pretrained OLMo-2 7B fine-tuned on the Tulu 3 SFT mixture for 2k steps (lr 1e-5), "
        "loss on assistant tokens only. For reference: the base model scores MC avg 68.2 "
        "and IFEval 18.8; AllenAI's OLMo-2 7B SFT scores MC avg 71.8 and IFEval 61.6.",
        "sft", loss_range=(0.86, 0.95), order=ORDER,
    ),
    Section(
        "olmo2-1b-2n-paper-repro-sgd-20261130",
        "4. Paper setting (1B, 2 nodes)",
        "The DeToNATION paper's OLMo-2 1B setting: 10k steps, lr 4e-4, fast network. "
        "No downstream evaluation.",
        "pretrain", loss_range=(3.6, 5.0), has_evals=False, order=ORDER,
    ),
    Section(
        "olmo2-7b-ablation-2n-20261124",
        "5. Optimizer ablation: why sign + SGD (7B, 2 nodes, 3k steps)",
        "Short synchronous runs that chose the optimizer. full all-reduces the whole gradient "
        "like none, but applies the sign step. Every run applies the sign step unless named "
        "-nosign; -sgd runs use plain SGD (no momentum) after the sign, all others AdamW. At "
        "3k steps downstream scores are near chance, so only loss is shown.",
        "ablation", loss_range=(4.0, 7.5), has_evals=False,
        order=["none", "full-sync", "full-sync-nosign", "full-sync-sgd-lr3e-4",
               "demo-sync", "demo-sync-nosign", "demo-sync-sgd-lr1e-4", "demo-sync-sgd-lr3e-4",
               "demo-sync-sgd-lr1e-3", "random-sync", "random-sync-nosign",
               "random-sync-sgd-lr3e-4"],
    ),
]

# Key findings at the top of the report. Every number here is in a section's table.
FINDINGS = """\
## Key findings

1. **On a bandwidth-limited network, demo matches uncompressed training in a fraction of
   the time** (section 1). demo-async reaches val loss 3.442 in 7.3 h; none needs 18.6 h for
   that loss and ends at 3.434 after 20.8 h. demo-sync ends below none (3.427) in 10.8 h.
   At equal training time demo-async is ahead by 0.39 (3.442 vs none's 3.827 at 7.3 h).
   Downstream accuracy is level: MC avg 45.0-45.8 vs 45.7.
2. **Async costs almost nothing.** demo-async ends 0.015 above demo-sync in two thirds of the
   time; random-async and random-sync end within 0.004 of each other.
3. **random is the cheapest per step but trails in quality**: 0.29 above none after 10k
   steps on the slow network, and 0.44 on the fast one. It still reaches its loss 1.6x
   sooner than none on the slow network (5.7 h vs 9.2 h).
4. **On a fast network, compression does not pay off** (sections 2 and 4). There, none is as
   fast or faster per step (7B: 2.0 s vs 2.3-2.4 s for demo; 1B: 0.47 s vs 0.64-0.69 s),
   and demo ends 0.11-0.15 above none after the same number of steps.
5. **Fine-tuning works with the same setup** (section 3). demo ends within 0.005 of none's
   val loss; its MC avg is within noise of none's (69.6-70.8 vs 70.8) and its GSM8K
   (71.2-72.8 vs 66.8) and IFEval (46.4-50.8 vs 41.6) are higher. random ends 0.015 above
   none with MC avg 70.5-71.1.
6. **The optimizer is what makes compression work** (section 5). With AdamW after the sign
   step, demo ends 1.86 above none at 3k steps; with plain SGD, 0.19. The SGD learning rate
   matters little (1e-4 to 1e-3 within 0.17), and dropping the sign step makes demo and
   random worse.

**Caveats.** Every result is a single seed. The 8-node runs have a 4x larger global batch
than the 2-node runs, which may explain part of why demo closes its per-step gap to none
there (-0.007 vs +0.11); we have not separated the two effects. The slow network is RCCL
over TCP on the same machines, and its bandwidth has not been measured.
"""

SETUP = """\
## Setup

Megatron-FSDP shards each model across the 8 GPUs of a node and replicates it across nodes.
The replicator decides how gradients are exchanged between nodes:

| Method | What each node sends per step | Optimizer |
|---|---|---|
| **none** | The full gradient (native all-reduce) | AdamW |
| **demo** | Top-1 DCT coefficient per 32-element chunk of its residual (1/32), all-gathered | Sign step, then plain SGD |
| **random** | A seeded random 1/16 of its residual, all-reduced | Sign step, then plain SGD |

demo and random accumulate what they do not send in a residual (`delta = 0.999 * delta + lr * grad`),
which acts as momentum; the optimizer sees the sign of the replicated update. **sync** waits for
each step's exchange; **async** applies whatever has arrived when the step's gradients are ready
and the rest in a later step (demo at most 1 step late, random at most 4).

All runs: seed 0, the same data order, cosine schedule with 4% warmup (3% for SFT), lr 3e-4
unless noted. **Training time** is the summed step time, without evaluation, checkpointing and
startup. **MC avg** is the mean accuracy over 8 multiple-choice tasks on their first 500
examples each, so differences under 2-3 points are noise. Colours: grey none, orange demo,
pink random; dark sync, light async.
"""

# One hue per replicator; sync dark, async light, ablation variants in between.
HUES = {
    "none": ("#4d4d4d", "#4d4d4d", "#4d4d4d", "#4d4d4d"),
    "full": ("#1f5fbf", "#86b4ec", "#3f8fd9", "#0b2f66"),
    "demo": ("#d46a00", "#f5b766", "#ec9a3a", "#7a3d00"),
    "random": ("#b0175a", "#ef8fb5", "#d9548c", "#5e0b30"),
}


def run_color(name: str, kind: str) -> str:
    sync, async_, nosign, sgd = HUES.get(name.split("-")[0], HUES["none"])
    if "async" in name:
        return async_
    if kind == "ablation":
        if "-sgd" in name:
            return sgd
        if "nosign" in name:
            return nosign
    return sync


def backfill(api, group: str) -> list:
    """Fill in the summary values the report uses; return the group's runs."""
    runs = [r for r in api.runs(PROJECT, filters={"group": group})
            if not set(r.tags) & set(EXCLUDED_TAGS)]
    for run in runs:
        if run.state == "running":
            continue
        updates = {}
        if run.summary.get("train_hours") is None:
            interval = run.config.get("log_interval", 10)
            times = [row["perf/step_time_sec"] for row in
                     run.scan_history(keys=["perf/step_time_sec"]) if row["perf/step_time_sec"]]
            if times:
                updates["train_hours"] = sum(times) * interval / 3600
        if run.summary.get("final_train_loss") is None:
            losses = [row["train/loss"] for row in run.scan_history(keys=["train/loss"])
                      if row["train/loss"] is not None]
            if losses:
                updates["final_train_loss"] = sum(losses[-10:]) / len(losses[-10:])
        if run.summary.get("final_val_loss") is None:
            vals = [row["val/loss"] for row in run.scan_history(keys=["val/loss"])
                    if row["val/loss"] is not None]
            if vals:
                updates["final_val_loss"] = vals[-1]
        if updates:
            for key, value in updates.items():
                run.summary[key] = value
            run.summary.update()
            print(f"{group}/{run.name}: {updates}")
    return runs


def loss_vs_hours(run) -> List[Tuple[float, float]]:
    """(training hours, val loss) points of a run's validation curve."""
    hours = {row["_step"]: row["perf/train_hours"]
             for row in run.scan_history(keys=["_step", "perf/train_hours"])
             if row["perf/train_hours"] is not None}
    hours[0] = 0.0
    return sorted((hours[row["_step"]], row["val/loss"])
                  for row in run.scan_history(keys=["_step", "val/loss"])
                  if row["val/loss"] is not None and row["_step"] in hours)


def loss_at(curve, h: float) -> Optional[float]:
    """Linearly interpolated val loss at h hours, or None past the end of the curve."""
    for (h0, l0), (h1, l1) in zip(curve, curve[1:]):
        if h0 <= h <= h1:
            return l0 + (l1 - l0) * (h - h0) / (h1 - h0) if h1 > h0 else l1
    return None


def hours_to(curve, loss: float) -> Optional[float]:
    """Interpolated training hours at which the curve first reaches loss, or None."""
    for (h0, l0), (h1, l1) in zip(curve, curve[1:]):
        if l1 <= loss:
            return h0 + (h1 - h0) * (l0 - loss) / (l0 - l1) if l0 > l1 else h1
    return None


def fmt(value, spec=".2f", missing="–"):
    return missing if value is None else format(value, spec)


def results_table(section: Section, runs: list) -> str:
    by_name = {r.name: r for r in runs}
    names = [n for n in section.order if n in by_name]
    none = by_name.get("none")
    base = none.summary.get("final_val_loss") if none else None
    if section.kind == "ablation":
        rows = ["| Run | Sign | Optimizer | Final val loss | vs none |", "|---|---|---|---|---|"]
        for n in names:
            r = by_name[n]
            v = r.summary.get("final_val_loss")
            sign = "–" if n == "none" else ("no" if "nosign" in n else "yes")
            opt = r.config.get("optimizer") or "adamw"
            if "-lr" in n:
                opt += f" (lr {n.rsplit('-lr', 1)[1]})"
            delta = (fmt(v - base, "+.3f") if v is not None and base is not None and n != "none"
                     else "–")
            rows.append(f"| {n} | {sign} | {opt} | {fmt(v, '.3f')} | {delta} |")
        return "\n".join(rows)

    none_curve = loss_vs_hours(none) if none else []
    head = ["Run", "s/step", "Training time (h)", "Final val loss", "vs none"]
    if section.kind == "pretrain":
        head += ["none's loss at the same time", "Time none needs for this loss (h)"]
    if section.has_evals:
        head += ["MC avg"] + (["MMLU", "GSM8K", "IFEval"] if section.kind == "sft" else [])
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n in names:
        r = by_name[n]
        s = r.summary
        v, h = s.get("final_val_loss"), s.get("train_hours")
        cells = [n, fmt(s.get("median_step_time_sec")), fmt(h, ".1f"), fmt(v, ".3f"),
                 fmt(v - base, "+.3f") if v is not None and base is not None and n != "none"
                 else "–"]
        if section.kind == "pretrain":
            same = loss_at(none_curve, h) if n != "none" and h is not None else None
            reach = hours_to(none_curve, v) if n != "none" and v is not None else None
            cells += [fmt(same, ".3f", "– (past none's end)" if n != "none" else "–"),
                      fmt(reach, ".1f", "never" if n != "none" else "–")]
        if section.has_evals:
            cells += [fmt(s.get("eval/mc_avg"), ".1f")]
            if section.kind == "sft":
                cells += [fmt(s.get(f"eval/{t}"), ".1f") for t in SFT_TASKS]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def section_blocks(section: Section, runs: list) -> list:
    entity, project = PROJECT.split("/")
    runset = wr.Runset(
        entity=entity, project=project, name=section.heading,
        filters=[expr.Metric("Group") == section.group, expr.Tags().notin(EXCLUDED_TAGS)],
    )
    colors = {run.id: run_color(run.name, section.kind) for run in runs}
    panels = []
    if section.kind != "ablation":
        panels.append(wr.LinePlot(
            title="Validation loss vs training time (lower left is better)",
            x="perf/train_hours", y=["val/loss"], range_y=section.loss_range,
            title_x="Training time (hours)", title_y="Validation loss"))
    panels.append(wr.LinePlot(title="Validation loss vs step", x="Step", y=["val/loss"],
                              range_y=section.loss_range, title_y="Validation loss"))
    if section.has_evals:
        mc = wr.SummaryMetric("eval/mc_avg")
        panels.append(wr.ScatterPlot(title="Downstream accuracy vs training time "
                                     "(upper left is better)",
                                     x=wr.SummaryMetric("train_hours"), y=mc))
        metrics = [mc] + ([wr.SummaryMetric(f"eval/{t}") for t in SFT_TASKS]
                          if section.kind == "sft" else [])
        panels.append(wr.BarPlot(title="Downstream accuracy", metrics=metrics,
                                 orientation="h"))
    return [
        wr.H2(text=section.heading),
        wr.P(text=f"{section.description} wandb group: {section.group}."),
        wr.MarkdownBlock(text=results_table(section, runs)),
        wr.PanelGrid(runsets=[runset], panels=panels, custom_run_colors=colors),
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--report-url", default=None, help="update this report instead of creating one")
    p.add_argument("--dry-run", action="store_true", help="print the results tables, save nothing")
    args = p.parse_args()

    api = wandb.Api(timeout=60)
    sections = [(s, backfill(api, s.group) if not args.dry_run else
                 [r for r in api.runs(PROJECT, filters={"group": s.group})
                  if not set(r.tags) & set(EXCLUDED_TAGS)]) for s in SECTIONS]
    if args.dry_run:
        for section, runs in sections:
            print(f"\n## {section.heading}\n{results_table(section, runs)}", flush=True)
        return

    blocks = [wr.MarkdownBlock(text=FINDINGS), wr.TableOfContents(), wr.MarkdownBlock(text=SETUP)]
    for section, runs in sections:
        blocks += section_blocks(section, runs)

    entity, project = PROJECT.split("/")
    if args.report_url:
        report = wr.Report.from_url(args.report_url)
        report.blocks = blocks
    else:
        report = wr.Report(entity=entity, project=project, title="DeToNATION 7B overview",
                           blocks=blocks, width="fluid")
    report.description = ("DeToNATION with sign + SGD: loss, training time and downstream "
                          "accuracy against uncompressed training.")
    report.save()
    print(report.url)


if __name__ == "__main__":
    main()
