"""wandb report "DeToNATION 7B: adaptive node weights (phase A)".

Receive-side node weights on 4 nodes with one slow and one noisy node: uniform, oracle,
rule-based and learned weights for demo (all_gather), random (all_reduce) and random
(all_gather), the healthy control, and the second seed. Tables are generated from the
runs in the group; the second-seed section fills in once those runs have finished.

Run from this directory, with wandb and wandb_workspaces installed:

    python wandb_report_adaptive.py --dry-run            # print the tables only
    python wandb_report_adaptive.py                      # create a new report
    python wandb_report_adaptive.py --report-url URL     # replace an existing report's contents
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import wandb
import wandb_workspaces.expr as expr
import wandb_workspaces.reports.v2 as wr

from wandb_dashboard import EXCLUDED_TAGS, PROJECT, backfill, fmt

GROUP = "olmo2-7b-adaptive-4n-20261218"
METHODS = [("demo", "demo, all_gather"), ("random-ar", "random, all_reduce"),
           ("random-ag", "random, all_gather")]
MIXED_WEIGHTS = [("uniform", "uniform"), ("oracle-v2", "oracle"), ("rule-v2", "rule-based"),
                 ("learned", "learned, first version"), ("learned-v2", "learned")]
HEALTHY_WEIGHTS = [("uniform", "uniform"), ("rule", "rule-based"), ("learned", "learned")]
COLORS = {"uniform": "#4d4d4d", "oracle": "#000000", "rule": "#1f5fbf",
          "learned-v1": "#f5b766", "learned": "#d46a00"}


def color(name: str) -> str:
    if "learned" in name:
        return COLORS["learned"] if ("-v2" in name or name.startswith("healthy")) else COLORS["learned-v1"]
    for key in ("oracle", "rule", "uniform"):
        if key in name:
            return COLORS[key]
    return "#999999"


def finished(runs):
    return {r.name: r for r in runs if r.state == "finished"}


def table(by, scenario, weights):
    head = ["Weights"] + [label for _, label in METHODS]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key, label in weights:
        cells = [label]
        for method, _ in METHODS:
            run = by.get(f"{scenario}-{method}-{key}")
            base = by.get(f"{scenario}-{method}-uniform")
            if run is None:
                cells.append("–")
                continue
            s = run.summary
            v = s.get("final_val_loss")
            cell = fmt(v, ".3f")
            if key != "uniform" and base is not None and v is not None:
                cell += f" ({v - base.summary['final_val_loss']:+.3f})"
            cell += f" / {fmt(s.get('eval/mc_avg'), '.1f')}"
            cells.append(cell)
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def seed_table(by):
    rows = ["| Method | Weights | Seed 0 | Seed 1 | Mean | Rule-based − uniform (per seed) |",
            "|---|---|---|---|---|---|"]
    complete = True
    for method, label in METHODS[:2]:
        diffs = {}
        for key, wlabel in (("uniform", "uniform"), ("rule-v2", "rule-based")):
            r0, r1 = by.get(f"mixed-{method}-{key}"), by.get(f"mixed-{method}-{key}-s1")
            v0 = r0.summary.get("final_val_loss") if r0 else None
            v1 = r1.summary.get("final_val_loss") if r1 else None
            complete &= v1 is not None
            diffs[key] = (v0, v1)
            mean = (v0 + v1) / 2 if v0 is not None and v1 is not None else None
            diff = "–"
            if key == "rule-v2":
                d = [None if a is None or b is None else a - b
                     for a, b in zip(diffs["rule-v2"], diffs["uniform"])]
                diff = " / ".join(fmt(x, "+.3f") for x in d)
            rows.append(f"| {label} | {wlabel} | {fmt(v0, '.3f')} | {fmt(v1, '.3f')} | "
                        f"{fmt(mean, '.3f')} | {diff} |")
    return "\n".join(rows), complete


SUMMARY = """\
## Summary

First step towards a heterogeneous training network: each node weights the other nodes'
contributions by their quality and lateness, with the weights set by a rule or learned
online. OLMo-2 7B on 4 nodes; one node is slow (its contributions arrive 3 steps late) and
one is noisy (it trains on 1/8 of its tokens). One seed unless noted.

1. **Excluding the slow and noisy nodes (oracle) is worse than keeping them, for every
   method.** Their data is worth more than the harm from staleness or noise, so
   down-weighting can only gain a little, and only when it is mild. With random over
   all_reduce the oracle does not converge at all (see below).
2. **Rule-based weights help with random over all_reduce (−0.052) and slightly with demo
   (−0.020), at almost no cost when all nodes are healthy (≤ 0.005).** This is the most
   promising setting; a second seed checks it.
3. **Weights that differ per receiving node hurt random over all_gather, even with healthy
   nodes (about +0.045).** When nodes weight each other differently they apply different
   updates and their model copies drift apart; random is more sensitive to this than demo.
4. **The first learned weights found the slow and noisy nodes within ~1000 steps, then
   drifted back to uniform** as the gradients' agreement faded. Comparing nodes relative to
   each other (the revised version) keeps them apart, but the learned signal is then noisy
   with random over all_gather. The best random all_gather result (−0.069) is the first
   version, which in effect down-weighted early and returned to uniform later.
5. **Downstream accuracy does not separate any adaptive setting from uniform**; only the
   oracle is clearly lower.
"""

SETUP = """\
## Setup

- **Model and data**: OLMo-2 7B from scratch on Dolma, 10,000 steps of 32 sequences of 2048
  tokens, peak lr 3e-4 (4% warmup, cosine decay), sign step then plain SGD.
- **Hardware**: 4 LUMI-G nodes on the fast network. Megatron-FSDP shards the model within a
  node and replicates it across nodes; the replicator handles inter-node traffic.
- **Mixed scenario**: node 2 is **slow**: what it sends reaches the others 3 steps late, and
  what they send reaches it 3 steps late (simulated; a node's own contribution is never
  late). Node 3 is **noisy**: its loss uses a random 1/8 of its tokens. The **healthy**
  scenario has 4 equal nodes and is the control for what adaptive weights cost.

| Method | What each node sends per step | How weights apply |
|---|---|---|
| **demo, all_gather** | Top-1 DCT coefficient per 32-element chunk | Each node weights each sender; each coefficient is the weighted mean over the nodes that sent it |
| **random, all_reduce** | A seeded random 1/16 of the residual, summed | One shared set of weights: each node scales what it sends. Cannot see lateness: the sum waits for the slowest node |
| **random, all_gather** | The same values, gathered | Each node weights each sender |

| Weights | How they are set |
|---|---|
| **uniform** | All 1: today's methods |
| **oracle** | Slow and noisy node 0, the rest share the weight (knows the answer) |
| **rule-based** | Agreement of each node's gradient with the others' (cosine on a fixed 0.1% probe of the gradient), averaged over time; with per-node weights, down-weighted by 0.5 per step of lateness |
| **learned** | Online gradient step on the weights: how well a node's gradient applied at step t agrees with the others' gradients at step t+1 (an estimate of how the weight affects the next loss) |

Weights are 4 × softmax of per-node scores, so uniform is 1 each. **Revised version**
(names ending in `-v2`, and all healthy runs): the per-step signals are standardized
across nodes, so a node's weight depends on how it compares with the others, not on how
large the signals are; and with per-node weights a node's own contribution keeps weight 1
while the other three share 3. The first learned version used the raw signals.

**Results cells**: final val loss (change against uniform) / MC avg, the mean accuracy over
8 multiple-choice tasks on their first 500 examples each, where differences under 2–3
points are noise. Colours: grey uniform, black oracle, blue rule-based, orange learned
(light: first version).
"""

WEIGHTS_TEXT = """\
## How the weights moved

Weights node 0 gives the slow node (2) and the noisy node (3); with all_reduce every node
holds the same weights. With per-node weights, the second row of plots shows what the slow
node itself gives the others: under the first learned version it gave every other node
nearly 0 for the first half (everything reaches it late), which the revision fixes.
"""

ORACLE_TEXT = """\
## Why the all_reduce oracle fails

With random over all_reduce, the sum waits for the slowest node, so each node applies its
own share at once and the others' 3 steps later, whatever the weights. With the slow and
noisy nodes at weight 0, each healthy node's own fresh share is as large as the one stale
share from the other healthy node, so the sign step follows each node's own noise and the
model copies drift apart: val loss falls to 6.5 by step 2,500, then rises to 7.75. A weight
of 0 does not remove the slow node's delay; that has to happen on the sending side (the
next phase).
"""

CAVEATS = """\
## Caveats

- One seed, except the second-seed check above. In the healthy runs, small weight changes
  alone moved the final loss by about 0.005 with demo and all_reduce.
- Lateness and noise are simulated on LUMI's fast network: lateness as whole steps, noise as
  fewer tokens. A real slow link also costs step time, which is not modelled here.
- One run (healthy, random all_reduce, learned) stopped at step 1,469 with a non-finite
  loss, with normal weights until then. Likely cause: an infinite gradient value in the
  probe, which the sign step tolerates but which made the agreement score NaN. Non-finite
  signals are now skipped and counted; the rerun shown here never hit one.
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report-url", default=None)
    args = p.parse_args()

    api = wandb.Api(timeout=60)
    runs = backfill(api, GROUP) if not args.dry_run else [
        r for r in api.runs(PROJECT, filters={"group": GROUP})
        if not set(r.tags) & set(EXCLUDED_TAGS)]
    by = finished(runs)
    mixed, healthy = table(by, "mixed", MIXED_WEIGHTS), table(by, "healthy", HEALTHY_WEIGHTS)
    seeds, seeds_done = seed_table(by)
    print(mixed, healthy, seeds, f"second seed complete: {seeds_done}", sep="\n\n", flush=True)
    if args.dry_run:
        return

    entity, project = PROJECT.split("/")
    colors = {r.id: color(r.name) for r in runs}

    def runset(title, names):
        return wr.Runset(entity=entity, project=project, name=title,
                         filters=[expr.Metric("Group") == GROUP,
                                  expr.Tags().notin(EXCLUDED_TAGS),
                                  expr.Metric("Name").isin(names)])

    def grid(title, names, panels):
        return wr.PanelGrid(runsets=[runset(title, names)], panels=panels,
                            custom_run_colors=colors)

    loss_range = (3.5, 5.0)

    def loss_panels(range_y=loss_range):
        return [
            wr.LinePlot(title="Validation loss (lower is better)", x="Step", y=["val/loss"],
                        range_y=range_y, title_y="Validation loss"),
            wr.LinePlot(title="Training loss", x="Step", y=["train/loss"], range_y=range_y,
                        smoothing_factor=0.8, title_y="Training loss"),
            wr.BarPlot(title="Final validation loss", metrics=[wr.SummaryMetric("final_val_loss")],
                       orientation="h"),
            wr.BarPlot(title="Downstream accuracy (MC avg)",
                       metrics=[wr.SummaryMetric("eval/mc_avg")], orientation="h"),
        ]

    def weight_panels(per_receiver):
        panels = [
            wr.LinePlot(title="Weight of the slow node (2), at node 0", x="Step",
                        y=["adapt/w_2"], range_y=(0, 3), smoothing_factor=0.6),
            wr.LinePlot(title="Weight of the noisy node (3), at node 0", x="Step",
                        y=["adapt/w_3"], range_y=(0, 3), smoothing_factor=0.6),
        ]
        if per_receiver:
            panels += [
                wr.LinePlot(title="Weight the slow node gives node 0", x="Step",
                            y=["adapt/w_2_0"], range_y=(0, 4), smoothing_factor=0.6),
                wr.LinePlot(title="Weight the slow node gives the noisy node", x="Step",
                            y=["adapt/w_2_3"], range_y=(0, 4), smoothing_factor=0.6),
            ]
        return panels

    blocks = [
        wr.MarkdownBlock(text=SUMMARY),
        wr.TableOfContents(),
        wr.MarkdownBlock(text=SETUP),
        wr.H2(text="Results: slow and noisy node"),
        wr.MarkdownBlock(text=mixed),
    ]
    for method, label in METHODS:
        names = [f"mixed-{method}-{k}" for k, _ in MIXED_WEIGHTS]
        rng = (3.5, 8.0) if method == "random-ar" else loss_range
        blocks += [wr.H3(text=label), grid(label, names, loss_panels(rng))]
    blocks += [wr.MarkdownBlock(text=WEIGHTS_TEXT)]
    for method, label in METHODS:
        names = [f"mixed-{method}-{k}" for k, _ in MIXED_WEIGHTS if k != "uniform"]
        blocks += [wr.H3(text=f"Weights: {label}"),
                   grid(f"{label} weights", names, weight_panels(method != "random-ar"))]
    blocks += [wr.MarkdownBlock(text=ORACLE_TEXT),
               wr.H2(text="Control: all nodes healthy"),
               wr.MarkdownBlock(text=healthy + "\n\nWith equal nodes there is nothing to find, "
                                "so any change against uniform is the cost of adaptive weights.")]
    for method, label in METHODS:
        names = [f"healthy-{method}-{k}" for k, _ in HEALTHY_WEIGHTS]
        blocks += [wr.H3(text=f"Healthy: {label}"),
                   grid(f"healthy {label}", names,
                        loss_panels((3.2, 5.0)) + weight_panels(False)[:2])]
    seed_note = ("" if seeds_done else
                 "\n\nThe second-seed runs are still in progress; this table fills in when "
                 "they finish.")
    blocks += [wr.H2(text="Second seed"),
               wr.MarkdownBlock(text="Does rule-based weighting's gain hold with another seed "
                                "(model initialization and data order)? Mixed scenario, demo "
                                "and random over all_reduce.\n\n" + seeds + seed_note)]
    seed_names = [f"mixed-{m}-{k}{s}" for m, _ in METHODS[:2] for k in ("uniform", "rule-v2")
                  for s in ("", "-s1")]
    blocks += [grid("second seed", seed_names, loss_panels()[:1] + loss_panels()[2:3]),
               wr.MarkdownBlock(text=CAVEATS),
               wr.P(text=f"wandb group: {GROUP}.")]

    if args.report_url:
        report = wr.Report.from_url(args.report_url)
        report.blocks = blocks
    else:
        report = wr.Report(entity=entity, project=project,
                           title="DeToNATION 7B: adaptive node weights (phase A)",
                           blocks=blocks, width="fluid")
    report.description = ("4 nodes, one slow and one noisy: uniform, oracle, rule-based and "
                          "learned node weights for demo and random, with a healthy control.")
    report.save()
    print(report.url)


if __name__ == "__main__":
    main()
