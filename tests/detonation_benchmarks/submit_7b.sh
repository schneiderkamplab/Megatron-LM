#!/bin/bash
# OLMo2-7B versions of the 1B experiments, synchronous and async only:
#
#   EXPERIMENT=pretrain  from scratch on Dolma, 2 nodes, 10k steps (paper setting)
#   EXPERIMENT=sft       pretrained OLMo-2-1124-7B on the Tulu 3 mixture, 2 nodes, 2k steps
#   EXPERIMENT=socket    from scratch on Dolma, 8 nodes, inter-node traffic over TCP
#   EXPERIMENT=ablation  pretrain for 3k steps: sign step and optimizer variants
#   EXPERIMENT=socket-sgd  socket, with demo and random on plain SGD after the sign
#   EXPERIMENT=sft-socket  SFT on the full Tulu 3 mixture, 8 nodes over TCP, one epoch
#   EXPERIMENT=pretrain-socket-12h  socket pretraining for 12 h of training time each
#   EXPERIMENT=sft-socket-4h  sft-socket for 4 h of training time each
#   EXPERIMENT=delay     pretrain with simulated delays: every bucket's result is
#                        applied a sampled number of steps late (no network effect)
#   EXPERIMENT=delay-local  delay, but only the part from other nodes is late (the
#                        node's own share applies at once), with each way of
#                        combining parts that arrive in the same step
#   EXPERIMENT=adaptive  pretrain on 4 nodes with adaptive node weights
#                        (replicators/adaptive.py); STAGE=1 or 2 (see below)
#
# Time-limited runs stop after the given training time (step time, without
# evaluation and checkpointing) and schedule the learning rate over that time,
# so every method gets a complete warmup and decay.
#
#   EXPERIMENT=pretrain tests/detonation_benchmarks/submit_7b.sh
#
# Every run saves its final model and queues a quick downstream evaluation
# (eval_lm.sbatch; SUITE=base for pretraining, SUITE=sft for SFT) that starts
# once training succeeds. Must be run from the repository root on a LUMI
# login node.

set -euo pipefail

EXPERIMENT=${EXPERIMENT:?EXPERIMENT must be pretrain, sft, socket, socket-sgd, ablation, sft-socket, pretrain-socket-12h, sft-socket-4h, delay, delay-local or adaptive}
PARTITION=${PARTITION:-standard-g}
MODEL=allenai/OLMo-2-1124-7B
WANDB_ENTITY=${WANDB_ENTITY:-kuchenpferd-org}
DOLMA=/scratch/project_465002606/frommoge/data/dolma_v1_6_sample/dolma_v1_6_sample_olmo2.bin
TULU=/scratch/project_465002606/frommoge/data/tulu3_sft/tulu3_olmo2
# The whole mixture, for the 8-node SFT runs (prepare_sft.py --examples -1).
TULU_FULL=/scratch/project_465002606/frommoge/data/tulu3_sft/tulu3_olmo2_full
EXPORT_EXTRA=""

case "$EXPERIMENT" in
    pretrain|delay|delay-local)
        NODES=2 TIME=14:00:00 SUITE=base
        BASE="--model $MODEL --data $DOLMA --train-iters 10000 --lr 3e-4 --warmup-frac 0.04"
        ;;
    adaptive)
        NODES=4 TIME=14:00:00 SUITE=base
        BASE="--model $MODEL --data $DOLMA --train-iters 10000 --lr 3e-4 --warmup-frac 0.04"
        ;;
    sft)
        NODES=2 TIME=4:00:00 SUITE=sft
        VAL_TOKENS=$(python3 -c "import json; print(json.load(open('$TULU.json'))['val_tokens'])")
        BASE="--model $MODEL --init-pretrained --data $TULU.bin --loss-mask $TULU.mask"
        BASE="$BASE --val-tokens $VAL_TOKENS --train-iters 2000 --lr ${SFT_LR:-1e-5}"
        BASE="$BASE --warmup-frac 0.03 --eval-interval 100"
        ;;
    socket|socket-sgd)
        NODES=8 TIME=40:00:00 SUITE=base EXPORT_EXTRA=",NCCL_NET=Socket"
        BASE="--model $MODEL --data $DOLMA --train-iters 10000 --lr 3e-4 --warmup-frac 0.04"
        BASE="$BASE --local-metrics"
        RESUMABLE=1
        ;;
    pretrain-socket-12h)
        NODES=8 TIME=15:00:00 SUITE=base EXPORT_EXTRA=",NCCL_NET=Socket" RESUMABLE=1
        BASE="--model $MODEL --data $DOLMA --train-iters 1000000 --time-budget-hours 12"
        BASE="$BASE --lr 3e-4 --warmup-frac 0.04 --local-metrics"
        ;;
    sft-socket|sft-socket-4h)
        NODES=8 SUITE=sft EXPORT_EXTRA=",NCCL_NET=Socket" RESUMABLE=1
        read -r VAL_TOKENS TRAIN_TOKENS < <(python3 -c "import json; m = json.load(open('$TULU_FULL.json')); print(m['val_tokens'], m['tokens'] - m['val_tokens'])")
        BASE="--model $MODEL --init-pretrained --data $TULU_FULL.bin --loss-mask $TULU_FULL.mask"
        BASE="$BASE --val-tokens $VAL_TOKENS --lr ${SFT_LR:-1e-5} --warmup-frac 0.03"
        BASE="$BASE --eval-interval 100 --local-metrics"
        if [ "$EXPERIMENT" = sft-socket ]; then
            # One epoch of the training tokens (2048-token sequences, one per GPU).
            TIME=14:00:00
            BASE="$BASE --train-iters $((TRAIN_TOKENS / (NODES * 8 * 2048)))"
        else
            TIME=6:00:00
            BASE="$BASE --train-iters 1000000 --time-budget-hours 4"
        fi
        ;;
    ablation)
        # Sign step and optimizer ablation: the pretrain setting shortened to 3k steps.
        NODES=2 TIME=5:00:00 SUITE=base
        BASE="--model $MODEL --data $DOLMA --train-iters 3000 --lr 3e-4 --warmup-frac 0.04"
        ;;
    *)
        echo "unknown EXPERIMENT=$EXPERIMENT" >&2
        exit 1
        ;;
esac

GROUP=${GROUP:-olmo2-7b-$EXPERIMENT-${NODES}n-$(date +%Y%m%d)}
LOG_DIR=${LOG_DIR:-../logs/$GROUP}
WANDB_DIR=${WANDB_DIR:-$(cd .. && pwd)/runs/$GROUP}
CKPT_ROOT=${CKPT_ROOT:-/scratch/project_465002606/frommoge/checkpoints/$GROUP}
BASE="$BASE --seed ${SEED:-0} --wandb-entity $WANDB_ENTITY --wandb-group $GROUP"

# Async: results that have arrived when the step's gradients are ready on the
# GPU apply in that step, the rest later. WAIT_MS optionally waits longer for
# late results (runs with a non-zero wait are named e.g. full-async-w200).
# Older runs named *-adaptive / *-adaptive-w1000 (tag adaptive-v1) used a
# superseded cutoff: up to 200 or 1000 ms of CPU-time polling.
WAIT_MS=${WAIT_MS:-0}
WSUFFIX=""
[ "$WAIT_MS" = "0" ] || WSUFFIX="-w$WAIT_MS"
# Demo and random with the sign train with plain SGD (train_lm.py's default).
DEMO="--strategy demo --topk 1 --chunk 32 --sign"
RAND="--strategy random --rate 0.0625 --sign"
FULL="--strategy full --sign"
# name | flags | tag
RUNS=(
    "none|--strategy none|baseline"
    "full-sync|$FULL --max-delay 0|sync"
    "full-async$WSUFFIX|$FULL --wait-ms $WAIT_MS|async"
    "demo-sync|$DEMO --max-delay 0|sync"
    "demo-async$WSUFFIX|$DEMO --wait-ms $WAIT_MS|async"
    "random-sync|$RAND --max-delay 0|sync"
    "random-async$WSUFFIX|$RAND --wait-ms $WAIT_MS|async"
)
if [ "$EXPERIMENT" = ablation ]; then
    # Synchronous only. -nosign: AdamW on the replicated gradient itself.
    # -sgd: plain SGD (no momentum) on the sign, the reference DeMo/DeToNATION
    # update, where the replicator's decaying residual is the only momentum.
    # SGD is now train_lm.py's default for demo and random with the sign, so
    # their AdamW rows name it explicitly.
    SGD="--optimizer sgd"
    ADAMW="--optimizer adamw"
    RUNS=(
        "none|--strategy none|baseline"
        "full-sync|$FULL --max-delay 0|sync sign adamw"
        "full-sync-nosign|--strategy full --max-delay 0|sync nosign adamw sanity"
        "demo-sync|$DEMO --max-delay 0 $ADAMW|sync sign adamw"
        "demo-sync-nosign|${DEMO% --sign} --max-delay 0|sync nosign adamw"
        "random-sync|$RAND --max-delay 0 $ADAMW|sync sign adamw"
        "random-sync-nosign|${RAND% --sign} --max-delay 0|sync nosign adamw"
        "full-sync-sgd-lr3e-4|$FULL --max-delay 0 $SGD --lr 3e-4|sync sign sgd"
        "demo-sync-sgd-lr1e-4|$DEMO --max-delay 0 $SGD --lr 1e-4|sync sign sgd"
        "demo-sync-sgd-lr3e-4|$DEMO --max-delay 0 $SGD --lr 3e-4|sync sign sgd"
        "demo-sync-sgd-lr1e-3|$DEMO --max-delay 0 $SGD --lr 1e-3|sync sign sgd"
        "random-sync-sgd-lr3e-4|$RAND --max-delay 0 $SGD --lr 3e-4|sync sign sgd"
    )
fi
if [ "$EXPERIMENT" = socket-sgd ]; then
    # The socket experiment with demo and random on plain SGD after the sign,
    # the best setting in the ablation. Full is left out: it sends as much as
    # none, so it cannot be faster, and without the sign it equals none.
    SGD="--optimizer sgd --lr 3e-4"
    RUNS=(
        "none|--strategy none|baseline"
        "demo-sync-sgd|$DEMO --max-delay 0 $SGD|sync sign sgd"
        "demo-async-sgd$WSUFFIX|$DEMO --wait-ms $WAIT_MS $SGD|async sign sgd"
        "random-sync-sgd|$RAND --max-delay 0 $SGD|sync sign sgd"
        "random-async-sgd$WSUFFIX|$RAND --wait-ms $WAIT_MS $SGD|async sign sgd"
    )
fi
if [[ "$EXPERIMENT" =~ ^(sft-socket|pretrain-socket-12h|sft-socket-4h)$ ]]; then
    # Demo and random on plain SGD after the sign (the default).
    RUNS=(
        "none|--strategy none|baseline"
        "demo-sync|$DEMO --max-delay 0|sync"
        "demo-async$WSUFFIX|$DEMO --wait-ms $WAIT_MS|async"
        "random-sync|$RAND --max-delay 0|sync"
        "random-async$WSUFFIX|$RAND --wait-ms $WAIT_MS|async"
    )
fi
if [ "$EXPERIMENT" = delay ] || [ "$EXPERIMENT" = delay-local ]; then
    # Stale updates without a slow network: each method replicates synchronously
    # and every bucket's result is applied a number of steps late drawn from a
    # distribution (replicators/delayed.py). full has no sign step and uses
    # AdamW, so it equals none apart from the delays: the effect of staleness
    # alone. The zero-delay runs are none, demo-sync and random-sync of the
    # pretrain experiment, which uses the same settings.
    #   fixed:d  every result d steps late
    #   mix      independently per bucket and step: 50% on time, 25% 1 step,
    #            15% 2 steps, 10% 3 steps late (mean 0.85 steps)
    #   bursty   congestion episodes shared by all buckets (enter with p 0.1,
    #            leave with p 0.15: congested 40% of steps, about 7 steps at a
    #            time); normal steps 95% on time and 5% 1 step late, congested
    #            steps 10/20/30/40% 0/1/2/3 steps late (mean 0.83 steps)
    DELAYS=(
        "fixed1|fixed:1"
        "fixed2|fixed:2"
        "fixed3|fixed:3"
        "mix|mix:0.5,0.25,0.15,0.1"
        "bursty|bursty:0.1,0.15:0.95,0.05:0.1,0.2,0.3,0.4"
    )
    RUNS=()
    for method in "full|--strategy full" "demo|$DEMO" "random|$RAND"; do
        IFS="|" read -r mname mflags <<< "$method"
        for delay in "${DELAYS[@]}"; do
            IFS="|" read -r dname dspec <<< "$delay"
            flags="$mflags --simulated-delay $dspec"
            if [ "$EXPERIMENT" = delay ]; then
                RUNS+=("$mname-$dname|$flags --simulated-delay-local|simulated-delay $dname")
                continue
            fi
            # delay-local: the node's own share applies at once. With a fixed
            # delay exactly one remote part arrives per step, so how parts are
            # combined only matters for mix and bursty.
            combines="sum"
            [[ "$dname" == fixed* ]] || combines="sum mean norm newest"
            for c in $combines; do
                name="$mname-$dname"
                [[ "$dname" == fixed* ]] || name="$name-$c"
                RUNS+=("$name|$flags --simulated-delay-combine $c|simulated-delay $dname $c")
            done
        done
    done
fi

if [ "$EXPERIMENT" = adaptive ]; then
    # Adaptive node weights on 4 nodes (tests/detonation_benchmarks/adaptive/).
    # Scenarios: mixed (node 2 slow: its contributions 3 steps late; node 3
    # noisy: loss on 1/8 of its tokens) and healthy (4 equal nodes, a control).
    # Method/communication: demo (all_gather, per-receiver weights), random-ar
    # (all_reduce, shared weights), random-ag (all_gather, per-receiver weights).
    # STAGE=1: mixed, uniform and learned, with the first weighting (raw cosines,
    # own weight learned: norm=none,self=free). STAGE=2: with the revised
    # weighting (defaults: standardized signals, own weight fixed at 1): mixed
    # oracle, rule-based and learned (names end in -v2), and the healthy control
    # with uniform, rule-based and learned. Uniform weights are the same in both.
    # STAGE=3: repeat with another seed (SEED, default 1): mixed, uniform and
    # rule-based (revised), demo and random-ar; names end in -s<SEED>.
    MIXED="--noisy-node 3 --noisy-token-frac 0.125"
    METHODS=("demo|$DEMO|all_gather" "random-ar|$RAND|all_reduce" "random-ag|$RAND|all_gather")
    case "${STAGE:?STAGE must be 1, 2 or 3}" in
        1) SCENARIOS="mixed"; WEIGHTS="uniform learned" ;;
        2) SCENARIOS="mixed healthy"; WEIGHTS="uniform oracle rule learned" ;;
        3) SCENARIOS="mixed"; WEIGHTS="uniform rule"; METHODS=("${METHODS[@]:0:2}")
           SEED=${SEED:-1}; BASE="${BASE/--seed 0 /--seed $SEED }" ;;
        *) echo "STAGE must be 1, 2 or 3" >&2; exit 1 ;;
    esac
    seed_suffix=""
    [ "${SEED:-0}" != 0 ] && seed_suffix="-s$SEED"
    RUNS=()
    for scenario in $SCENARIOS; do
        for method in "${METHODS[@]}"; do
            IFS="|" read -r mname mflags comm <<< "$method"
            for w in $WEIGHTS; do
                # Stage 2 reuses stage 1's mixed uniform runs.
                [ "${STAGE}" = 2 ] && [ "$scenario" = mixed ] && [ "$w" = uniform ] && continue
                [ "${STAGE}" = 3 ] && [ "$w" = oracle ] && continue
                spec="weights=$w,comm=$comm"
                suffix=""
                if [ "$w" != uniform ]; then
                    if [ "${STAGE}" = 1 ]; then
                        spec="$spec,norm=none,self=free"
                    elif [ "$scenario" = mixed ]; then
                        suffix="-v2"
                    fi
                fi
                extra=""
                if [ "$scenario" = mixed ]; then
                    spec="$spec,delays=0:0:3:0"
                    [ "$w" = oracle ] && spec="$spec,bad=2:3"
                    extra="$MIXED"
                elif [ "$w" = oracle ]; then
                    continue  # no bad nodes to exclude
                fi
                RUNS+=("$scenario-$mname-$w$suffix$seed_suffix|$mflags --adaptive $spec $extra|adaptive $scenario $w $comm")
            done
        done
    done
fi

mkdir -p "$LOG_DIR" "$WANDB_DIR" "$CKPT_ROOT"
JOBS_FILE=${JOBS_FILE:-$LOG_DIR/jobs.txt}
for run in "${RUNS[@]}"; do
    IFS="|" read -r name flags tag <<< "$run"
    [[ "$name" =~ ${ONLY:-.} ]] || continue
    ckpt="$CKPT_ROOT/$name"
    args="$BASE $flags --save-dir $ckpt --wandb-name $name"
    # Long runs checkpoint every 1000 steps; resubmitting the same job resumes.
    [ "${RESUMABLE:-0}" = 1 ] && args="$args --ckpt-dir $ckpt-train"
    args="$args --wandb-tags olmo2-7b $EXPERIMENT $tag ${EXTRA_ARGS:-}"
    # ARGS goes through the environment: --export splits its list at commas,
    # which would cut arguments such as --simulated-delay mix:0.5,0.25,...
    train=$(ARGS="$args" sbatch --parsable --partition="$PARTITION" --nodes="$NODES" \
        --time="$TIME" --job-name="7b-$EXPERIMENT-$name" --output="$LOG_DIR/%x-%j.out" \
        --export="ALL,WANDB_DIR=$WANDB_DIR,SCRIPT=tests/detonation_benchmarks/train_lm.py$EXPORT_EXTRA" \
        tests/detonation_benchmarks/lumi_torchrun.sbatch)
    eval=$(sbatch --parsable --partition="$PARTITION" --dependency="afterok:$train" \
        --time=5:00:00 --job-name="7b-eval-$EXPERIMENT-$name" --output="$LOG_DIR/%x-%j.out" \
        --export="ALL,CKPT=$ckpt,SUITE=$SUITE" tests/detonation_benchmarks/eval_lm.sbatch)
    echo "$name $train" | tee -a "$JOBS_FILE"
    echo "eval-$name $eval" >> "$JOBS_FILE"
done
echo "wandb dir: $WANDB_DIR"
echo "sync: setsid -f nohup tests/detonation_benchmarks/wandb_sync_loop.sh $JOBS_FILE $WANDB_DIR > $LOG_DIR/wandb_sync.log 2>&1 < /dev/null"
