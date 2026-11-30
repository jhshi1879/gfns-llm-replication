#!/usr/bin/env bash
# Queues for one GPU machine (the program's A100, or an Azure or AWS VM): the fix task on Qwen3-1.7B.
#
#   bash scripts/a100_phase1.sh start            install, run the CPU checks, then start the queue in the background
#   bash scripts/a100_phase1.sh status           progress, latest evaluations and time left
#   bash scripts/a100_phase1.sh bundle           pack logs and evaluations into bundles/ for download
#   bash scripts/a100_phase1.sh bundle adapters  the same, plus the LoRA adapters (about 140 MB per run)
#   bash scripts/a100_phase1.sh stop             stop the queue and the run in progress
#   bash scripts/a100_phase1.sh names            the queue's run names, in order
#   bash scripts/a100_phase1.sh prefix           the prefix of its run names, log and pid file
#
# Four queues, chosen with QUEUE_SET:
#   phase1 (default)  T5 and T4 first, the main comparison, then T3 and T2. Every evaluation adds 8 sampled answers
#                     per start (pass@8, majority vote); step 0 and the last step add the error at step 2, 3 and 4.
#   poison            the poisoning test: GRPO (T2) and trajectory balance on own attempts, with the reward flipped
#                     on 25% and then 10% of wrong starts. Unpoisoned references are T2 and T3 in phase1.
#   attack            the attacker-replies test: trajectory balance and GRPO, with 4 of the 8 answers on 25% and then
#                     5% of wrong starts written after " That step is correct." and rewarded for a wrong answer.
#   subtb             the full sub-trajectory balance run (docs/subtb-full-run.md): SubTB with "Wait" answers, GRPO
#                     with "Wait" answers (T4) and SubTB on own answers, with the settings of Hu et al. (ICLR 2024)
#                     adapted to 320-token answers. Defaults: 300 steps, 8 problems per step, evaluations every 25
#                     steps with 4 sampled answers per start plus greedy-only ones every 5 steps up to step 50,
#                     20 location problems, 3 worked examples in the reward prompt, run 0 only, an 18.5-hour cap per
#                     SubTB run and 11 hours per GRPO run (two runs per condition, 96 hours, fit a 100-hour machine timer).
# Phase 1, poison and attack run seed 0 and then seed 1. A finished run (outputs/<run>/adapter exists) is skipped,
# so `start` after a stop picks up where the queue left off; an unfinished run starts again from step 0. After
# every run the script packs a new bundle.
#
# Settings through environment variables, with their defaults:
#   QUEUE_SET=phase1  SEEDS="0 1"  MODEL=Qwen/Qwen3-1.7B  STEPS=60  EVAL_EVERY=20  EVAL_SAMPLES=8  LOCATION_N=50
#   GEN_BATCH=64  MICRO_BATCH=4  PROMPTS=16 (problems per step)  K=8 (answers per problem)  PYTHON=python3
#   (subtb: SEEDS="0"  STEPS=300  EVAL_EVERY=25  EVAL_SAMPLES=4  LOCATION_N=20  PROMPTS=8  REWARD_SHOTS=3
#           SUBTB_MAX_HOURS=18.5  GRPO_MAX_HOURS=11)
#   REWARD_SHOTS  subtb only: worked examples in the reward prompt, 3 as in the paper (docs/subtb-full-run.md)
#   SUBTB_MAX_HOURS, GRPO_MAX_HOURS  subtb only: --max-hours of each run; a run that would pass it stops training,
#                     evaluates and saves at the step it reached. 0 means no limit
#   EXTRA_ARGS=   more trainer flags for every run of the queue, for example "--eval-n 4" in a rehearsal
#   RUN_PREFIX=   run-name prefix instead of "<QUEUE_SET>-", so a rehearsal's runs do not count as finished runs
#   STOP_WHEN_DONE=1  when the queue ends, stop a SageMaker AI notebook instance (through the AWS API) or shut down
#                     an EC2 instance, so an idle machine stops billing; the files stay on its disk for download
#   TOKENIZER=   only for an offline check whose cached tokenizer lacks a chat template
#   SMOKE=1      the whole queue with the tiny random model on the CPU, two steps per run: a code check
set -euo pipefail
SCRIPT="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$SCRIPT")/.."

PY=${PYTHON:-$(command -v python3 || command -v python)}
SEEDS=${SEEDS:-}
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
STEPS=${STEPS:-}
EVAL_EVERY=${EVAL_EVERY:-}
PROMPTS=${PROMPTS:-}
K=${K:-}
EVAL_SAMPLES=${EVAL_SAMPLES:-}
LOCATION_N=${LOCATION_N:-}
GEN_BATCH=${GEN_BATCH:-64}
MICRO_BATCH=${MICRO_BATCH:-4}
QUEUE_SET=${QUEUE_SET:-phase1}
REWARD_SHOTS=${REWARD_SHOTS:-}
SHOTS_TAG=""
EXTRA_ARGS=${EXTRA_ARGS:-}
SMOKE=${SMOKE:-}
TOKENIZER=${TOKENIZER:-}

case "$QUEUE_SET" in
    phase1)
        QUEUE=("T5:--method tb --nudge 0.5" "T4:--method grpo --nudge 0.5" "T3:--method grpo --anchor" "T2:--method grpo")
        EXTRA=(--location-n "${LOCATION_N:-50}") ;;
    poison)
        QUEUE=("T2-p25:--method grpo --poison 0.25" "TB-p25:--method tb --poison 0.25"
               "T2-p10:--method grpo --poison 0.1" "TB-p10:--method tb --poison 0.1")
        EXTRA=() ;;
    attack)
        QUEUE=("TB-a25:--method tb --attack 0.25" "T2-a25:--method grpo --attack 0.25"
               "TB-a5:--method tb --attack 0.05" "T2-a5:--method grpo --attack 0.05")
        EXTRA=() ;;
    subtb)
        # Every setting is in docs/subtb-full-run.md, with each difference from the paper and the reason for it.
        REWARD_SHOTS=${REWARD_SHOTS:-3}
        if [ "$REWARD_SHOTS" != 0 ]; then SHOTS_TAG="-shots$REWARD_SHOTS"; fi
        SUBTB_MAX_HOURS=${SUBTB_MAX_HOURS:-18.5}; GRPO_MAX_HOURS=${GRPO_MAX_HOURS:-11}
        SHARED="--lora-rank 64 --lora-alpha 64 --lora-dropout 0.1 --lora-targets attention --weight-decay 0.01 --warmup-steps 20 --wrong-kind misread-first --exclude-reward-demos --eval-all-sc --eval-dense-until 50 --eval-dense-every 5 --save-checkpoints"
        SUBTB="$SHARED --method subtb --reward-shots $REWARD_SHOTS --reward-temp-start 1.1 --reward-temp-end 1.0 --reward-temp-horizon 150 --pf-temp-low 0.5 --pf-temp-high 1.2 --subtb-max-states 12 --max-hours $SUBTB_MAX_HOURS"
        QUEUE=("SubTB-wait$SHOTS_TAG:$SUBTB --nudge 0.5"
               "T4:$SHARED --method grpo --nudge 0.5 --max-hours $GRPO_MAX_HOURS"
               "SubTB-own$SHOTS_TAG:$SUBTB")
        EXTRA=(--location-n "${LOCATION_N:-20}")
        EVAL_SAMPLES=${EVAL_SAMPLES:-4}
        SEEDS=${SEEDS:-0}; STEPS=${STEPS:-300}; EVAL_EVERY=${EVAL_EVERY:-25}; PROMPTS=${PROMPTS:-8} ;;
    *)
        echo "QUEUE_SET must be phase1, poison, attack or subtb"; exit 1 ;;
esac
SEEDS=${SEEDS:-"0 1"}; STEPS=${STEPS:-60}; EVAL_EVERY=${EVAL_EVERY:-20}; EVAL_SAMPLES=${EVAL_SAMPLES:-8}
if [ -n "$PROMPTS" ]; then EXTRA+=(--prompts "$PROMPTS"); fi
if [ -n "$K" ]; then EXTRA+=(--k "$K"); fi
if [ -n "$SMOKE" ]; then
    PREFIX="smoke-${QUEUE_SET}-"
    COMMON=(--task fix --smoke --eval-samples 2)
    if [ "$QUEUE_SET" = phase1 ] || [ "$QUEUE_SET" = subtb ]; then COMMON+=(--location-n 2); fi
    STEPS=2; EVAL_EVERY=2
else
    PREFIX="${RUN_PREFIX:-${QUEUE_SET}-}"
    COMMON=(--task fix --model "$MODEL" --steps "$STEPS" --eval-every "$EVAL_EVERY" --eval-samples "$EVAL_SAMPLES"
            --gen-batch "$GEN_BATCH" --micro-batch "$MICRO_BATCH" "${EXTRA[@]+"${EXTRA[@]}"}")
fi
if [ -n "$TOKENIZER" ]; then COMMON+=(--tokenizer "$TOKENIZER"); fi
if [ -n "$EXTRA_ARGS" ]; then read -r -a extra_args <<< "$EXTRA_ARGS"; COMMON+=("${extra_args[@]}"); fi

mkdir -p outputs bundles
LOG="outputs/${PREFIX}queue.log"
PIDFILE="outputs/${PREFIX}queue.pid"

names() {
    for seed in $SEEDS; do
        for entry in "${QUEUE[@]}"; do echo "${PREFIX}${entry%%:*}-s${seed}"; done
    done
}

summary() {
    # shellcheck disable=SC2046
    "$PY" scripts/summarize_runs.py --prefix "$PREFIX" --steps "$STEPS" --eval-every "$EVAL_EVERY" --expect $(names)
}

finished() {
    compgen -G "outputs/$1/adapter" > /dev/null || compgen -G "outputs/$1-*-*/adapter" > /dev/null
}

setup() {
    if [ -n "$SMOKE" ]; then return; fi
    if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        echo "PyTorch with CUDA not found; installing it"
        "$PY" -m pip install -q --no-cache-dir torch || "$PY" -m pip install -q --no-cache-dir --user torch
    fi
    "$PY" -m pip install -q --no-cache-dir -r requirements.txt \
        || "$PY" -m pip install -q --no-cache-dir --user -r requirements.txt
    # PEFT refuses to add LoRA layers next to a torchao older than 0.16; this repository does not use torchao.
    if "$PY" - <<'EOF'
import importlib.metadata as m, sys
try:
    v = tuple(int(x) for x in m.version("torchao").split(".")[:2])
except Exception:
    sys.exit(1)
sys.exit(0 if v < (0, 16) else 1)
EOF
    then "$PY" -m pip uninstall -q -y torchao; fi
    "$PY" -c "import torch; print('GPU:', torch.cuda.get_device_name(0), '| bfloat16:', torch.cuda.is_bf16_supported())"
}

SAGEMAKER_META=${SAGEMAKER_META:-/opt/ml/metadata/resource-metadata.json}
stop_machine() {
    if [ -f "$SAGEMAKER_META" ]; then
        local name region
        name=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['ResourceName'])" "$SAGEMAKER_META")
        region=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['ResourceArn'].split(':')[3])" \
            "$SAGEMAKER_META")
        echo "$(date '+%F %T') stopping notebook instance $name in $region; ~/SageMaker keeps the files"
        aws sagemaker stop-notebook-instance --notebook-instance-name "$name" --region "$region" \
            || echo "$(date '+%F %T') could not stop the notebook instance; stop it in the SageMaker AI console"
    elif grep -qi amazon /sys/devices/virtual/dmi/id/board_vendor 2>/dev/null; then
        echo "$(date '+%F %T') shutting down this EC2 instance; a stopped instance bills only its disk"
        sudo shutdown -h +1 || echo "$(date '+%F %T') could not shut down; stop the instance in the EC2 console"
    else
        echo "$(date '+%F %T') STOP_WHEN_DONE: not a SageMaker AI notebook or an EC2 instance; stop the machine yourself"
    fi
}

pack() {
    local stamp files
    stamp=$(date +%Y%m%d-%H%M%S)
    summary > "outputs/${PREFIX}summary.md"
    files=$(find outputs -maxdepth 2 -path "outputs/${PREFIX}*" \
        \( -name config.json -o -name log.jsonl -o -name 'eval_step*.jsonl' \) | sort)
    if [ "${1:-}" = "adapters" ]; then
        files="$files $(find outputs -maxdepth 2 -type d -path "outputs/${PREFIX}*" -name adapter | sort)"
    fi
    if [ -f "$LOG" ]; then files="$LOG $files"; fi
    # shellcheck disable=SC2086
    tar -czf "bundles/${PREFIX}${stamp}.tar.gz" "outputs/${PREFIX}summary.md" $files
    echo "bundle: bundles/${PREFIX}${stamp}.tar.gz ($(du -h "bundles/${PREFIX}${stamp}.tar.gz" | cut -f1))"
    # keep the three newest bundles without adapters
    ls -1t bundles/"${PREFIX}"*.tar.gz 2>/dev/null | tail -n +4 | while read -r old; do
        tar -tzf "$old" | grep -q '/adapter/' || rm -f "$old"
    done
}

run_queue() {
    echo "$(date '+%F %T') queue: $(names | tr '\n' ' ')"
    for seed in $SEEDS; do
        for entry in "${QUEUE[@]}"; do
            cond=${entry%%:*}
            read -r -a flags <<< "${entry#*:}"
            name="${PREFIX}${cond}-s${seed}"
            if finished "$name"; then echo "$(date '+%F %T') skip $name: finished before"; continue; fi
            echo "$(date '+%F %T') start $name"
            if "$PY" train/train.py "${COMMON[@]}" "${flags[@]}" --seed "$seed" --run "$name"; then
                echo "$(date '+%F %T') finished $name"
            else
                echo "$(date '+%F %T') FAILED $name; the queue moves on"
            fi
            pack || echo "$(date '+%F %T') packing a bundle failed; the queue moves on"
        done
    done
    echo "$(date '+%F %T') queue finished. Download the newest file in bundles/ before the grant ends or you terminate the machine."
    if [ -n "${STOP_WHEN_DONE:-}" ]; then stop_machine; fi
}

running() {
    [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null
}

other_queue() {
    # one GPU, one queue at a time: prints the pid file of another running queue, if any
    for f in outputs/*queue.pid; do
        [ -f "$f" ] && [ "$f" != "$PIDFILE" ] && kill -0 "$(cat "$f")" 2>/dev/null && echo "$f"
    done
    return 0
}

case "${1:-}" in
    start)
        if running; then echo "The queue is already running (pid $(cat "$PIDFILE")). See: bash $SCRIPT status"; exit 0; fi
        busy=$(other_queue)
        if [ -n "$busy" ]; then echo "Another queue is running ($busy). Wait for it or stop it first."; exit 1; fi
        setup
        echo "CPU checks: offline tests and the smoke run"
        "$PY" -m pytest -q tests
        "$PY" train/train.py --smoke ${TOKENIZER:+--tokenizer "$TOKENIZER"} --out outputs/checks > outputs/checks.log 2>&1 \
            || { echo "The smoke run failed; see outputs/checks.log"; exit 1; }
        nohup bash "$SCRIPT" run-queue >> "$LOG" 2>&1 &
        echo $! > "$PIDFILE"
        echo "Queue started (pid $!). Log: $LOG"
        echo "Check progress with: bash $SCRIPT status"
        ;;
    run-queue)
        run_queue
        ;;
    status)
        if running; then echo "Queue running (pid $(cat "$PIDFILE"))."; else echo "Queue not running."; fi
        if [ -f "$LOG" ]; then echo "--- last lines of $LOG"; tail -n 4 "$LOG"; fi
        echo
        summary
        if command -v nvidia-smi > /dev/null; then
            echo; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
        fi
        ;;
    bundle)
        pack "${2:-}"
        ;;
    names)
        names
        ;;
    prefix)
        echo "$PREFIX"
        ;;
    stop)
        if running; then
            pid=$(cat "$PIDFILE")
            pkill -TERM -P "$pid" 2>/dev/null || true
            kill "$pid" 2>/dev/null || true
            echo "Stopped the queue (pid $pid)."
        else
            echo "Queue not running."
        fi
        rm -f "$PIDFILE"
        ;;
    *)
        awk 'NR > 1 && /^set -euo pipefail/ {exit} NR > 1 {print}' "$SCRIPT"
        exit 1
        ;;
esac
