#!/bin/bash
# The training job on a SageMaker AI notebook instance, started in the background by onstart.sh as ec2-user.
#
# Activates the instance's PyTorch conda environment, checks out the pinned commit of the repository, runs the queue
# of scripts/a100_phase1.sh with the settings in control/queue.env, and copies everything under outputs/ (logs,
# evaluations, checkpoints, adapters) to s3://$BUCKET/live/ every 10 minutes. At the end it copies outputs/ and the
# bundles to s3://$BUCKET/final/, writes s3://$BUCKET/live/STATUS (done, partial or failed) and stops the instance.
#
# Guards against billing an idle or stuck GPU: setup, tests and the smoke run get 90 minutes; the queue stops when no
# file under outputs/ changes for 3 hours; every stop call repeats until AWS accepts it; and onstart.sh's timer stops
# the instance after MAX_HOURS_TOTAL hours in any case. With MARK_DONE=1 a queue whose runs all saved an adapter
# leaves ~/SageMaker/QUEUE_DONE, and later starts only serve files.
set -o pipefail
WORK=${JOB_WORK:-/home/ec2-user/SageMaker}          # JOB_WORK, JOB_META, CONDA_ACTIVATE: only for a local dry run
# shellcheck disable=SC1091
source "$WORK/control/queue.env"
META="${JOB_META:-/opt/ml/metadata/resource-metadata.json}"
REGION="${REGION:-$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['ResourceArn'].split(':')[3])" "$META")}"
AWS=$(command -v aws || echo /usr/local/bin/aws)     # resolved before conda can put another aws first on PATH
REPO_DIR="$WORK/grpo-vs-gfn-self-correction"
NAME=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['ResourceName'])" "$META")

log() { echo "$(date -u '+%F %T') job: $*"; }

stop_instance() {
    log "stopping notebook instance $NAME"
    until "$AWS" sagemaker stop-notebook-instance --notebook-instance-name "$NAME" --region "$REGION"; do
        log "stop call failed; trying again in 60 s"
        sleep 60
    done
    exit 0
}

sync_live() {
    if [ -d "$REPO_DIR/outputs" ]; then
        "$AWS" s3 sync "$REPO_DIR/outputs" "s3://$BUCKET/live/outputs" --region "$REGION" --only-show-errors \
            --exclude "checks/*" || true
    fi
    "$AWS" s3 cp "$WORK/job.log" "s3://$BUCKET/live/job.log" --region "$REGION" --only-show-errors || true
}

finish() {    # $1: done, partial or failed, written to s3://$BUCKET/live/STATUS
    log "finishing with status $1"
    if [ -n "${SYNC_PID:-}" ]; then kill "$SYNC_PID" 2> /dev/null; fi
    sync_live
    if [ -d "$REPO_DIR/outputs" ]; then
        "$AWS" s3 sync "$REPO_DIR/outputs" "s3://$BUCKET/final/outputs" --region "$REGION" --only-show-errors \
            --exclude "checks/*" || true
    fi
    if [ -d "$REPO_DIR/bundles" ]; then
        "$AWS" s3 sync "$REPO_DIR/bundles" "s3://$BUCKET/final/bundles" --region "$REGION" --only-show-errors || true
    fi
    echo "$1 $(date -u '+%F %T')" | "$AWS" s3 cp - "s3://$BUCKET/live/STATUS" --region "$REGION" --only-show-errors
    if [ "$1" = done ] && [ "${MARK_DONE:-1}" = 1 ]; then touch "$WORK/QUEUE_DONE"; fi
    "$AWS" s3 cp "$WORK/job.log" "s3://$BUCKET/live/job.log" --region "$REGION" --only-show-errors || true
    stop_instance
}

if [ -z "${QUEUE_SET:-}" ] || [ -z "${COMMIT:-}" ] || [ -z "${BUCKET:-}" ] || [ -z "${REGION:-}" ]; then
    log "queue.env must set QUEUE_SET, COMMIT, BUCKET and REGION"
    finish failed
fi
log "start on $NAME ($(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2> /dev/null))"
echo "running $(date -u '+%F %T')" | "$AWS" s3 cp - "s3://$BUCKET/live/STATUS" --region "$REGION" --only-show-errors

# The PyTorch conda environment of the notebook instance.
ACTIVATE=""
for c in ${CONDA_ACTIVATE:-} /home/ec2-user/anaconda3/bin/activate /opt/conda/bin/activate; do
    if [ -f "$c" ]; then ACTIVATE=$c; break; fi
done
if [ -z "$ACTIVATE" ]; then log "no conda activate script found"; finish failed; fi
CONDA_BIN=$(dirname "$ACTIVATE")/conda
ENV_NAME=$("$CONDA_BIN" env list | awk '$1 == "pytorch" {print $1; exit}')
if [ -z "$ENV_NAME" ]; then ENV_NAME=$("$CONDA_BIN" env list | awk '$1 ~ /pytorch/ {print $1; exit}'); fi
if [ -z "$ENV_NAME" ]; then log "no PyTorch conda environment: $("$CONDA_BIN" env list | tr '\n' ' ')"; finish failed; fi
# shellcheck disable=SC1090
source "$ACTIVATE" "$ENV_NAME"
PY=$(command -v python)
log "python $("$PY" --version 2>&1) from conda environment $ENV_NAME; disk free $(df -h "$WORK" | awk 'NR==2 {print $4}')"

export HF_HOME="$WORK/hf-cache"
mkdir -p "$HF_HOME"
if [ ! -d "$REPO_DIR/.git" ]; then
    git clone --quiet "$REPO_URL" "$REPO_DIR" || { log "git clone failed"; finish failed; }
fi
cd "$REPO_DIR" || finish failed
{ git fetch --quiet origin && git checkout --quiet --detach "$COMMIT"; } || { log "checkout of $COMMIT failed"; finish failed; }
log "code at $(git rev-parse HEAD)"

( while true; do sleep 600; sync_live; done ) &
SYNC_PID=$!

export PYTHON="$PY" QUEUE_SET STEPS EVAL_EVERY PROMPTS K REWARD_SHOTS SEEDS EVAL_SAMPLES LOCATION_N GEN_BATCH \
    MICRO_BATCH SUBTB_MAX_HOURS GRPO_MAX_HOURS EXTRA_ARGS RUN_PREFIX SMOKE
mkdir -p outputs
rm -f outputs/*queue.pid          # a pid file from an earlier start can name an unrelated process after a reboot
if ! timeout 5400 bash scripts/a100_phase1.sh start; then
    log "the queue did not start: setup, the tests or the smoke run failed or took over 90 minutes (outputs/checks.log)"
    finish failed
fi
PREFIX=$(bash scripts/a100_phase1.sh prefix)        # the queue's own prefix: smoke runs and RUN_PREFIX differ
PIDFILE="outputs/${PREFIX}queue.pid"
sleep 5
while [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2> /dev/null; do
    sleep 60
    if [ -z "$(find outputs -type f -mmin -180 -print -quit 2> /dev/null)" ]; then
        log "no file under outputs/ changed for 3 hours; stopping the queue"
        bash scripts/a100_phase1.sh stop
        finish failed
    fi
done
log "queue process ended"
missing=""
for run in $(bash scripts/a100_phase1.sh names); do
    if ! compgen -G "outputs/$run/adapter" > /dev/null && ! compgen -G "outputs/$run-*-*/adapter" > /dev/null; then
        missing="$missing $run"
    fi
done
if [ -z "$missing" ]; then finish done; fi
log "runs without a final adapter:$missing"
finish partial
