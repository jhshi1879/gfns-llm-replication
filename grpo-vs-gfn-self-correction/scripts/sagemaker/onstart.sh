#!/bin/bash
# SageMaker AI notebook-instance lifecycle script (OnStart). launch.sh fills in __BUCKET__ and __REGION__ and stores
# it as the instance's lifecycle configuration. It runs as root at every start and must return within five minutes,
# so the long job goes to the background.
#
# 1. Copies the control files (queue.env, job.sh) from s3://$BUCKET/control/ to ~/SageMaker/control/.
# 2. Starts a stop timer: the instance stops itself MAX_HOURS_TOTAL hours after this start, whatever happens, so
#    one start never bills more than MAX_HOURS_TOTAL hours of the instance.
# 3. Unless ~/SageMaker/QUEUE_DONE exists, starts control/job.sh as ec2-user in the background. With the marker the
#    instance only serves its files, and the timer is INSPECT_HOURS instead.
set -euo pipefail
BUCKET="__BUCKET__"
REGION="__REGION__"
WORK=/home/ec2-user/SageMaker
META=/opt/ml/metadata/resource-metadata.json
NAME=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['ResourceName'])" "$META")

mkdir -p "$WORK/control"
aws s3 cp "s3://$BUCKET/control/" "$WORK/control/" --recursive --region "$REGION" --only-show-errors
chown -R ec2-user:ec2-user "$WORK/control"
# shellcheck disable=SC1091
source "$WORK/control/queue.env"

HOURS="$MAX_HOURS_TOTAL"
if [ -f "$WORK/QUEUE_DONE" ]; then HOURS="${INSPECT_HOURS:-2}"; fi
SECS=$(python3 -c "import sys; print(int(float(sys.argv[1]) * 3600))" "$HOURS")
echo "$(date -u '+%F %T') onstart: $NAME stops itself after $HOURS hours"
AWS=$(command -v aws)
setsid nohup bash -c "sleep $SECS; echo \"\$(date -u '+%F %T') stop timer fired\" >> $WORK/job.log; \
    until $AWS sagemaker stop-notebook-instance --notebook-instance-name $NAME --region $REGION; do sleep 60; done" \
    >> /var/log/stop-timer.log 2>&1 < /dev/null &

if [ -f "$WORK/QUEUE_DONE" ]; then
    echo "$(date -u '+%F %T') onstart: QUEUE_DONE exists; the job does not start again"
    exit 0
fi
touch "$WORK/job.log" && chown ec2-user:ec2-user "$WORK/job.log"
sudo -u ec2-user -i setsid nohup bash "$WORK/control/job.sh" >> "$WORK/job.log" 2>&1 < /dev/null &
echo "$(date -u '+%F %T') onstart: job started"
exit 0
