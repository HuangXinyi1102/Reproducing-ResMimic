#!/usr/bin/env bash
# Execute from the local computer's ordinary terminal, where SSH is available.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --status && $1 != --help ) ]]; then
  echo '用法：bash deploy_and_start.sh [--status|--help]' >&2
  exit 2
fi
if [[ ${1:-} == --help ]]; then
  printf '%s\n' '无参数：配置办公室环境并启动 carry。' \
    '--status：只读查看办公室安装进程、进程锁、包版本和训练日志。'
  exit 0
fi
REMOTE=oneg-server-001@192.168.112.240
PROJECT_DIR=/home/oneg-server-001/projects/ResMimic
STAGING=/home/oneg-server-001/projects/ResMimic.incoming-local.1QCvyHzB
WORK_DIR=$(mktemp -d /tmp/carry-office-deploy.XXXXXXXX)
SSH_FLAGS=(-p 22 -o ConnectTimeout=15 -o StrictHostKeyChecking=ask \
  -o ControlMaster=auto -o ControlPersist=600 -o "ControlPath=$WORK_DIR/ssh")
cleanup() {
  ssh "${SSH_FLAGS[@]}" -O exit "$REMOTE" >/dev/null 2>&1 || true
  rm -rf -- "$WORK_DIR"
}
trap cleanup EXIT

if [[ ${1:-} == --status ]]; then
  ssh "${SSH_FLAGS[@]}" "$REMOTE" python3 - "$PROJECT_DIR" < "$SCRIPT_DIR/status.py"
  exit 0
fi

ssh "${SSH_FLAGS[@]}" "$REMOTE" bash -s -- "$PROJECT_DIR" "$STAGING" <<'REMOTE'
set -euo pipefail
project=$1
staging=$2
checkpoint=legged_gym/logs/resmimic_carry/carry_box_gpu3_20261125/model_39000.pt
if test ! -e "$project"; then
  test -d "$staging" && test ! -L "$staging"
  test -f "$staging/$checkpoint"
  mv -T --no-clobber -- "$staging" "$project"
  test ! -e "$staging"
fi
test -d "$project" && test ! -L "$project"
test -f "$project/$checkpoint"
cd -- "$project"
printf '%s  %s\n' cb104176271283e0f4d1eb88b04daef8a78837592b5092d11a136bb8435dac8c "$checkpoint" | sha256sum -c -
mkdir -p "$project/operations/carry_resume_20261130"
REMOTE

printf -v RSYNC_SSH '%q ' ssh "${SSH_FLAGS[@]}"
rsync -a --no-owner --no-group -e "$RSYNC_SSH" \
  "$SCRIPT_DIR/" "$REMOTE:$PROJECT_DIR/operations/carry_resume_20261130/"
ssh "${SSH_FLAGS[@]}" "$REMOTE" bash "$PROJECT_DIR/operations/carry_resume_20261130/office_prepare.sh"
