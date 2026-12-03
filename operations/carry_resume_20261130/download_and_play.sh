#!/usr/bin/env bash
# Run from the local desktop terminal. Downloads only the final model and metadata.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd -- "$SCRIPT_DIR/../.." && pwd)
REMOTE=oneg-server-001@192.168.112.240
REMOTE_RUN=/home/oneg-server-001/projects/ResMimic/legged_gym/logs/resmimic_carry/carry_office_resume_20261130_165738
LOCAL_RUN="$PROJECT_DIR/legged_gym/logs/resmimic_carry/carry_office_resume_20261130_165738"
MODE=${1:-}
if [[ $# -gt 1 || ( $# -eq 1 && $MODE != --download-only && $MODE != --play-only && $MODE != --help ) ]]; then
  echo '用法：bash download_and_play.sh [--download-only|--play-only|--help]' >&2
  exit 2
fi
if [[ $MODE == --help ]]; then
  printf '%s\n' '无参数：下载、校验，并在本地打开一个 carry 回放窗口。' \
    '--download-only：只下载模型、训练配置和资产校验记录。' \
    '--play-only：直接回放已下载的本地模型，不连接服务器。'
  exit 0
fi

if [[ $MODE != --play-only ]]; then
  mkdir -p "$LOCAL_RUN"
  WORK_DIR=$(mktemp -d /tmp/carry-model-download.XXXXXXXX)
  SSH_FLAGS=(-p 22 -o ConnectTimeout=15 -o StrictHostKeyChecking=ask \
    -o ControlMaster=auto -o ControlPersist=600 -o "ControlPath=$WORK_DIR/ssh")
  cleanup() {
    ssh "${SSH_FLAGS[@]}" -O exit "$REMOTE" >/dev/null 2>&1 || true
    rm -rf -- "$WORK_DIR"
  }
  trap cleanup EXIT
  MANIFEST="$WORK_DIR/office_download.sha256"
  ssh "${SSH_FLAGS[@]}" "$REMOTE" bash -s -- "$REMOTE_RUN" > "$MANIFEST" <<'REMOTE'
set -euo pipefail
cd -- "$1"
sha256sum -- model_49999.pt resume_config.json asset_audit.json
REMOTE
  DOWNLOAD_DIR="$LOCAL_RUN/download-in-progress"
  mkdir -p "$DOWNLOAD_DIR"
  printf -v RSYNC_SSH '%q ' ssh "${SSH_FLAGS[@]}"
  rsync -a --no-owner --no-group --partial --info=progress2 -e "$RSYNC_SSH" \
    "$REMOTE:$REMOTE_RUN/model_49999.pt" \
    "$REMOTE:$REMOTE_RUN/resume_config.json" \
    "$REMOTE:$REMOTE_RUN/asset_audit.json" "$DOWNLOAD_DIR/"
  (
    cd -- "$DOWNLOAD_DIR"
    sha256sum -c "$MANIFEST"
  )
  for name in model_49999.pt resume_config.json asset_audit.json; do
    if [[ -e $LOCAL_RUN/$name ]]; then
      cmp -s -- "$LOCAL_RUN/$name" "$DOWNLOAD_DIR/$name" || {
        printf '本地同名文件内容不同，已保留两份，未覆盖：%s\n' "$LOCAL_RUN/$name" >&2
        exit 1
      }
    else
      mv -- "$DOWNLOAD_DIR/$name" "$LOCAL_RUN/$name"
    fi
  done
  cp -- "$MANIFEST" "$LOCAL_RUN/office_download.sha256"
  printf '下载及 SHA-256 校验完成：%s\n' "$LOCAL_RUN/model_49999.pt"
  cleanup
  trap - EXIT
fi
if [[ $MODE == --download-only ]]; then
  exit 0
fi

test -f "$LOCAL_RUN/model_49999.pt" || { echo '请先下载模型。' >&2; exit 1; }
if [[ -z ${DISPLAY:-} ]]; then
  echo '模型已保留；请在本机桌面终端执行 --play-only 来打开窗口。' >&2
  exit 1
fi
# Query memory before creating the one-environment viewer. Never stop another job.
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv
FREE_MEMORY=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits --id=0)
if (( FREE_MEMORY < 1536 )); then
  echo '模型已下载；GPU 0 剩余显存不足 1536 MiB，暂不创建回放环境。' >&2
  echo '训练结束后执行同一命令加 --play-only 即可回放。' >&2
  exit 1
fi
VENV="$PROJECT_DIR/thirdparty/miniconda3/envs/rl-motion"
PYTHON="$VENV/bin/python"
test -x "$PYTHON" || { echo '找不到本地 rl-motion Python 环境。' >&2; exit 1; }
export PATH="$VENV/bin:$PATH"
command -v ninja >/dev/null || { echo 'rl-motion 环境中找不到 ninja。' >&2; exit 1; }
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:$VENV/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled MAX_JOBS=2 OMP_NUM_THREADS=2
export TORCH_EXTENSIONS_DIR="$PROJECT_DIR/thirdparty/local-carry-torch-extensions"
cd -- "$PROJECT_DIR"
exec "$PYTHON" -u "$SCRIPT_DIR/play_office_carry.py" --checkpoint "$LOCAL_RUN/model_49999.pt"
