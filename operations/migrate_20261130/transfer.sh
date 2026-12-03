#!/usr/bin/env bash
# Run this on the local computer, where SSH access to the server is available.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SOURCE_DIR=$(cd -- "$SCRIPT_DIR/../.." && pwd)
REMOTE=oneg-server-001@192.168.112.240
PORT=22
DEST=/home/oneg-server-001/projects/ResMimic

if [[ ${1:-} == --help ]]; then
  printf '%s\n' \
    '用法：bash transfer.sh [--dry-run]' \
    '复制本地代码、资源、Isaac Gym 源文件和全部本地训练输出。' \
    '不复制 Python 环境、安装缓存和本机环境完成标记。' \
    '目标目录已存在时停止；不会覆盖已有项目，也不会启动训练。'
  exit 0
fi
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --dry-run ) ]]; then
  printf '未知参数；请使用 --help。\n' >&2
  exit 2
fi
for command in ssh rsync mktemp; do
  command -v "$command" >/dev/null || { printf '缺少命令：%s\n' "$command" >&2; exit 1; }
done

FILTERS=(
  --exclude=/.agents/ --exclude=/.codex/ --exclude=/.aws/
  --exclude=/.env_setup_finished
  --exclude=__pycache__/ --exclude='*.pyc' --exclude='*.pyo'
  --exclude=.pytest_cache/ --exclude='*.egg-info/'
  --exclude=/thirdparty/isaacgym/python/build/
  --include=/thirdparty/ --include='/thirdparty/isaacgym/***'
  --exclude='/thirdparty/***'
)
RSYNC_FLAGS=(-a --no-owner --no-group --copy-unsafe-links)

# Local inspection needs no network and does not write project data.
if [[ ${1:-} == --dry-run ]]; then
  PREVIEW=$(mktemp -d /tmp/resmimic-preview.XXXXXXXX)
  trap 'rmdir -- "$PREVIEW"' EXIT
  rsync "${RSYNC_FLAGS[@]}" "${FILTERS[@]}" --dry-run --stats \
    "$SOURCE_DIR/" "$PREVIEW/"
  exit 0
fi

WORK_DIR=$(mktemp -d /tmp/resmimic-transfer.XXXXXXXX)
SSH_FLAGS=(-p "$PORT" -o ConnectTimeout=15 -o StrictHostKeyChecking=ask
  -o ControlMaster=auto -o ControlPersist=600 -o "ControlPath=$WORK_DIR/ssh")
cleanup() {
  ssh "${SSH_FLAGS[@]}" -O exit "$REMOTE" >/dev/null 2>&1 || true
  rm -rf -- "$WORK_DIR"
}
trap cleanup EXIT

printf '正在连接 %s；如有提示，请在终端输入 SSH 密码。\n' "$REMOTE"
# Refuse an existing destination; keep a failed transfer separate from it.
STAGING=$(ssh "${SSH_FLAGS[@]}" "$REMOTE" bash -s -- "$DEST" <<'REMOTE'
set -euo pipefail
dest=$1
parent=${dest%/*}
command -v rsync >/dev/null || { echo '服务器缺少 rsync。' >&2; exit 1; }
test -d "$parent" && test -w "$parent" || { echo '目标父目录不可写。' >&2; exit 1; }
if test -e "$dest" || test -L "$dest"; then
  echo "目标已存在，已停止，未覆盖：$dest" >&2
  exit 1
fi
available_kb=$(df -Pk -- "$parent" | awk 'NR==2 {print $4}')
if (( available_kb < 8 * 1024 * 1024 )); then
  echo '目标分区可用空间不足 8 GiB，已停止。' >&2
  exit 1
fi
mktemp -d "${dest}.incoming-local.XXXXXXXX"
REMOTE
)
printf '传输临时目录：%s\n' "$STAGING"
printf -v RSYNC_SSH '%q ' ssh "${SSH_FLAGS[@]}"
rsync "${RSYNC_FLAGS[@]}" "${FILTERS[@]}" --info=progress2 --stats \
  --partial-dir=.rsync-partial -e "$RSYNC_SSH" \
  "$SOURCE_DIR/" "$REMOTE:$STAGING/"

printf '正在逐文件核对内容；此步骤会读取本地及服务器文件。\n'
# --delete is dry-run only, to detect unexpected extra files without deleting any.
rsync "${RSYNC_FLAGS[@]}" "${FILTERS[@]}" --checksum --dry-run --delete \
  --out-format='%i %n%L' -e "$RSYNC_SSH" \
  "$SOURCE_DIR/" "$REMOTE:$STAGING/" > "$WORK_DIR/differences.txt"
if [[ -s $WORK_DIR/differences.txt ]]; then
  cat "$WORK_DIR/differences.txt" >&2
  printf '核对发现差异，未启用目标目录。临时文件保留于：%s\n' "$STAGING" >&2
  exit 1
fi

ssh "${SSH_FLAGS[@]}" "$REMOTE" bash -s -- "$STAGING" "$DEST" <<'REMOTE'
set -euo pipefail
staging=$1
dest=$2
test ! -e "$dest" && test ! -L "$dest" || { echo '目标已出现，已停止。' >&2; exit 1; }
mv -T --no-clobber -- "$staging" "$dest"
test ! -e "$staging" || { echo '未完成重命名，临时目录仍保留。' >&2; exit 1; }
printf '文件复制和内容校验已完成：%s\n' "$dest"
printf '尚未安装服务器 Python 环境，也未启动训练。\n'
REMOTE
