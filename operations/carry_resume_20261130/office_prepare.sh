#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd -- "$SCRIPT_DIR/../.." && pwd)
VENV="$PROJECT_DIR/thirdparty/office-rl-motion"
UV=/home/oneg-server-001/.local/bin/uv
STATE_DIR="$PROJECT_DIR/operations/carry_office_state"
mkdir -p "$STATE_DIR"
exec 9>"$STATE_DIR/prepare.lock"
flock -n 9 || { echo '已有 carry 环境准备任务在运行。' >&2; exit 1; }
# Keep a persistent installation log even if the initiating SSH connection closes.
# GNU tee continues writing the file when its terminal/SSH output pipe disappears.
exec > >(tee --output-error=warn-nopipe -a "$STATE_DIR/prepare.log") 2>&1
trap 'result=$?; printf "PREPARE_EXIT status=%s time=%s\n" "$result" "$(date -Iseconds)"' EXIT
stage() { printf 'PREPARE_STAGE %s time=%s pid=%s\n' "$1" "$(date -Iseconds)" "$$"; }
stage preflight
if ! flock -n "$STATE_DIR/training.lock" true; then
  echo 'carry 正式训练已经在运行，不再安装或重复启动。'
  exit 0
fi

test -x "$UV" || { echo '找不到服务器现有的 uv。' >&2; exit 1; }
command -v c++ >/dev/null || { echo '缺少 C++ 编译器，Isaac Gym 扩展需要 build-essential。' >&2; exit 1; }
command -v nvidia-smi >/dev/null
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv

if [[ ! -x $VENV/bin/python ]]; then
  stage python_environment
  "$UV" python install 3.8.20
  "$UV" venv --python 3.8.20 "$VENV"
fi
PYTHON="$VENV/bin/python"
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 8), sys.version'
stage packaging_tools
"$UV" pip install --python "$PYTHON" 'pip==24.3.1' 'setuptools==75.1.0' 'wheel==0.45.1'
stage pytorch
"$UV" pip install --python "$PYTHON" 'torch==2.4.1' 'torchvision==0.19.1' \
  --index-url https://download.pytorch.org/whl/cu121
stage remaining_dependencies
"$UV" pip install --python "$PYTHON" -r "$SCRIPT_DIR/requirements.txt"
# Explicitly install Isaac Gym even though its source directory was already copied.
for source in thirdparty/isaacgym/python rsl_rl legged_gym pose; do
  stage "editable_$source"
  "$PYTHON" -m pip install --no-deps --no-build-isolation -e "$PROJECT_DIR/$source"
done

PYTHON_LIBDIR=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
export PATH="$VENV/bin:$PATH"
export LD_LIBRARY_PATH="$PYTHON_LIBDIR:$VENV/lib:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export MAX_JOBS=4
export TORCH_EXTENSIONS_DIR="$PROJECT_DIR/thirdparty/office-torch-extensions"
export OMP_NUM_THREADS=4
cd -- "$PROJECT_DIR"
stage cuda_import_check
"$PYTHON" -c 'import isaacgym; import torch; assert torch.cuda.is_available(); print("CUDA_READY", torch.__version__, torch.cuda.get_device_name(0))'

# The launcher remains independent of the SSH session.
cat > "$STATE_DIR/run.sh" <<'RUN'
#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
PYTHON="$PROJECT_DIR/thirdparty/office-rl-motion/bin/python"
PYTHON_LIBDIR=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
export LD_LIBRARY_PATH="$PYTHON_LIBDIR:$PROJECT_DIR/thirdparty/office-rl-motion/lib:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PATH="$PROJECT_DIR/thirdparty/office-rl-motion/bin:$PATH"
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled MAX_JOBS=4 OMP_NUM_THREADS=4
export TORCH_EXTENSIONS_DIR="$PROJECT_DIR/thirdparty/office-torch-extensions"
exec 8>"$PROJECT_DIR/operations/carry_office_state/training.lock"
flock -n 8 || { echo 'carry 正式训练已在运行。' >&2; exit 1; }
cd -- "$PROJECT_DIR"
exec "$PYTHON" -u "$PROJECT_DIR/operations/carry_resume_20261130/carry_resume.py" \
  --target-iteration 50000 --num-envs 4096
RUN

stage checkpoint_validation
"$PYTHON" -u "$SCRIPT_DIR/carry_resume.py" --validate-checkpoint
stage gpu_smoke
"$PYTHON" -u "$SCRIPT_DIR/carry_resume.py" --smoke 2>&1 | tee "$STATE_DIR/smoke.log"
grep -q '^CARRY_SMOKE_PASSED$' "$STATE_DIR/smoke.log"
grep -q '^CARRY_PHYSICS_ASSET_VERIFIED ' "$STATE_DIR/smoke.log"
grep -q '^CARRY_SCENE_VERIFIED ' "$STATE_DIR/smoke.log"
stage launch_training
"$PYTHON" - "$STATE_DIR" <<'PY'
from pathlib import Path
import subprocess, sys, time
state = Path(sys.argv[1])
with (state / 'training.log').open('ab', buffering=0) as log:
    process = subprocess.Popen(['bash', str(state / 'run.sh')], stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               close_fds=True)
(state / 'training.pid').write_text(str(process.pid) + '\n')
time.sleep(3)
if process.poll() is not None:
    raise SystemExit('训练启动后退出，请查看 ' + str(state / 'training.log'))
print('后台启动进程：', process.pid)
print('日志：', state / 'training.log')
print('等待模型加载及第一轮 PPO 更新……', flush=True)
deadline = time.monotonic() + 120
while time.monotonic() < deadline:
    text = (state / 'training.log').read_text(errors='replace')
    if process.poll() is not None:
        print(text[-6000:])
        raise SystemExit('正式训练进程已退出。')
    if ('CARRY_PHYSICS_ASSET_VERIFIED ' in text and 'CARRY_SCENE_VERIFIED ' in text
            and 'CARRY_TRAINING_START next_iteration=39001 target=50000' in text
            and 'Learning iteration 39001/50000' in text):
        print('CARRY_OFFICE_RUNNING：已观察到正式训练第 39001 轮完成。', flush=True)
        break
    time.sleep(2)
else:
    print('进程仍在启动，尚未确认首轮完成；请继续查看上述日志。', flush=True)
PY
tail -n 18 "$STATE_DIR/training.log"
