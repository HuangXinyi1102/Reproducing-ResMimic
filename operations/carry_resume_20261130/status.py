"""Read-only office diagnostics, streamed over SSH; does not import torch."""

from datetime import datetime, timezone
import fcntl
from importlib import metadata
import os
from pathlib import Path
import subprocess
import sys
import time

project = Path(sys.argv[1])
state = project / "operations/carry_office_state"
print("检查时间：", datetime.now(timezone.utc).isoformat(), flush=True)
lock_inodes = {}
for name in ["prepare.lock", "training.lock"]:
    path = state / name
    if not path.is_file():
        print(name, "尚未创建")
        continue
    stat = path.stat()
    lock_inodes[(stat.st_dev, stat.st_ino)] = name
    with path.open("rb") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(name, "被运行中的进程持有")
        else:
            print(name, "空闲")
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

print("\n相关进程及持锁文件的进程：")
uptime = float(Path("/proc/uptime").read_text().split()[0])
clock_ticks = os.sysconf("SC_CLK_TCK")
processes = 0
samples = {}
for proc in sorted(Path("/proc").iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else -1):
    if not proc.name.isdigit():
        continue
    try:
        if proc.stat().st_uid != os.geteuid():
            continue
        arguments = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        held = set()
        for descriptor in (proc / "fd").iterdir():
            try:
                st = descriptor.stat()
                name = lock_inodes.get((st.st_dev, st.st_ino))
                if name:
                    held.add(name)
            except OSError:
                pass
        relevant = ("office_prepare.sh" in arguments or "carry_resume.py" in arguments
                    or (str(project) in arguments and ("pip " in arguments or "/uv " in arguments)))
        if not relevant and not held:
            continue
        stat_fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        elapsed = max(0, int(uptime - int(stat_fields[19]) / clock_ticks))
        print("PID={} PPID={} state={} elapsed={}s lock_fds={}".format(
            proc.name, stat_fields[1], stat_fields[0], elapsed, ",".join(sorted(held)) or "none"))
        print("  " + arguments[:1200])
        try:
            io = dict(line.split(": ", 1) for line in (proc / "io").read_text().splitlines())
            print("  IO rchar={} wchar={} read_bytes={} write_bytes={}".format(
                io.get("rchar"), io.get("wchar"), io.get("read_bytes"), io.get("write_bytes")))
            samples[proc.name] = {
                "start": stat_fields[19],
                "cpu_ticks": int(stat_fields[11]) + int(stat_fields[12]),
                **{key: int(io.get(key, "0")) for key in ["rchar", "wchar", "read_bytes", "write_bytes"]},
            }
        except OSError:
            pass
        try:
            print("  等待位置：", (proc / "wchan").read_text().strip())
        except OSError:
            pass
        processes += 1
    except (OSError, ValueError, IndexError):
        continue
if not processes:
    print("未发现相关进程。")

if samples:
    print("\n正在观察 8 秒内的进程活动……", flush=True)
    started = time.monotonic()
    time.sleep(8)
    interval = time.monotonic() - started
    for pid, before in samples.items():
        proc = Path("/proc") / pid
        try:
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            if fields[19] != before["start"]:
                print("PID={} 原进程已结束。".format(pid))
                continue
            after = dict(line.split(": ", 1) for line in (proc / "io").read_text().splitlines())
            deltas = {key: int(after.get(key, "0")) - before[key]
                      for key in ["rchar", "wchar", "read_bytes", "write_bytes"]}
            cpu = int(fields[11]) + int(fields[12]) - before["cpu_ticks"]
            print("PID={} 采样增量：读取字符={} 写入字符={} 磁盘写入={} CPU={:.1f}%".format(
                pid, deltas["rchar"], deltas["wchar"], deltas["write_bytes"],
                100 * cpu / clock_ticks / interval))
            if cpu > 0 or any(value > 0 for value in deltas.values()):
                print("  已观察到处理或读写活动。")
            else:
                print("  这 8 秒未观察到活动；仍可能在等待网络，不能仅据此判定卡住。")
        except (OSError, ValueError, IndexError):
            print("PID={} 已退出或不可读取。".format(pid))

print("\n办公室独立环境中的包元数据（不导入 GPU 库）：")
packages = project / "thirdparty/office-rl-motion/lib/python3.8/site-packages"
installed = {}
if packages.is_dir():
    for distribution in metadata.distributions(path=[str(packages)]):
        name = distribution.metadata.get("Name", "").lower().replace("_", "-")
        installed[name] = distribution.version
for name in ["pip", "torch", "torchvision", "numpy", "scipy", "wandb", "isaacgym", "rsl-rl", "legged-gym", "pose"]:
    print("  {}: {}".format(name, installed.get(name, "此目录未检测到发行元数据")))

for name in ["prepare.log", "smoke.log", "training.log"]:
    path = state / name
    print("\n{}：".format(path))
    if not path.is_file():
        print("尚未生成。")
        continue
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 16000))
        lines = handle.read().decode(errors="replace").splitlines()
    print("\n".join(lines[-24:]))

print("\n办公室 GPU 状态：", flush=True)
try:
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv"],
                            capture_output=True, text=True, timeout=10)
    print(result.stdout.strip() or result.stderr.strip())
except (OSError, subprocess.TimeoutExpired) as error:
    print(type(error).__name__, str(error))
