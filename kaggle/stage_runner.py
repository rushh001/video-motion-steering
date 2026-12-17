"""Runs one research stage inside a Kaggle kernel. Do not run this locally.

kaggle/push.py copies this file into a kernel folder and fills in STAGE and COMMANDS. At run time it:
1. finds the project code in the attached `vms-code` dataset (a zip or an unpacked folder) and copies it to /tmp/vms,
2. merges the `vms_out` folders of earlier stages (attached as kernel sources) into /kaggle/working/vms_out,
3. installs requirements and runs the stage's commands, streaming their output into the kernel log,
4. writes vms_out/logs/<stage>.log and vms_out/logs/<stage>.status ("ok", "partial: ..." or what failed).
Only /kaggle/working/vms_out is kept as the kernel's output.

Kaggle kills a run at 12 h, possibly losing its outputs. So after HOURS the runner interrupts the running command
itself (Ctrl+C, then kill), skips the rest and exits normally. Every script resumes, so the stage can be pushed again
with --source <this stage> to continue.
"""
import glob
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile

STAGE = "__STAGE__"
COMMANDS = []  # __COMMANDS__
HOURS = 10.0  # __HOURS__
SPLIT = (0, 1)  # __SPLIT__: this kernel is part k of K kernels sharing one job; its GPUs take shards k*G .. k*G+G-1

WORK = "/kaggle/working"
OUT = f"{WORK}/vms_out"
CODE = "/tmp/vms"
LOGS = f"{OUT}/logs"
START = time.time()
LIVE = []  # running child processes, for the time-budget watchdog
TIME_UP = threading.Event()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(f"{LOGS}/{STAGE}.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def find_code():
    hooks = [h for h in glob.glob("/kaggle/input/**/steer/hooks.py", recursive=True) if "vms_out" not in h]
    preferred = [h for h in hooks if "vms-code" in h]
    if preferred:
        return os.path.dirname(os.path.dirname(preferred[0]))
    zips = glob.glob("/kaggle/input/**/vms-code.zip", recursive=True)
    if zips:
        shutil.rmtree("/tmp/vms_zip", ignore_errors=True)
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall("/tmp/vms_zip")
        found = glob.glob("/tmp/vms_zip/**/steer/hooks.py", recursive=True)
        if found:
            return os.path.dirname(os.path.dirname(found[0]))
    if hooks:
        return os.path.dirname(os.path.dirname(hooks[0]))
    raise SystemExit("project code not found under /kaggle/input (is the vms-code dataset attached?)")


def stop_at_deadline(grace=120):
    time.sleep(max(0.0, START + HOURS * 3600 - time.time()))
    TIME_UP.set()
    log(f"time budget of {HOURS:g} h reached: interrupting so the outputs are saved")
    for p in list(LIVE):
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
    time.sleep(grace)
    for p in list(LIVE):
        if p.poll() is None:
            p.kill()


def argv(cmd):
    """A command whose first item is an absolute path runs that program (e.g. a separate Python); else this Python."""
    return list(cmd) if cmd[0].startswith("/") else [sys.executable] + list(cmd)


def run(cmd, env, logfile=None):
    full = argv(cmd)
    log("$ " + " ".join(full[:1] if cmd[0].startswith("/") else ["python"]) + " " + " ".join(full[1:]))
    with subprocess.Popen(full, cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as p:
        LIVE.append(p)
        for line in p.stdout:
            print(line, end="", flush=True)
            if logfile:
                logfile.write(line)
        return p.wait()


def run_on_all_gpus(cmd, env, gpus):
    k, kernels = SPLIT
    if gpus < 2:
        return run(cmd + ["--shard", f"{k}/{kernels}", "--device", "cuda"], env)
    total = kernels * gpus
    log(f"$ python {' '.join(cmd)}  (split over {gpus} GPUs, shards {k * gpus}-{k * gpus + gpus - 1} of {total})")
    procs, files = [], []
    for i in range(gpus):
        f = open(f"{LOGS}/{STAGE}_gpu{i}.log", "a", encoding="utf-8")
        files.append(f)
        procs.append(subprocess.Popen(argv(cmd) + ["--shard", f"{k * gpus + i}/{total}", "--device", f"cuda:{i}"],
                                      cwd=CODE, env=env, stdout=f, stderr=subprocess.STDOUT))
        LIVE.append(procs[-1])
    codes = [p.wait() for p in procs]
    for i, f in enumerate(files):
        f.close()
        tail = open(f"{LOGS}/{STAGE}_gpu{i}.log", encoding="utf-8").read().splitlines()[-5:]
        log(f"GPU {i} exit {codes[i]}:\n  " + "\n  ".join(tail))
    return max(codes)


def main():
    os.makedirs(LOGS, exist_ok=True)
    threading.Thread(target=stop_at_deadline, daemon=True).start()
    for prev in sorted(glob.glob("/kaggle/input/**/vms_out", recursive=True)):
        if os.path.isdir(prev):
            shutil.copytree(prev, OUT, dirs_exist_ok=True)
            log(f"merged earlier outputs from {prev}")
    src = find_code()
    shutil.rmtree(CODE, ignore_errors=True)
    shutil.copytree(src, CODE, ignore=shutil.ignore_patterns("__pycache__"))
    log(f"stage {STAGE}: code from {src}")

    env = dict(os.environ, VMS_OUTPUT=OUT, VMS_RUN=STAGE, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    cache = f"{OUT}/cache/text_embeds.pt"
    if os.path.exists(cache):
        env["VMS_TEXT_CACHE"] = cache
    if run(["-m", "pip", "install", "-q", "-r", "requirements.txt"], env) != 0:
        raise SystemExit("pip install failed")

    try:
        import torch

        gpus = torch.cuda.device_count()
    except Exception:
        gpus = 0
    log(f"GPUs visible: {gpus}")

    status = "ok"
    for cmd in COMMANDS:
        cmd = [c.replace("{OUT}", OUT) for c in cmd]
        if not TIME_UP.is_set():
            if cmd[0] == "ALL_GPUS":
                code = run_on_all_gpus(cmd[1:], env, gpus)
            else:  # its output also goes to logs/<stage>_cmd.log, which is easier to read than the kernel log
                with open(f"{LOGS}/{STAGE}_cmd.log", "a", encoding="utf-8") as out:
                    code = run(cmd, env, out)
        if TIME_UP.is_set():
            how = (f"Push it again with a new --name and --source {STAGE} to continue" if SPLIT[1] == 1 else
                   "It was one of several split kernels: to continue, the new kernel must see all their results "
                   "(fetch them, upload-state the merged CSVs, run with --state and no --split)")
            status = f"partial: the {HOURS:g} h time budget ran out at: {' '.join(cmd)}. {how}"
            log(status)
            break
        if code != 0:
            status = f"failed (exit {code}): {' '.join(cmd)}"
            log(status)
            break
    with open(f"{LOGS}/{STAGE}.status", "w", encoding="utf-8") as f:
        f.write(status + "\n")
    log(f"stage {STAGE} finished: {status}")


if __name__ == "__main__":
    main()
