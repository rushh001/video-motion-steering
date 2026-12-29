"""Run the research stages on Kaggle from the laptop, through the Kaggle API.

One-time setup (see docs/04_HOW_TO_RUN.md): log in with `kaggle auth login` (or put an API token in
C:\\Users\\<you>\\.kaggle\\kaggle.json), and write your Kaggle username into kaggle/user.txt.

    python kaggle/push.py upload-code        # zip the project, create or update the private dataset <user>/vms-code
    python kaggle/push.py run encode         # push and start a stage (a private kernel <user>/vms-encode)
    python kaggle/push.py status encode      # queued / running / complete / error
    python kaggle/push.py fetch encode       # download its outputs to results/kaggle/encode and show the status

Stages, in order (each one reads the outputs of the stages it lists as sources):
    encode   CPU      encode every prompt with the umT5 text encoder           (no GPU quota used)
    bench    T4 x2    unit tests + real seconds per video                      <- encode
    collect  T4 x2    record activations for all contrast pairs               <- encode
    screen   T4 x2    vectors, calibration, screening sweep, analysis          <- encode, collect
    confirm  T4 x2    confirmation + shared-vector sweeps, analysis            <- encode, collect, screen
If a stage runs out of time, push it again under a new name that includes the first as a source:
    python kaggle/push.py run screen --name screen2 --source screen

A second Kaggle account (--account 2) uses the access token in ~/.kaggle/account2_token and the username in
kaggle/user2.txt. It cannot read account 1's private kernels, so copy what a stage needs into a dataset first:
    python kaggle/push.py upload-state --account 2 --from results/kaggle/encode/vms_out --from results/kaggle/confirm2/vms_out
    python kaggle/push.py run confirm --account 2 --state vms-state --name confirm-a --split 0/2
    python kaggle/push.py run confirm --account 2 --state vms-state --name confirm-b --split 1/2
--split k/K runs K kernels side by side on one job; each takes its share of the remaining work.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "kaggle" / "build"
CODE_PARTS = ["configs", "prompts", "steer", "tests", "third_party", "requirements.txt", "requirements-laptop.txt",
              "README.md"]
# Account 1 uses the normal Kaggle login; account n >= 2 reads its token from ~/.kaggle/account<n>_token.
ACCOUNT_TOKENS = {str(n): Path.home() / ".kaggle" / f"account{n}_token" for n in range(2, 10)}
STATE_FILES = ["cache/text_embeds.pt", "vectors_*.pt", "ranges_*.pt", "activations/*/settings.json",
               "sweep/*/results*.csv"]  # what a stage on another account needs; no videos or raw activations
KAGGLE_ENV = None  # environment for the Kaggle CLI; set per account in main()

# VBench pins old libraries (transformers 4.33, numpy < 2, decord) that have no builds for Kaggle's Python 3.13, so it
# gets its own Python 3.10 environment; commands starting with /tmp/vbenv/bin/python run in it.
VBENCH_ENV = [
    ["-m", "pip", "install", "-q", "uv"],
    ["-m", "uv", "venv", "--python", "3.10", "/tmp/vbenv"],
    ["-m", "uv", "pip", "install", "--python", "/tmp/vbenv/bin/python", "torch==2.3.1", "torchvision==0.18.1",
     "--index-url", "https://download.pytorch.org/whl/cu121"],
    ["-m", "uv", "pip", "install", "--python", "/tmp/vbenv/bin/python", "vbench", "setuptools<70"],  # CLIP needs pkg_resources
    # VBench downloads its models on first use; two GPU processes doing that at once corrupt the RAFT zip. So one
    # process scores one video first, which fetches every model.
    ["/tmp/vbenv/bin/python", "-m", "steer.vbench_eval", "--videos", "{OUT}/sweep/confirm/videos",
     "--out", "{OUT}/vbench/warmup.csv", "--limit", "1"],
]

COGX_TEXT = [
    ["-m", "steer.text_cache", "--config", "configs/cogx.yaml", "--out", "{OUT}/cache/text_embeds_cogx2b.pt",
     "--device", "cuda", "--dtype", "float16"],
    ["-m", "steer.text_cache", "--config", "configs/cogx_free.yaml", "--out", "{OUT}/cache/text_embeds_cogx2b.pt",
     "--device", "cuda", "--dtype", "float16"],
]

STAGES = {
    "encode": {"gpu": False, "sources": [], "commands": [
        ["-m", "steer.text_cache", "--config", "configs/default.yaml", "--out", "{OUT}/cache/text_embeds.pt"],
    ]},
    "bench": {"gpu": True, "sources": ["encode"], "commands": [
        ["-m", "pytest", "-q", "-p", "no:cacheprovider"],
        ["-m", "steer.bench", "--config", "configs/default.yaml"],
    ]},
    "collect": {"gpu": True, "sources": ["encode"], "commands": [
        ["ALL_GPUS", "-m", "steer.collect", "--config", "configs/screening.yaml"],
    ]},
    "screen": {"gpu": True, "sources": ["encode", "collect"], "commands": [
        ["-m", "steer.vectors", "--config", "configs/screening.yaml"],
        ["-m", "steer.calibrate", "--config", "configs/screening.yaml"],
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/screening.yaml"],
        ["-m", "steer.analyze", "--config", "configs/screening.yaml"],
    ]},
    "smoke": {"gpu": True, "sources": ["encode", "collect", "screen"], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/smoke.yaml"],
        ["-m", "steer.analyze", "--config", "configs/smoke.yaml"],
    ]},
    "dose": {"gpu": True, "sources": ["encode", "collect", "screen"], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/dose.yaml"],
        ["-m", "steer.analyze", "--config", "configs/dose.yaml"],
    ]},
    "smoke-confirm": {"gpu": True, "sources": ["encode", "collect", "screen"], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/smoke_confirm.yaml"],
        ["-m", "steer.analyze", "--config", "configs/smoke_confirm.yaml"],
    ]},
    "confirm": {"gpu": True, "sources": ["encode", "collect", "screen"], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/confirm.yaml"],
        ["-m", "steer.analyze", "--config", "configs/confirm.yaml"],
    ]},
    # Speed screening with seed 1 added (screening.yaml has seeds [0, 1]); seed 0's results come in via --source/--state.
    "screen-seed1": {"gpu": True, "sources": ["encode", "collect", "screen"], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/screening.yaml"],
        ["-m", "steer.analyze", "--config", "configs/screening.yaml"],
    ]},
    # E6: record, build vectors and calibrate (one kernel: vectors need every recording), then screen (can be split).
    "prep-camera": {"gpu": True, "sources": ["encode"], "commands": [
        ["ALL_GPUS", "-m", "steer.collect", "--config", "configs/camera.yaml"],
        ["-m", "steer.vectors", "--config", "configs/camera.yaml"],
        ["-m", "steer.calibrate", "--config", "configs/camera.yaml"],
    ]},
    "screen-camera": {"gpu": True, "sources": ["encode", "prep-camera"], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/camera.yaml"],
        ["-m", "steer.analyze", "--config", "configs/camera.yaml"],
    ]},
    "prep-motion": {"gpu": True, "sources": ["encode"], "commands": [
        ["ALL_GPUS", "-m", "steer.collect", "--config", "configs/motion.yaml"],
        ["-m", "steer.vectors", "--config", "configs/motion.yaml"],
        ["-m", "steer.calibrate", "--config", "configs/motion.yaml"],
    ]},
    "screen-motion": {"gpu": True, "sources": ["encode", "prep-motion"], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/motion.yaml"],
        ["-m", "steer.analyze", "--config", "configs/motion.yaml"],
    ]},
    # E7: 33 frames. bench first (time and memory at 33 frames), then its own recordings, vectors and ranges.
    "prep-long33": {"gpu": True, "sources": ["encode"], "commands": [
        ["-m", "steer.bench", "--config", "configs/long33.yaml"],
        ["ALL_GPUS", "-m", "steer.collect", "--config", "configs/long33.yaml"],
        ["-m", "steer.vectors", "--config", "configs/long33.yaml"],
        ["-m", "steer.calibrate", "--config", "configs/long33.yaml"],
    ]},
    # E6 camera pilot: which camera instruction does the model follow? Encode its new prompts (CPU, adds to the
    # text cache from "encode"), then generate the prompt-only videos.
    "encode-pilot": {"gpu": False, "sources": ["encode"], "commands": [
        ["-m", "steer.text_cache", "--config", "configs/camera_pilot.yaml", "--out", "{OUT}/cache/text_embeds.pt"],
    ]},
    # Encodes prompts added since (e.g. new directions) on top of the last cache. Run it as --name encode-more2,
    # encode-more3, ...: its outputs are read from "encode-more" plus any --source, merged in name order, so the
    # newest (largest) cache is copied last.
    "encode-more": {"gpu": False, "sources": ["encode-more"], "commands": [
        ["-m", "steer.text_cache", "--config", "configs/default.yaml", "--out", "{OUT}/cache/text_embeds.pt"],
    ]},
    "camera-pilot": {"gpu": True, "sources": ["encode-pilot"], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/camera_pilot.yaml"],
    ]},
    # Continues prep-long33 when its time budget ran out after recording (pass --source prep-long33); skips the bench.
    "prep-long33-rest": {"gpu": True, "sources": ["encode", "prep-long33"], "commands": [
        ["-m", "steer.vectors", "--config", "configs/long33.yaml"],
        ["-m", "steer.calibrate", "--config", "configs/long33.yaml"],
    ]},
    "long33": {"gpu": True, "sources": ["encode", "prep-long33"], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/long33.yaml"],
        ["-m", "steer.analyze", "--config", "configs/long33.yaml"],
    ]},
    # E7: VBench on the confirmation videos. Each account scores the videos its own kernels made (pass them as
    # --source); "vbench-smoke" scores 4 videos per GPU first, to check the install and the output format.
    "vbench-smoke": {"gpu": True, "sources": [], "commands": VBENCH_ENV + [
        ["ALL_GPUS", "/tmp/vbenv/bin/python", "-m", "steer.vbench_eval", "--videos", "{OUT}/sweep/confirm/videos",
         "--out", "{OUT}/vbench/confirm.csv", "--limit", "4"],
    ]},
    "vbench": {"gpu": True, "sources": [], "commands": VBENCH_ENV + [
        ["ALL_GPUS", "/tmp/vbenv/bin/python", "-m", "steer.vbench_eval", "--videos", "{OUT}/sweep/confirm/videos",
         "--out", "{OUT}/vbench/confirm.csv"],
    ]},
    "stepmap": {"gpu": True, "sources": ["encode", "collect", "screen"], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/stepmap.yaml"],
        ["-m", "steer.analyze", "--config", "configs/stepmap.yaml"],
    ]},
    # E4 writes into confirm's folder (same config name), so its per-step "add" results are reused, not redone.
    "shared": {"gpu": True, "sources": ["encode", "collect", "screen", "confirm"], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/confirm.yaml"],  # finishes any confirm leftovers first
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/shared_vector.yaml"],
        ["-m", "steer.analyze", "--config", "configs/confirm.yaml"],
    ]},
    # Paper runs, Dec 2026 (no A100 any more). Each reads a state dataset: run with --state vms-state after
    # upload-state from results/kaggle/encode-more2/vms_out (text cache) and results/combined/vms_out.
    # K1: encode the VBench prompts (CPU), then the speed and pan tests on them (split over kernels).
    "encode-free": {"gpu": False, "sources": [], "commands": [
        ["-m", "steer.text_cache", "--config", "configs/speed_free.yaml", "--out", "{OUT}/cache/text_embeds.pt"],
        ["-m", "steer.text_cache", "--config", "configs/pan_free.yaml", "--out", "{OUT}/cache/text_embeds.pt"],
    ]},
    "free": {"gpu": True, "sources": [], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/speed_free.yaml"],
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/pan_free.yaml"],
        ["-m", "steer.analyze", "--config", "configs/speed_free.yaml"],
        ["-m", "steer.analyze", "--config", "configs/pan_free.yaml"],
    ]},
    # K2: steer both guidance passes.
    "both-passes": {"gpu": True, "sources": [], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/confirm_both.yaml"],
        ["-m", "steer.analyze", "--config", "configs/confirm_both.yaml"],
    ]},
    # K3: seconds per video at 49 and 81 frames on a T4, then a few 81-frame videos steered with the 17-frame vectors.
    "long-smoke": {"gpu": True, "sources": [], "commands": [
        ["-m", "steer.bench", "--config", "configs/long49_speed.yaml"],
        ["-m", "steer.bench", "--config", "configs/long81_speed.yaml"],
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/long81_speed_smoke.yaml"],
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/long81_pan_smoke.yaml"],
    ]},
    # K3 main: speed and pan at 81 frames (about 25 min per video on a T4, scoring included; split over kernels).
    "long81": {"gpu": True, "sources": [], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/long81_speed.yaml"],
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/long81_pan.yaml"],
        ["-m", "steer.analyze", "--config", "configs/long81_speed.yaml"],
    ]},
    # Second model family, CogVideoX-2B (Dec 2026). First run: encode its prompts with its own T5 on the GPU (fp16, as
    # its pipeline does), then seconds per video at three settings, then four recordings to check the hooks. Needs no
    # earlier outputs.
    "cogx-start": {"gpu": True, "sources": [], "commands": COGX_TEXT + [
        ["-m", "pytest", "-q", "-p", "no:cacheprovider"],
        ["-m", "steer.bench", "--config", "configs/cogx_f25.yaml"],
        ["ALL_GPUS", "-m", "steer.collect", "--config", "configs/cogx_f25.yaml", "--limit", "1"],
        ["-m", "steer.bench", "--config", "configs/cogx.yaml"],
        ["-m", "steer.bench", "--config", "configs/cogx_s50.yaml"],
    ]},
    # CogVideoX stages start with COGX_TEXT: it encodes the prompts only if the kernel was not given the cache
    # (it is 780 MB, so it is not copied to other accounts; encoding takes about 5 min on a T4).
    # Record the speed pairs (pass --source cogx-start for its cache; --split 0/2 and 1/2 for two kernels).
    "cogx-collect": {"gpu": True, "sources": [], "commands": COGX_TEXT + [
        ["ALL_GPUS", "-m", "steer.collect", "--config", "configs/cogx_f25.yaml"],
    ]},
    # Build the speed vector from every recording (pass the collect kernels as --source), then the dose test.
    "cogx-vec": {"gpu": True, "sources": [], "commands": COGX_TEXT + [
        ["-m", "steer.vectors", "--config", "configs/cogx_f25.yaml"],
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/cogx_dose.yaml"],
        ["-m", "steer.analyze", "--config", "configs/cogx_dose.yaml"],
    ]},
    # Where and when on CogVideoX: the screening grid (--split k/K over kernels; other accounts need --state with
    # the vector from cogx-vec).
    "cogx-screen": {"gpu": True, "sources": [], "commands": COGX_TEXT + [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/cogx_screening.yaml"],
        ["-m", "steer.analyze", "--config", "configs/cogx_screening.yaml"],
    ]},
    # Natural ranges of the speed projection, for the cap (40 unsteered runs on one GPU, about 2 h).
    "cogx-calib": {"gpu": True, "sources": [], "commands": COGX_TEXT + [
        ["-m", "steer.calibrate", "--config", "configs/cogx_f25.yaml"],
    ]},
    # Steering vs rewording the prompt, and add vs cap, on held-out prompts (needs the vector and the ranges).
    "cogx-confirm": {"gpu": True, "sources": [], "commands": COGX_TEXT + [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/cogx_confirm.yaml"],
        ["-m", "steer.analyze", "--config", "configs/cogx_confirm.yaml"],
    ]},
    # Pan on CogVideoX. Record 30 scenes x 8 seeds of "the camera pans quickly" (--split 0/2 and 1/2 on ONE account:
    # the vector kernel needs every recording, and raw activations are not copied between accounts).
    "cogx-pan-record": {"gpu": True, "sources": [], "commands": COGX_TEXT + [
        ["ALL_GPUS", "-m", "steer.outcome", "record", "--config", "configs/cogx_pan.yaml"],
    ]},
    # Both pan vectors from the recordings (pass the record kernels as --source), then the dose test.
    "cogx-pan-vec": {"gpu": True, "sources": [], "commands": COGX_TEXT + [
        ["-m", "steer.outcome", "vectors", "--config", "configs/cogx_pan.yaml"],
        ["-m", "steer.outcome", "vectors", "--config", "configs/cogx_pan_reg.yaml"],
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/cogx_pan_dose.yaml"],
        ["-m", "steer.analyze", "--config", "configs/cogx_pan_dose.yaml"],
    ]},
    # When is the pan set on CogVideoX: four step windows on blocks 15-19 (--source cogx-pan-vec; --split k/K).
    "cogx-pan-screen": {"gpu": True, "sources": [], "commands": COGX_TEXT + [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/cogx_pan_screening.yaml"],
        ["-m", "steer.analyze", "--config", "configs/cogx_pan_screening.yaml"],
    ]},
    # Pan on held-out scenes against the prompt edits (--source cogx-pan-vec on its account, --state elsewhere;
    # --split k/K over kernels).
    "cogx-pan-confirm": {"gpu": True, "sources": [], "commands": COGX_TEXT + [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/cogx_pan_reg_confirm.yaml"],
        ["-m", "steer.analyze", "--config", "configs/cogx_pan_reg_confirm.yaml"],
    ]},
    # Learned-slider baseline (Dec 2026): TokenDial's released motion slider in our Wan2.1-1.3B pipeline. Dose test
    # at 17 and 33 frames on screening prompts 0-1; needs only the text cache (--state vms-state-td).
    "tokendial-dose": {"gpu": True, "sources": [], "commands": [
        ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_tokendial.py"],
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/tokendial_dose.yaml"],
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/tokendial_dose_f33.yaml"],
        ["-m", "steer.analyze", "--config", "configs/tokendial_dose.yaml"],
        ["-m", "steer.analyze", "--config", "configs/tokendial_dose_f33.yaml"],
    ]},
    # Held-out comparison: the slider on the confirm prompts (17 frames, 2 seeds) and the long33 prompts (33 frames).
    # Needs --state with the confirm and long33 results (vms-state-td) so the reference videos count as done; --split
    # k/K over kernels. Analysis runs locally once every part is merged.
    "tokendial-confirm": {"gpu": True, "sources": [], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/confirm_tokendial.yaml"],
    ]},
    "tokendial-long33": {"gpu": True, "sources": [], "commands": [
        ["ALL_GPUS", "-m", "steer.sweep", "--config", "configs/long33_tokendial.yaml"],
    ]},
}


def kaggle_cmd() -> list[str]:
    exe = shutil.which("kaggle", path=str(Path(sys.executable).parent)) or shutil.which("kaggle")
    if not exe:
        sys.exit("Kaggle CLI not found. Install it in this environment:  pip install kaggle")
    return [exe]


def kaggle(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(kaggle_cmd() + list(args), capture_output=True, text=True, env=KAGGLE_ENV)
    text = proc.stdout + proc.stderr
    if "Authentication required" in text or "was denied" in text:
        # The CLI reports an expired login as a missing or private kernel; say what it really is.
        fix = ("the token in ~/.kaggle/account2_token is invalid or revoked" if KAGGLE_ENV
               else "run:  .venv\\Scripts\\kaggle.exe auth login --force")
        sys.exit(f"Kaggle login expired or missing on this laptop: {fix}\n(kaggle said: {text.strip()[:200]})")
    if check and proc.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


def username(arg: str | None, account: str = "1") -> str:
    if arg:
        return arg
    if account != "1":
        user_file = ROOT / "kaggle" / f"user{account}.txt"
        if not user_file.exists():
            sys.exit(f"write account {account}'s Kaggle username into {user_file}")
        return user_file.read_text().strip()
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    user_file = ROOT / "kaggle" / "user.txt"  # your Kaggle username (not secret), one line
    if user_file.exists() and user_file.read_text().strip():
        return user_file.read_text().strip()
    cfg_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    try:
        return json.loads((cfg_dir / "kaggle.json").read_text())["username"]
    except (OSError, KeyError, ValueError):
        sys.exit("Kaggle username unknown: write it into kaggle/user.txt, pass --user <name>, or set KAGGLE_USERNAME")


def build_code_zip(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "vms-code.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for part in CODE_PARTS:
            p = ROOT / part
            files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
            for f in files:
                if "__pycache__" in f.parts or f.suffix == ".pyc":
                    continue
                z.write(f, Path("video-motion-steering") / f.relative_to(ROOT))
    return zpath


def build_state_zip(dest: Path, sources: list[Path]) -> Path:
    """vms-state.zip with the STATE_FILES of each source vms_out folder; a later source wins on the same path."""
    files = {}
    for src in sources:
        for pattern in STATE_FILES:
            for f in src.glob(pattern):
                files[f.relative_to(src).as_posix()] = f
    if not files:
        sys.exit(f"nothing to upload: no {STATE_FILES} under {[str(s) for s in sources]}")
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "vms-state.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, f in sorted(files.items()):
            z.write(f, Path("vms_out") / rel)
    print(f"{len(files)} files: " + ", ".join(sorted(files)))
    return zpath


def upload_dataset(user: str, slug: str, zpath: Path) -> None:
    dest = zpath.parent
    (dest / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=2))
    exists = kaggle("datasets", "status", f"{user}/{slug}", check=False).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(dest), "-m", time.strftime("update %Y-%m-%d %H:%M"))
    else:
        kaggle("datasets", "create", "-p", str(dest))
    print(f"{'updated' if exists else 'created'} private dataset {user}/{slug} ({zpath.stat().st_size / 1e6:.1f} MB)")
    wait_dataset_ready(user, slug)
    if exists:  # "ready" comes before the new version is served: a kernel pushed 6 s later still got the old one
        print("waiting 2 min for Kaggle to serve the new version")
        time.sleep(120)


def upload_code(user: str) -> None:
    dest = BUILD / "dataset"
    shutil.rmtree(dest, ignore_errors=True)
    upload_dataset(user, "vms-code", build_code_zip(dest))


def wait_dataset_ready(user: str, slug: str = "vms-code", timeout: int = 600) -> None:
    start = time.time()
    while time.time() - start < timeout:
        out = kaggle("datasets", "status", f"{user}/{slug}", check=False).stdout.strip().lower()
        if "ready" in out:
            print("dataset ready")
            return
        time.sleep(15)
    print("dataset still processing; the kernel may need to be pushed again in a few minutes")


def build_kernel(user: str, stage: str, name: str, extra_sources: list[str], hours: float,
                 split: str = "0/1", state: str | None = None) -> Path:
    spec = STAGES[stage]
    k, kernels = (int(x) for x in split.split("/"))
    dest = BUILD / "kernels" / name
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    runner = (ROOT / "kaggle" / "stage_runner.py").read_text(encoding="utf-8")
    runner = runner.replace('STAGE = "__STAGE__"', f"STAGE = {name!r}")
    runner = runner.replace("COMMANDS = []  # __COMMANDS__", f"COMMANDS = {json.dumps(spec['commands'])}")
    runner = runner.replace("HOURS = 10.0  # __HOURS__", f"HOURS = {float(hours)!r}")
    runner = runner.replace("SPLIT = (0, 1)  # __SPLIT__", f"SPLIT = ({k}, {kernels})  #")
    (dest / "run.py").write_text(runner, encoding="utf-8")
    # With a state dataset the stage reads it instead of the earlier stages' kernels (which may be on another account).
    sources = list(dict.fromkeys(([] if state else spec["sources"]) + extra_sources))
    meta = {
        "id": f"{user}/vms-{name}",
        "title": f"vms-{name}",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": spec["gpu"],
        "enable_internet": True,
        "dataset_sources": [f"{user}/vms-code"] + ([f"{user}/{state}"] if state else []),
        "kernel_sources": [f"{user}/vms-{s}" for s in sources],
        "competition_sources": [],
        "model_sources": [],
    }
    if spec["gpu"]:
        meta["machine_shape"] = "NvidiaTeslaT4"  # T4 x2 in the Kaggle CLI docs
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["upload-code", "upload-state", "run", "status", "fetch", "build"])
    ap.add_argument("stage", nargs="?", choices=list(STAGES))
    ap.add_argument("--name", help="kernel name suffix (default: the stage name)")
    ap.add_argument("--source", action="append", default=[], help="extra earlier kernel to read outputs from")
    ap.add_argument("--user", help="Kaggle username (default: from kaggle.json)")
    ap.add_argument("--hours", type=float, default=10.0,
                    help="stop the stage cleanly after this many hours (Kaggle kills runs at 12 h)")
    ap.add_argument("--videos", action="store_true", help="fetch: also download the mp4s")
    ap.add_argument("--everything", action="store_true",
                    help="fetch: also download the inputs each stage re-saves (activations, text cache, calibration)")
    ap.add_argument("--account", default="1", choices=["1", *ACCOUNT_TOKENS], help="which Kaggle account to use")
    ap.add_argument("--state", help="run: read this dataset (from upload-state) instead of the earlier stages' kernels; "
                    "upload-state: the dataset to write (default vms-state)")
    ap.add_argument("--from", dest="state_from", action="append", default=[],
                    help="upload-state: a local vms_out folder to take files from (repeatable; later ones win)")
    ap.add_argument("--split", default="0/1", help="run: k/K, this kernel is part k of K kernels sharing one job")
    args = ap.parse_args()
    if args.action not in ("upload-code", "upload-state") and not args.stage:
        ap.error("this action needs a stage")
    global KAGGLE_ENV
    if args.account != "1":
        token = ACCOUNT_TOKENS[args.account]
        if not token.exists():
            sys.exit(f"account {args.account} needs its access token in {token}")
        KAGGLE_ENV = dict(os.environ, KAGGLE_API_TOKEN=str(token))  # a path: the CLI reads the token from the file
    name = args.name or args.stage
    user = username(args.user, args.account)
    kid = f"{user}/vms-{name}"

    if args.action == "upload-code":
        upload_code(user)
    elif args.action == "upload-state":
        dest = BUILD / f"state-{args.account}"
        shutil.rmtree(dest, ignore_errors=True)
        upload_dataset(user, args.state or "vms-state", build_state_zip(dest, [Path(p) for p in args.state_from]))
    elif args.action == "build":
        print(f"kernel folder: {build_kernel(user, args.stage, name, args.source, args.hours, args.split, args.state)}")
    elif args.action == "run":
        folder = build_kernel(user, args.stage, name, args.source, args.hours, args.split, args.state)
        extra = ["--accelerator", "NvidiaTeslaT4"] if STAGES[args.stage]["gpu"] else []
        out = kaggle("kernels", "push", "-p", str(folder), *extra)
        print(out.stdout.strip())
        print(f"started {kid}. Check with:  python kaggle/push.py status {args.stage}"
              + (f" --name {name}" if args.name else "") + (f" --account {args.account}" if args.account != "1" else ""))
    elif args.action == "status":
        proc = kaggle("kernels", "status", kid, check=False)
        if not proc.stdout.strip():  # e.g. a network error: show it instead of printing nothing
            sys.exit(f"no status from Kaggle:\n{proc.stderr.strip()[-500:]}")
        print(proc.stdout.strip())
    elif args.action == "fetch":
        dest = ROOT / "results" / "kaggle" / name
        dest.mkdir(parents=True, exist_ok=True)
        # Each stage re-saves the outputs it was given; by default skip those big inputs (and the videos).
        pattern = "" if args.everything else r"(?!.*(activations|cache|calibration)/)"
        if not args.videos:
            pattern += r"(?!.*\.mp4$)"
        extra = ["--file-pattern", "^" + pattern] if pattern else []
        print(kaggle("kernels", "output", kid, "-p", str(dest), *extra).stdout.strip()[-1500:])
        status = list(dest.rglob(f"{name}.status"))
        print(f"\noutputs in {dest}")
        print("stage status: " + (status[0].read_text().strip() if status else "no status file (still running, or "
                                  "the stage crashed before finishing; see the .log files)"))


if __name__ == "__main__":
    main()
