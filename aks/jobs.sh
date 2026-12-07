#!/usr/bin/env bash
# Runs inside the vms-a100 pod:  nohup bash /work/code/aks/jobs.sh JOB [JOB ...] > /work/jobs.log 2>&1 &
# Expects /work/code (this project) and /work/vms_out (text cache, vectors, finished results; see
# docs/04_HOW_TO_RUN.md). Each job writes vms_out/logs/a100-<job>.log and .status ("ok" or what failed), and
# runs two processes on the one GPU, which keeps the A100 busier than one.
# Jobs:
#   motion-b   amount-of-motion screening, the half Kaggle's screen-motion-a does not do (shards 2, 3 of 4)
#   shared     the rest of the shared-vector test (E4)
#   seed1      speed screening, seed 1
#   vbench     VBench scores for every video in vms_out/sweep/confirm/videos
#   dolly      camera moving forward vs still (E6, camera take 2): record, vectors, calibrate, screen, analyse
#   motion-confirm  E6 confirmation for amount of motion (configs/motion_confirm.yaml)
#   long33     what Kaggle's long33-a/-b left of the 33-frame test (E7); needs their result tables in vms_out
#   dolly2     camera take 2b without style words: record, vectors, calibrate, confirmation-style run
#   pan        outcome-labelled pan vectors (steer.outcome), their screening, and the prompt-vector control;
#              needs vectors_camera.pt in vms_out
#   zoom       outcome-labelled zoom vectors and their screening
#   pan-reg, zoom-reg  the same recordings, regression vector with total motion held fixed (configs/pan_reg.yaml,
#              zoom_reg.yaml), and its screening; after pan / zoom
#   pan-confirm  confirmation of the pan screening with all three vectors (configs/pan_confirm.yaml,
#              pan_reg_confirm.yaml, pan_promptvec_confirm.yaml). For two pods, SHARDS="0/4 1/4" on one and
#              SHARDS="2/4 3/4" on the other (default "0/2 1/2": one pod does it all)
#   The w14b jobs run one process, not two: two 14B processes (about 38 GB each) ran out of GPU memory in the VAE
#   decode, and gave no speed-up anyway (5 Nov 2026: 71 s per video for two side by side, 66 s alone).
#   w14b-smoke  Wan2.1-14B: load in bf16, 6 unsteered videos (memory and time per video)
#   w14b-speed  Wan2.1-14B speed: record, vectors, the 1.3B screening grid over 40 blocks, then calibrate
#              (configs/w14b_screening.yaml)
#   w14b-pan   Wan2.1-14B pan direction: record, regression and difference vectors, confirmation-size sweep with
#              the regression vector (configs/w14b_pan.yaml)
#   w14b-speed-rest  the w14b-speed sweep and calibrate only, on a pod given vectors_speed_w14b.pt and the partial
#              sweep results (5 Nov 2026: moved from vms-a100 to vms-a100b to free one GPU; the sweep skips done rows)
set -u
cd /work/code
export VMS_OUTPUT=/work/vms_out VMS_TEXT_CACHE=/work/vms_out/cache/text_embeds.pt PYTHONUNBUFFERED=1
LOGS=$VMS_OUTPUT/logs
mkdir -p "$LOGS"

pairs() {  # pairs JOB "MODULE [SUBCOMMAND]" CONFIG SHARD_A SHARD_B: two processes side by side, one shard each
  local job=$1 mod=$2 cfg=$3 sa=$4 sb=$5 tag=${2#steer.}
  tag=${tag// /-}
  VMS_RUN=a100-$job python -m $mod --config "$cfg" --shard "$sa" > "$LOGS/a100-$job-$tag-${sa%/*}.log" 2>&1 &
  local a=$!
  VMS_RUN=a100-$job python -m $mod --config "$cfg" --shard "$sb" > "$LOGS/a100-$job-$tag-${sb%/*}.log" 2>&1 &
  local b=$!
  wait $a; local ca=$?; wait $b; local cb=$?
  return $(( ca > cb ? ca : cb ))
}

one() {  # one JOB "MODULE [SUBCOMMAND]" CONFIG: a single process
  local job=$1 mod=$2 cfg=$3 tag=${2#steer.}
  tag=${tag// /-}
  VMS_RUN=a100-$job python -m $mod --config "$cfg" --shard 0/1 > "$LOGS/a100-$job-$tag.log" 2>&1
}

run_job() {
  local job=$1 code=0
  echo "[$(date +%H:%M:%S)] $job: start"
  case $job in
    # Kaggle's screen-motion-a took shards 0 and 1 of 4, assigned before any motion results existed. The same
    # assignment comes out here only if no motion results are in vms_out yet, so keep them out of the inputs.
    motion-b) pairs motion-b steer.sweep configs/motion.yaml 2/4 3/4 || code=$? ;;
    shared)   pairs shared steer.sweep configs/shared_vector.yaml 0/2 1/2 || code=$? ;;
    seed1)    pairs seed1 steer.sweep configs/screening.yaml 0/2 1/2 || code=$? ;;
    dolly)
      { pairs dolly steer.collect configs/dolly.yaml 0/2 1/2 &&
        python -m steer.vectors --config configs/dolly.yaml > "$LOGS/a100-dolly-vectors.log" 2>&1 &&
        python -m steer.calibrate --config configs/dolly.yaml > "$LOGS/a100-dolly-calibrate.log" 2>&1 &&
        pairs dolly steer.sweep configs/dolly.yaml 0/2 1/2 &&
        python -m steer.analyze --config configs/dolly.yaml > "$LOGS/a100-dolly-analyze.log" 2>&1; } || code=$? ;;
    long33)   pairs long33 steer.sweep configs/long33.yaml 0/2 1/2 || code=$? ;;
    motion-confirm) pairs motion-confirm steer.sweep configs/motion_confirm.yaml 0/2 1/2 || code=$? ;;
    dolly2)
      { pairs dolly2 steer.collect configs/dolly2.yaml 0/2 1/2 &&
        python -m steer.vectors --config configs/dolly2.yaml > "$LOGS/a100-dolly2-vectors.log" 2>&1 &&
        python -m steer.calibrate --config configs/dolly2.yaml > "$LOGS/a100-dolly2-calibrate.log" 2>&1 &&
        pairs dolly2 steer.sweep configs/dolly2.yaml 0/2 1/2; } || code=$? ;;
    pan|zoom)
      { pairs $job "steer.outcome record" configs/$job.yaml 0/2 1/2 &&
        python -m steer.outcome vectors --config configs/$job.yaml > "$LOGS/a100-$job-vectors.log" 2>&1 &&
        pairs $job steer.sweep configs/$job.yaml 0/2 1/2 &&
        { [ $job = zoom ] || pairs pan-promptvec steer.sweep configs/pan_promptvec.yaml 0/2 1/2; }; } || code=$? ;;
    pan-reg|zoom-reg)
      { python -m steer.outcome vectors --config configs/${job/-/_}.yaml > "$LOGS/a100-$job-vectors.log" 2>&1 &&
        pairs $job steer.sweep configs/${job/-/_}.yaml 0/2 1/2; } || code=$? ;;
    w14b-smoke) one w14b-smoke steer.sweep configs/w14b_smoke.yaml || code=$? ;;
    w14b-speed)
      { one w14b-speed steer.collect configs/w14b_screening.yaml &&
        python -m steer.vectors --config configs/w14b_screening.yaml > "$LOGS/a100-w14b-speed-vectors.log" 2>&1 &&
        one w14b-speed steer.sweep configs/w14b_screening.yaml &&
        python -m steer.calibrate --config configs/w14b_screening.yaml > "$LOGS/a100-w14b-speed-calibrate.log" 2>&1
      } || code=$? ;;
    w14b-speed-rest)
      { one w14b-speed steer.sweep configs/w14b_screening.yaml &&
        python -m steer.calibrate --config configs/w14b_screening.yaml > "$LOGS/a100-w14b-speed-calibrate.log" 2>&1
      } || code=$? ;;
    w14b-pan)
      { one w14b-pan "steer.outcome record" configs/w14b_pan.yaml &&
        python -m steer.outcome vectors --config configs/w14b_pan.yaml > "$LOGS/a100-w14b-pan-vectors.log" 2>&1 &&
        python -m steer.outcome vectors --config configs/w14b_pan_diff.yaml > "$LOGS/a100-w14b-pan-diff-vectors.log" 2>&1 &&
        one w14b-pan steer.sweep configs/w14b_pan.yaml; } || code=$? ;;
    pan-confirm)
      for c in pan_confirm pan_reg_confirm pan_promptvec_confirm; do
        pairs ${c//_/-} steer.sweep configs/$c.yaml ${SHARDS:-0/2 1/2} || code=$?
      done ;;
    vbench)
      command -v unzip > /dev/null || apt-get install -y -qq wget unzip > /dev/null  # VBench fetches its models with these
      if [ ! -x /tmp/vbenv/bin/python ]; then
        python -m pip install -q uv && python -m uv venv --python 3.10 /tmp/vbenv &&
        python -m uv pip install --python /tmp/vbenv/bin/python torch==2.3.1 torchvision==0.18.1 \
          --index-url https://download.pytorch.org/whl/cu121 &&
        python -m uv pip install --python /tmp/vbenv/bin/python vbench "setuptools<70" &&
        VMS_RUN=a100 /tmp/vbenv/bin/python -m steer.vbench_eval --videos "$VMS_OUTPUT/sweep/confirm/videos" \
          --out "$VMS_OUTPUT/vbench/warmup.csv" --limit 1 || code=$?
      fi
      [ $code = 0 ] && { VMS_RUN=a100 /tmp/vbenv/bin/python -m steer.vbench_eval \
          --videos "$VMS_OUTPUT/sweep/confirm/videos" --out "$VMS_OUTPUT/vbench/confirm.csv" \
          > "$VMS_OUTPUT/logs/a100-vbench.log" 2>&1 || code=$?; } ;;
    *) echo "unknown job $job"; code=2 ;;
  esac
  local status=ok; [ $code = 0 ] || status="failed (exit $code)"
  echo "$status" > "$VMS_OUTPUT/logs/a100-$job.status"
  echo "[$(date +%H:%M:%S)] $job: $status"
  touch /work/heartbeat
}

# Current diffusers needs torch.accelerator (torch >= 2.6); the pytorch:2.5.1 image is older.
python -c "import torch; torch.accelerator" 2>/dev/null || python -m pip install -q torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128 || { echo "torch upgrade failed"; exit 1; }
python -m pip uninstall -y -q torchaudio 2>/dev/null  # the image's 2.5.1 build breaks diffusers' imports on torch 2.8
python -m pip install -q -r requirements.txt || { echo "pip install failed"; exit 1; }
# huggingface_hub's new HTTP client (httpx2) passes output_buffer_limit to brotli, which the image's brotli lacks
# (4 Nov 2026: every compressed download failed with "process() takes no keyword arguments").
python -m pip install -q -U brotli zstandard || { echo "brotli upgrade failed"; exit 1; }
# Download the models once, before the jobs. Unauthenticated Hugging Face downloads from the cluster stalled for good
# on 3 Nov 2026 (a 1.8 GB file stopped growing), so each attempt has a time limit and resumes the previous one.
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60
w14b=; for job in "$@"; do case $job in w14b-*) w14b=1 ;; esac; done  # the 14B transformer is 57 GB: only if needed
for attempt in 1 2 3 4 5 6 7; do
  [ $attempt = 7 ] && { echo "model download failed 6 times: stopping"; exit 1; }
  timeout 1200 python -c "
from huggingface_hub import snapshot_download as get
get('Wan-AI/Wan2.1-T2V-1.3B-Diffusers', allow_patterns=['model_index.json', 'transformer/*', 'vae/*', 'scheduler/*'])
if '$w14b': get('Wan-AI/Wan2.1-T2V-14B-Diffusers', allow_patterns=['model_index.json', 'transformer/*', 'vae/*', 'scheduler/*'])
get('facebook/dinov2-small'); get('openai/clip-vit-base-patch32', allow_patterns=['*.json', '*.txt', '*.safetensors'])
print('models ready')" && break
  echo "model download attempt $attempt failed or stalled; retrying"
done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch, diffusers, transformers; print('torch', torch.__version__, '| diffusers', diffusers.__version__, '| transformers', transformers.__version__)"
for job in "$@"; do run_job "$job"; done
echo "[$(date +%H:%M:%S)] all done"
