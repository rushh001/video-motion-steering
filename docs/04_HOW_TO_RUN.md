# How to run

There are two ways to run this.

- **Recommended: drive Kaggle from the laptop.** The Kaggle API starts each stage on Kaggle and brings the results back. You never open a notebook. Prompt encoding also runs on a free Kaggle CPU machine, so the laptop never downloads the 22.7 GB text encoder.
- **Manual:** sections 1–6 below, using the laptop and a Kaggle notebook.

Each script can be re-run safely: it skips work that is already saved.

## Recommended: drive Kaggle from the laptop

**One-time setup:**

1. On kaggle.com (your account), go to *Settings → Phone verification* and verify your number. Kaggle needs this before it allows GPUs and internet access.
2. Log the laptop in. In a PowerShell terminal:
   ```powershell
   cd "D:\Research and Test\video-motion-steering"
   .\.venv\Scripts\kaggle.exe auth login
   ```
   A browser opens; sign in and approve. The alternative: *Settings → API → Create New Token*, then save the downloaded `kaggle.json` to `C:\Users\mhusain\.kaggle\kaggle.json`. Never paste the token into a chat.
3. Write your Kaggle username (from your profile URL, `kaggle.com/<username>`) into `kaggle\user.txt`.

**Run the stages in order.** Wait for each one to finish before starting the next.

```powershell
.\.venv\Scripts\python.exe kaggle\push.py upload-code     # private dataset <user>/vms-code with this code
.\.venv\Scripts\python.exe kaggle\push.py run encode      # CPU machine, no GPU quota; about 1 h (estimate)
.\.venv\Scripts\python.exe kaggle\push.py status encode   # until it says complete
.\.venv\Scripts\python.exe kaggle\push.py fetch encode    # results\kaggle\encode, shows "stage status: ok"
.\.venv\Scripts\python.exe kaggle\push.py run bench       # T4 x2: tests + real seconds per video
.\.venv\Scripts\python.exe kaggle\push.py run collect     # E1, about 2 h on two GPUs (estimate)
.\.venv\Scripts\python.exe kaggle\push.py run screen      # vectors, calibration, E2 screening, figures
.\.venv\Scripts\python.exe kaggle\push.py fetch screen    # figures and summary under results\kaggle\screen
```

After screening, put the best places into `configs/confirm.yaml`, then run `upload-code` again followed by `run confirm`.

- **Time limit:** Kaggle kills a run at 12 h, possibly losing its outputs. So each stage stops itself cleanly after 10 h (`--hours` changes this) and its status starts with `partial`. Push it again under a new name that reads the first run's outputs, e.g. `run screen --name screen2 --source screen`. Finished work is skipped.
- **`fetch` skips** the inputs each stage re-saves (activations, text cache, calibration) and the videos, so it takes seconds. Add `--videos` for the mp4s, or `--everything` for all files.
- **Smoke test before a long sweep:** `run smoke` makes 10 videos (about 20 min) and checks that steering, scoring and figures work on the GPU.
- **Every stage writes** `vms_out/logs/<stage>.log` and `<stage>.status`. A Kaggle status of "complete" with a stage status that starts with "failed" means one command failed; the log shows which.

## A second Kaggle account (more GPU quota)

Each account has its own 30 h a week. A second account cannot read the first one's private kernels, so its stages read a copied "state" dataset instead.

1. **Token:** save the second account's API token (*Settings → API*, a `KGAT_...` token) in `C:\Users\<you>\.kaggle\account2_token`. Do not name it `access_token`: the CLI would then use it for everything, instead of account 1's login.
2. **Username:** put the account's username in `kaggle\user2.txt`. Accounts 3, 4 and later work the same way: `account3_token` and `user3.txt`, and so on. Currently account 2 is `raazifaisal`, account 3 is `sreevallabhkakarala` and account 4 is `xoxoibrahim`.
3. **Copy what the stage needs**, then run with `--account 2 --state vms-state`:

```powershell
.\.venv\Scripts\python.exe kaggle\push.py upload-code --account 2
.\.venv\Scripts\python.exe kaggle\push.py upload-state --account 2 --from results\kaggle\encode\vms_out --from results\kaggle\confirm2\vms_out
.\.venv\Scripts\python.exe kaggle\push.py run confirm --account 2 --state vms-state --name confirm-a --split 0/2
.\.venv\Scripts\python.exe kaggle\push.py run confirm --account 2 --state vms-state --name confirm-b --split 1/2
.\.venv\Scripts\python.exe kaggle\push.py fetch confirm --account 2 --name confirm-a
```

- **What the state copy holds:** the text cache, the vectors and ranges, and every finished results table. The sweep skips work that is already in those tables.
- **`--split k/K`:** runs K kernels side by side on one job. All 2×K GPUs share the remaining work evenly, largest jobs first.
- **Split kernels must start from the same results.** Each kernel works out its share from the results it can see, by whole (prompt, seed) groups, so shares can be uneven (8 prompts over 3 kernels gave 4 / 2 / 2).
- **Finishing a split job that ran out of time:** the new kernel must see every kernel's results, or it redoes the others' videos. Fetch them all, copy the result tables with the vectors and ranges into one folder, `upload-state --state <name> --from <folder>`, then `run <stage> --state <name>` with no `--split`.
- **Merging is safe:** each run writes its own `results_<run>_shard<i>of<n>.csv`, so merged outputs never overwrite each other. The analysis reads every `results*.csv` and drops duplicates.

## Remaining runs (plan from 2 Nov 2026)

Add `--account N --state vms-state` on any account other than the one that ran the earlier stage. Before that, run `upload-state --account N --from results\kaggle\encode\vms_out` (plus the folder holding the earlier results that the stage needs).

| Run | Commands (`kaggle\push.py ...`) | Size |
|---|---|---|
| Camera direction (E6) | `run prep-camera`, then `run screen-camera --name screen-camera-a --split 0/2 --source prep-camera` and the same with `-b` / `1/2` | about 3 h, then 2 × about 7 h |
| Amount of motion (E6) | the same with `prep-motion` / `screen-motion` | same |
| Speed screening, seed 1 | `run screen-seed1 --source screen3 --split 0/2`, and `1/2` | 2 × about 6.5 h |
| 33 frames (E7) | `run prep-long33` (bench, then record, vectors, calibrate; may need a second run with `--source prep-long33`), then `run long33 --split 0/2 --source prep-long33`, and `1/2` | about 11 h, then 2 × about 8 h |
| VBench (E7) | `run vbench-smoke --source confirm2` first; then `run vbench` with each account's own confirmation kernels as `--source` | about 1–2 h per account |

Fetch each run with `fetch <stage> --name <name> [--account N]`. To analyse runs from several kernels together, copy their `sweep/<name>/results*.csv` (plus the vectors and ranges) into one folder, e.g. `results\combined\vms_out`, and point `VMS_OUTPUT` at it.

## A100 on AKS (Welldoc cluster `wd-az-genai-llm`)

Welldoc gave this project the A100 node pool `gpunodepool1`:
- **Machine type:** `Standard_NC24ads_A100_v4`, with 1× A100 80 GB, 24 CPUs and 220 GB RAM.
- **Size:** it autoscales from 0 to 3 machines. The quota allows 2 more than the one usually running.
- **Taint:** `llm-workload=true`.

Other Welldoc jobs (`mira-pfm-*`) use the first machine's GPU, so a pod asking for a GPU makes the autoscaler add a machine (about 5–10 min).

1. **Inputs:**
   - **Folder:** `results/a100_in/` holds `code/` (steer, configs, prompts, aks, tests, requirements) and `vms_out/`.
   - **`vms_out/` contents:** the text cache, vectors and ranges, and every finished results table.
   - **Leave out the motion results:** the `motion-b` job must compute the same work split that Kaggle's `screen-motion-a` did, and that split was made before any motion results existed.
2. **Start the worker** (it stops itself 2 h after the last activity):
   ```powershell
   kubectl create namespace vms-research
   kubectl -n vms-research apply -f aks/worker.yaml
   kubectl -n vms-research get pod vms-a100 -w       # Pending while the machine is added, then Running
   kubectl -n vms-research cp results/a100_in/code vms-a100:/work/code
   kubectl -n vms-research cp results/a100_in/vms_out vms-a100:/work/vms_out
   kubectl -n vms-research exec vms-a100 -- bash -c "nohup bash /work/code/aks/jobs.sh motion-b shared seed1 vbench > /work/jobs.log 2>&1 &"
   ```
3. **Watch and collect:**
   ```powershell
   kubectl -n vms-research exec vms-a100 -- tail -5 /work/jobs.log
   kubectl -n vms-research cp vms-a100:/work/vms_out/sweep results/a100/sweep
   kubectl -n vms-research cp vms-a100:/work/vms_out/vbench results/a100/vbench
   kubectl -n vms-research cp vms-a100:/work/vms_out/logs results/a100/logs
   ```
   - **Logs:** each job writes `logs/a100-<job>.log` and `.status`.
   - **Result tables:** they are named `results_a100-<job>_shard<i>of<n>.csv`, so they merge with the Kaggle tables.
4. **When done:** `kubectl -n vms-research delete pod vms-a100`. The machine is then removed.

**Pitfalls seen on 3 Nov 2026:**
- **Library versions:** the image has torch 2.5.1, but current diffusers needs torch 2.6 or newer, and the image's torchaudio then breaks diffusers' imports. `jobs.sh` installs torch 2.8.0 (cu128) and removes torchaudio.
- **Model downloads:** unauthenticated Hugging Face downloads from the cluster run at about 4 MB/s and can stall for good. `jobs.sh` downloads the models first, with a time limit and retries (resumable). A Hugging Face token would make this faster.
- **Copying folders:** `kubectl cp DIR pod:/path/DIR` puts DIR *inside* /path/DIR when that folder already exists. Check the layout after copying videos.
- **Stopping jobs:** `pkill -f jobs.sh` inside `kubectl exec bash -c "..."` also kills that exec shell, because its own command line contains the pattern. Use `pkill -f '[j]obs.sh'`.
- **Brotli (4 Nov 2026):** a newer huggingface_hub (httpx2 client) crashed on every compressed download with the image's old brotli ("process() takes no keyword arguments"). All six download attempts failed, and the jobs then failed on the missing CLIP tokenizer. `jobs.sh` now upgrades brotli and stops if the downloads fail.
- **Check that a job really runs:** the GPU at 100% right after a start only means the model is loading. Wait for the first `[1/N]` line in `logs/a100-<job>-*.log` before treating a job as running.
- **Git Bash path conversion:** it rewrites a bare `/work/...` argument to `kubectl exec` into a Windows path. Put pod paths inside `bash -c "..."`, or use the `pod:/path` form of `kubectl cp`.
- **Sending a file to a pod (5 Nov 2026):** `kubectl exec -i POD -- bash -c "cat > f" < file` from Git Bash delivered an empty file. Pipe it in instead: `cat file | kubectl exec -i ...`.
- **Starting a background process:** use `setsid nohup CMD > log 2>&1 < /dev/null & disown` on its own. `a && setsid nohup b &` backgrounds the whole list, which keeps the exec connection open until `b` ends.
- **Long copies break:** a `tar` stream of a whole video folder over `kubectl exec` broke partway twice. Copy about 20 files per stream, and compare file sizes on the pod and the laptop before releasing a pod.

**Wan2.1-14B (from 5 Nov 2026):**
- **Configs:** `configs/w14b*.yaml`, variant `w14b`.
- **Model:** the 14B transformer is 57 GB on disk (fp32) and is loaded in bf16 (about 29 GB). Its text encoder and VAE are identical to the 1.3B's, so the same text cache works.
- **Jobs:**
  - `w14b-smoke` (6 videos, checks memory and time);
  - `w14b-speed` (record, vectors, the screening grid over 40 blocks, calibrate);
  - `w14b-pan` (record, regression and difference vectors, the pan confirmation design).
- **Download:** `jobs.sh` downloads the 14B transformer only when a `w14b-*` job is asked for. From the cluster it came at 30–90 MB/s, 10–20 min.
- **One process per GPU:**
  - Two 14B processes (about 38 GB each) ran out of memory in the VAE decode.
  - They gave no speed-up either: 71 s per video for two side by side, 66 s alone.
  - So the `w14b` jobs run a single process (`one` in `jobs.sh`).

## 1. Laptop: encode all prompts (once)

Use Python 3.12. Your default Python 3.15 may not have torch builds yet.

```powershell
cd "D:\Research and Test\video-motion-steering"
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-laptop.txt
python -m pytest -q                                   # maths and config tests, no model needed
python -m steer.text_cache --config configs/default.yaml
```

- **First run:** downloads the 22.7 GB text encoder from Hugging Face.
- **Encoding:** about 400 prompts, printing seconds per prompt and time left. If RAM is tight, close other apps; bf16 needs about 12 GB.
- **Output:** `cache/text_embeds.pt`, about 150–200 MB.
- **If you edit any prompt file:** run `python prompts/build_prompts.py`, then `steer.text_cache` again. Only the new prompts are encoded.

## 2. Put the code and the text cache on Kaggle

1. **Text cache:** in Kaggle, go to *Datasets → New dataset*, upload `cache/text_embeds.pt` and name it `vms-text-cache`.
2. **Code**, either way:
   - push this folder to a GitHub repo (your rushh001 SSH key works) and `git clone` it in the notebook; or
   - zip the folder (without `cache/` and `results/`) and upload it as a second dataset, `vms-code`.
3. **Notebook settings:** *Accelerator: GPU T4 x2*, *Internet: on* (needs a phone-verified account), *Persistence: Files* if available.

## 3. Kaggle: run the experiments

Paste the cells from [`kaggle/notebook_cells.md`](../kaggle/notebook_cells.md). In order:

| Step | Command | What to check |
|---|---|---|
| Tests | `python -m pytest -q` | All pass |
| E0 benchmark | `python -m steer.bench --config configs/default.yaml` | Seconds per video and peak memory; update the budget in 03_RESOURCES.md |
| Quick test | `python -m steer.collect --config configs/screening.yaml --limit 1` | 4 files in `activations/speed` |
| E1 record | `python -m steer.collect --config configs/screening.yaml` (two shards on two GPUs) | 240 files |
| Vectors | `python -m steer.vectors --config configs/screening.yaml` | Prints the cleanest (step, block) sites |
| E1b calibrate | `python -m steer.calibrate --config configs/screening.yaml` | Writes `ranges_speed.pt` |
| E2 screening | `python -m steer.sweep --config configs/screening.yaml --shard 0/2 --device cuda:0` and the same with `1/2 --device cuda:1` | Two CSVs plus mp4s in `sweep/screening` |

After each long step, *Save Version* (Quick save) so the outputs are kept. To resume in a new session:
1. Attach the previous version's output as an input.
2. Copy its `vms_out` folder to `/kaggle/working`.
3. Re-run the same command. Finished work is skipped.

## 4. Laptop: look at the screening results

Download `vms_out` from the notebook output, then:

```powershell
$env:VMS_OUTPUT = "D:\Research and Test\video-motion-steering\results"   # where you unzipped vms_out
python -m steer.analyze --config configs/screening.yaml
```

Open `results/figures/screening/`:

- `screen_effect.png`: which block group × step window changes speed most.
- `quality_map.png`: where the direction is clean.
- `summary.md`: the largest effects.

Pick the best 2 places with a large |change in motion| and low LPIPS. Write them into `configs/confirm.yaml` under `sweep.configs`. Watch a few mp4s to sanity-check them.

## 5. Kaggle: confirmation, baselines and extras

```bash
python -m steer.sweep --config configs/confirm.yaml        # E3 + E5 (shard over 2 GPUs as before)
python -m steer.sweep --config configs/shared_vector.yaml  # E4
```

**Other attributes (E6):** the same sequence with `configs/camera.yaml` or `configs/motion.yaml`. Run collect, then vectors, calibrate and sweep. These configs screen the full grid; reduce `sweep.n_prompts` or `alphas` if quota is tight.

**33-frame check (E7):** copy `confirm.yaml` to `confirm33.yaml`, set `generation.num_frames: 33`, and re-run collect, vectors, calibrate and sweep. Vectors are tied to their settings, so the scripts refuse to mix them.

## 6. VBench on saved videos (E7)

```bash
pip install vbench
vbench evaluate --dimension subject_consistency --videos_path /kaggle/working/vms_out/sweep/confirm/videos --mode=custom_input
```

Repeat for `background_consistency`, `motion_smoothness`, `dynamic_degree`, `aesthetic_quality` and `imaging_quality`. Check the exact command and options in the [VBench README](https://github.com/Vchitect/VBench) first; they change between versions.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Kaggle login expired` or `Permission 'kernels.get' was denied` on your own notebook | The laptop's login expired (seen after about 1.5 h). Run `.\.venv\Scripts\kaggle.exe auth login --force` (without `--force` it says you are already logged in, because the CLI keeps the expired token). Stages already running on Kaggle are not affected |
| `Prompt not in text cache` | You changed a prompt; re-run `steer.text_cache` (or the CPU stage `encode-pilot` style) and re-upload. If the new cache was uploaded with `upload-state` seconds before the run, the run got the previous dataset version; `upload-state` now waits 2 minutes after an update for this reason |
| `... was recorded with {...}, but this config uses {...}` | Generation settings changed after recording; use matching settings or record again |
| CUDA out of memory while decoding | Set `generation.vae_tiling: true` |
| `hooks saw N steps, expected M` | The diffusers version calls the model differently. Note your diffusers version and check `steer/hooks.py` |
| NaN or black videos | Check the `nonfinite` column; lower alpha or steer fewer blocks |
