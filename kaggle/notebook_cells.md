# Kaggle notebook cells

Notebook settings: **Accelerator: GPU T4 x2**, **Internet: on**. Paste each block into its own code cell.

**Cell 1: get the code and install**

```python
# Option A: from GitHub
!git clone https://github.com/<your-user>/video-motion-steering.git /kaggle/working/vms
# Option B: from an uploaded dataset
# !cp -r /kaggle/input/vms-code/video-motion-steering /kaggle/working/vms
%cd /kaggle/working/vms
!pip install -q -r requirements.txt
```

**Cell 2: paths (and resume from an earlier session)**

```python
import os
os.environ["VMS_OUTPUT"] = "/kaggle/working/vms_out"
os.environ["VMS_TEXT_CACHE"] = "/kaggle/input/vms-text-cache/text_embeds.pt"
# To resume: attach the previous notebook version's output as an input, then
# !cp -rn /kaggle/input/<previous-output>/vms_out /kaggle/working/
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

**Cell 3: tests and E0 benchmark**

```python
!python -m pytest -q
!python -m steer.bench --config configs/default.yaml
```

**Cell 4: helper to run one command on both GPUs**

```python
import subprocess

def on_both_gpus(*args):
    procs = []
    for i in range(2):
        log = open(f"/kaggle/working/run_gpu{i}.log", "w")
        cmd = ["python", "-m", *args, "--shard", f"{i}/2", "--device", f"cuda:{i}"]
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    for i in range(2):
        print(f"--- GPU {i} (exit {codes[i]})")
        print("".join(open(f"/kaggle/working/run_gpu{i}.log").readlines()[-5:]))
```

**Cell 5: E1 record, build vectors, calibrate**

```python
!python -m steer.collect --config configs/screening.yaml --limit 1      # quick test: 4 runs
on_both_gpus("steer.collect", "--config", "configs/screening.yaml")
!python -m steer.vectors --config configs/screening.yaml
!python -m steer.calibrate --config configs/screening.yaml
```

**Cell 6: E2 screening**

```python
on_both_gpus("steer.sweep", "--config", "configs/screening.yaml")
!python -m steer.analyze --config configs/screening.yaml
!cat /kaggle/working/vms_out/figures/screening/summary.md
```

Then click **Save Version → Quick save** so `/kaggle/working/vms_out` is kept.

**Cell 7: later sessions**

```python
# after editing configs/confirm.yaml with the best places from screening:
on_both_gpus("steer.sweep", "--config", "configs/confirm.yaml")
on_both_gpus("steer.sweep", "--config", "configs/shared_vector.yaml")
!python -m steer.analyze --config configs/confirm.yaml
```
