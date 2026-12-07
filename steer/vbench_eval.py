"""E7: VBench scores for saved sweep videos (custom-input mode), one CSV row per video.

Uses the VBench dimensions that need no prompt: subject and background consistency, motion smoothness, dynamic
degree, aesthetic quality and imaging quality. Each row's key is the sweep key, recovered from the video's file name,
so the scores join the sweep results. Videos are scored in batches and re-running skips videos already scored.

    pip install vbench
    python -m steer.vbench_eval --videos <vms_out>/sweep/confirm/videos --out <vms_out>/vbench/confirm.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path

DIMENSIONS = ["subject_consistency", "background_consistency", "motion_smoothness", "dynamic_degree",
              "aesthetic_quality", "imaging_quality"]


def per_video(result) -> dict[str, float]:
    """{file name: score} from one dimension's result, which VBench returns as [aggregate, [per-video dicts]]."""
    if isinstance(result, (list, tuple)) and len(result) == 2 and isinstance(result[1], list):
        return {Path(r["video_path"]).name: float(r["video_results"]) for r in result[1]}
    raise ValueError(f"unexpected VBench result format: {str(result)[:300]}")


def key_of(video: Path) -> str:
    return video.stem.replace("__", "|")  # sweep.py saves key.replace("|", "__") + ".mp4"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="folder of sweep mp4s")
    ap.add_argument("--out", required=True, help="CSV to write; a run tag and shard are added to the name")
    ap.add_argument("--dimensions", nargs="+", default=DIMENSIONS)
    ap.add_argument("--batch", type=int, default=200, help="videos per VBench call")
    ap.add_argument("--limit", type=int, default=None, help="only this many videos (smoke test)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    shard, nshards = (int(x) for x in args.shard.split("/"))

    import torch
    import vbench
    from vbench import VBench

    out = Path(args.out)
    tag = os.environ.get("VMS_RUN", "")
    out = out.with_name(f"{out.stem}{'_' + tag if tag else ''}_shard{shard}of{nshards}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.parent.glob(f"{Path(args.out).stem}*.csv"):  # any earlier run's scores count as done
        with open(f, newline="", encoding="utf-8") as fh:
            done |= {row["key"] for row in csv.DictReader(fh)}
    videos = [v for v in sorted(Path(args.videos).glob("*.mp4")) if key_of(v) not in done][shard::nshards]
    videos = videos[: args.limit]
    print(f"{len(videos)} videos to score -> {out}", flush=True)
    if not videos:
        return

    device = torch.device(args.device)
    work = Path(tempfile.mkdtemp(prefix="vbench_"))
    bench = VBench(device, str(Path(vbench.__file__).parent / "VBench_full_info.json"), str(work / "results"))
    new_file = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["key", *args.dimensions])
        if new_file:
            writer.writeheader()
        for i in range(0, len(videos), args.batch):
            batch = work / f"batch{i}"
            batch.mkdir(parents=True)
            for v in videos[i: i + args.batch]:
                os.symlink(v.resolve(), batch / v.name)
            bench.evaluate(videos_path=str(batch), name=f"batch{i}", dimension_list=args.dimensions,
                           mode="custom_input")  # returns nothing; the scores are written to a JSON file
            results = json.loads((work / "results" / f"batch{i}_eval_results.json").read_text())
            scores = {dim: per_video(results[dim]) for dim in args.dimensions}
            for v in videos[i: i + args.batch]:
                writer.writerow({"key": key_of(v), **{d: scores[d].get(v.name, "") for d in args.dimensions}})
            fh.flush()
            shutil.rmtree(batch, ignore_errors=True)
            print(f"scored {min(i + args.batch, len(videos))}/{len(videos)}", flush=True)


if __name__ == "__main__":
    main()
