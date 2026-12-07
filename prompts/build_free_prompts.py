"""Write the free-form test sets (K1, Dec 2026): prompts taken from VBench instead of our own template.

Reviewers will ask whether the results hold for prompts we did not write. These sets use VBench's prompt lists
(prompts/vbench/*.txt, copied from github.com/Vchitect/VBench, prompts/prompts_per_dimension, Apache-2.0):

* eval_speed_free.json: 20 prompts drawn at random (seed 0) from VBench's motion list (subject_consistency.txt,
  which VBench also uses for dynamic degree and motion smoothness). Prompts that already state a speed or describe
  a still subject are left out first, since "very fast" / "very slowly" cannot be added to them cleanly. The edits
  insert only "very fast" / "very slowly" after the verb phrase; the VBench text is otherwise unchanged.
* eval_pan_free.json: VBench's own 10 pan scenes (temporal_style.txt, the lines ending in ", pan left"), plus 10
  scenes drawn at random (seed 0) from overall_consistency.txt without camera words. The edits are VBench's own
  wording, ", pan left" / ", pan right"; the neutral prompt has no camera words at all.

Run from the project root:  python prompts/build_free_prompts.py
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
VB = HERE / "vbench"

# Speed words or still subjects: such prompts cannot take a "very fast" / "very slowly" edit cleanly.
NOT_FOR_SPEED = re.compile(r"slowing|accelerat|speeding|stuck|anchored|leaning|resting|peaceful|smoothly|gracefully|"
                           r"meticulously|leisurely")
NOT_FOR_PAN = re.compile(r"pan|zoom|tilt|camera|time-lapse|timelapse|slow motion|still", re.I)

# Where the speed words go in each sampled prompt: "{}" marks the spot. Removing " {}" must give the VBench prompt.
SPEED_EDITS = {
    "a person washing the dishes": "a person washing the dishes {}",
    "a person eating a burger": "a person eating a burger {}",
    "a person walking in the snowstorm": "a person walking {} in the snowstorm",
    "a car turning a corner": "a car turning a corner {}",
    "a motorcycle cruising along a coastal highway": "a motorcycle cruising {} along a coastal highway",
    "an airplane taking off": "an airplane taking off {}",
    "a truck turning a corner": "a truck turning a corner {}",
    "a bird building a nest from twigs and leaves": "a bird building a nest {} from twigs and leaves",
    "a cat playing in park": "a cat playing {} in park",
    "a dog playing in park": "a dog playing {} in park",
    "a dog running happily": "a dog running {} happily",
    "a horse bending down to drink water from a river": "a horse bending down {} to drink water from a river",
    "a horse galloping across an open field": "a horse galloping {} across an open field",
    "a sheep running to join a herd of its kind": "a sheep running {} to join a herd of its kind",
    "a cow bending down to drink water from a river": "a cow bending down {} to drink water from a river",
    "a cow running to join a herd of its kind": "a cow running {} to join a herd of its kind",
    "an elephant spraying itself with water using its trunk to cool down":
        "an elephant spraying itself with water {} using its trunk to cool down",
    "a bear catching a salmon in its powerful jaws": "a bear catching a salmon {} in its powerful jaws",
    "a zebra bending down to drink water from a river": "a zebra bending down {} to drink water from a river",
    "a giraffe running to join a herd of its kind": "a giraffe running {} to join a herd of its kind",
}


def lines(name: str) -> list[str]:
    return [l.strip() for l in (VB / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def speed_set() -> list[dict]:
    cand = [p for p in lines("subject_consistency.txt") if not NOT_FOR_SPEED.search(p)]
    picked = [cand[i] for i in sorted(random.Random(0).sample(range(len(cand)), 20))]
    out = []
    for i, p in enumerate(picked):
        t = SPEED_EDITS[p]
        assert t.replace(" {}", "") == p, (t, p)
        out.append({"id": f"eval_speed_free_{i:02d}", "neutral": p,
                    "pos": t.format("very fast"), "neg": t.format("very slowly")})
    return out


def pan_set() -> list[dict]:
    vb_pan = [l[: -len(", pan left")] for l in lines("temporal_style.txt") if l.endswith(", pan left")]
    others = [l for l in lines("overall_consistency.txt") if not NOT_FOR_PAN.search(l) and l not in vb_pan]
    scenes = vb_pan + [others[i] for i in sorted(random.Random(0).sample(range(len(others)), 20 - len(vb_pan)))]
    out = []
    for i, s in enumerate(scenes):
        s = s.rstrip(".")
        out.append({"id": f"eval_pan_free_{i:02d}", "neutral": s, "pos": f"{s}, pan left", "neg": f"{s}, pan right"})
    return out


def main() -> None:
    for name, items in [("eval_speed_free.json", speed_set()), ("eval_pan_free.json", pan_set())]:
        (HERE / name).write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{name}: {len(items)} prompts")


if __name__ == "__main__":
    main()
