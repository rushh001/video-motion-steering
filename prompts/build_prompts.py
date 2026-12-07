"""Write the prompt files used by the experiments.

Pairs (`pairs_*.json`) build the steering vectors: the two prompts in a pair are identical except for the
attribute. Eval sets (`eval_*.json`) are held out: different subjects or scenes, each with a neutral prompt and
minimally edited "pos" and "neg" versions used by the prompt-edit baseline.

Run from the project root:  python prompts/build_prompts.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STYLE = "realistic video, natural lighting"

# (subject, fast phrase, slow phrase, two places). Used to build the speed vector.
SPEED_PAIRS = [
    ("a dog", "sprinting", "walking slowly", ["across a grassy field", "along a sandy beach"]),
    ("a horse", "galloping at full speed", "walking slowly", ["across a meadow", "along a dirt track"]),
    ("a cat", "dashing", "creeping slowly", ["across a wooden floor", "through a garden"]),
    ("a rabbit", "darting quickly", "hopping slowly", ["across a lawn", "through tall grass"]),
    ("a deer", "bounding fast", "stepping slowly", ["through a forest", "across a clearing"]),
    ("a cheetah", "racing at top speed", "padding slowly", ["across the savanna", "along a dry riverbed"]),
    ("a red sports car", "speeding", "crawling slowly", ["along a coastal highway", "through a city street"]),
    ("a cyclist", "racing", "pedaling slowly", ["along a country road", "through a park"]),
    ("a train", "rushing", "rolling slowly", ["through the countryside", "across a bridge"]),
    ("a speedboat", "racing", "drifting slowly", ["across a lake", "along a river"]),
    ("a runner", "sprinting", "strolling", ["along a running track", "through a city park"]),
    ("a skateboarder", "zooming", "rolling slowly", ["down a street", "through a skate park"]),
    ("a dancer", "spinning rapidly", "turning slowly", ["on a stage", "in a studio"]),
    ("a child", "running fast", "walking slowly", ["across a playground", "along a garden path"]),
    ("a flock of birds", "flying fast", "gliding slowly", ["over the sea", "above a forest"]),
    ("white clouds", "racing", "drifting slowly", ["across a blue sky", "over a mountain range"]),
    ("a river", "rushing", "flowing gently", ["through a rocky canyon", "past green hills"]),
    ("autumn leaves", "whirling quickly", "falling slowly", ["in a park", "along a street"]),
    ("ocean waves", "crashing fast", "rolling gently", ["onto a rocky shore", "onto a sandy beach"]),
    ("a carousel", "spinning fast", "turning slowly", ["at a fair", "in a town square"]),
    ("a windmill", "spinning rapidly", "turning slowly", ["on a hill", "beside a field"]),
    ("a snowboarder", "speeding", "sliding slowly", ["down a snowy slope", "across fresh powder"]),
    ("a go-kart", "racing", "creeping slowly", ["around a track", "along a curve"]),
    ("a herd of zebras", "stampeding", "walking slowly", ["across the plains", "along a river bank"]),
    ("a jet ski", "racing", "drifting slowly", ["across the bay", "near the shore"]),
    ("a ceiling fan", "spinning fast", "turning slowly", ["in a living room", "in a bedroom"]),
    ("a waterwheel", "turning quickly", "turning slowly", ["beside a stream", "at an old mill"]),
    ("a hummingbird", "darting quickly", "hovering slowly", ["among flowers", "near a feeder"]),
    ("a line of ants", "rushing", "crawling slowly", ["across a log", "along a stone path"]),
    ("a sled", "speeding", "sliding slowly", ["down a snowy hill", "across a frozen field"]),
]

# (subject, verb, place). Held-out subjects for testing speed steering.
SPEED_EVAL = [
    ("a fox", "running", "through a snowy forest"),
    ("a wolf", "running", "across a frozen lake"),
    ("a goat", "walking", "on a rocky hillside"),
    ("an elephant", "walking", "across the savanna"),
    ("a camel", "walking", "across sand dunes"),
    ("a penguin", "walking", "on the ice"),
    ("a squirrel", "running", "along a tree branch"),
    ("a duck", "swimming", "across a pond"),
    ("a swan", "swimming", "on a misty lake"),
    ("a koi fish", "swimming", "in a garden pond"),
    ("a butterfly", "flying", "over a flower meadow"),
    ("a motorcycle", "driving", "along a mountain road"),
    ("a city bus", "driving", "down a busy street"),
    ("a tram", "moving", "through a European city"),
    ("a tractor", "driving", "across a farm field"),
    ("a delivery van", "driving", "through a suburb"),
    ("a kayak", "moving", "along a calm river"),
    ("a sailboat", "sailing", "across the bay"),
    ("a fishing boat", "moving", "out of a harbor"),
    ("a hot air balloon", "floating", "over rolling hills"),
    ("a jogger", "running", "along a riverside path"),
    ("an ice skater", "gliding", "across a frozen pond"),
    ("a skier", "skiing", "down a snowy slope"),
    ("a surfer", "riding", "a wave at sunset"),
    ("a roller skater", "skating", "through a plaza"),
    ("a hiker", "walking", "up a forest trail"),
    ("a scooter rider", "riding", "through a market street"),
    ("a basketball player", "dribbling", "across the court"),
    ("a toy train", "moving", "around a track"),
    ("a paper airplane", "flying", "across a classroom"),
]

# Static scenes for camera direction (pos = pan left, neg = pan right).
CAMERA_SCENES = [
    "a mountain lake at sunrise", "a quiet village street", "a library with tall bookshelves",
    "a beach with palm trees", "a desert with sand dunes", "a city skyline at night", "a field of sunflowers",
    "a snowy pine forest", "a harbor with fishing boats", "a modern kitchen", "a castle on a hill",
    "green rice terraces", "a lighthouse on a rocky coast", "a cozy living room", "a vineyard at sunset",
    "a train station platform", "an empty classroom", "a garden with a stone fountain", "a canyon with red rocks",
    "a row of colorful houses", "a waterfall in a jungle", "a museum hall with statues", "a farmhouse in a valley",
    "a frozen lake with mountains", "a street market with stalls", "a bamboo forest", "an office with desks",
    "a bridge over a river", "a lavender field", "a snowy village at dusk",
]
CAMERA_EVAL = [
    "an old stone church", "a tropical lagoon", "a busy airport terminal", "a cherry blossom park",
    "a misty mountain pass", "a city park with benches", "a wheat field under clouds", "a coral reef",
    "a cafe with outdoor tables", "a forest clearing with a cabin", "a pier at sunset", "a greenhouse with plants",
    "a parking lot at night", "a cliff above the ocean", "a city square with pigeons", "a log cabin interior",
    "an autumn forest path", "a glacier under blue sky", "a small fishing village", "a rooftop garden",
]
# Camera moving forward (pos) vs still (neg), on the same scenes: the one camera instruction the pilot showed the model
# follows. Wording as in prompts/pilot_camera.json ("dolly").
DOLLY_POS = "the camera moves forward through the scene, drone shot"
DOLLY_NEG = "static shot, the camera stays completely still on a tripod"
# Take 2 (4 Nov 2026): the same contrast without the style words, which the take-1 vector also picked up.
DOLLY2_POS = "the camera moves forward through the scene"
DOLLY2_NEG = "the camera stays still"

# Outcome-labelled directions (steer/outcome.py). The model ignores left/right and in/out in the prompt but does pan
# and zoom both ways on its own, so one direction-free prompt per scene is run with many seeds and the videos are
# sorted by the motion they show. The eval sets keep the direction words for the prompt-edit baseline.
PAN = ("the camera pans quickly", "the camera pans quickly to the left", "the camera pans quickly to the right")
ZOOM = ("the camera zooms quickly", "the camera zooms in quickly", "the camera zooms out quickly")

# Scenes for amount of motion (pos = lots of movement, neg = almost still).
MOTION_SCENES = [
    "a city intersection", "a beach", "a forest", "a market square", "a lake shore", "a train station",
    "a park", "a harbor", "a wheat field", "a playground", "a mountain stream", "a farmyard", "a busy kitchen",
    "a ski slope", "a garden", "a river bank", "a stadium", "a desert oasis", "a coral reef", "a snowy street",
    "a fairground", "a waterfront promenade", "a meadow with flowers", "a bamboo grove", "a village square",
    "an airport runway", "a fishing pier", "a school yard", "a vineyard", "a riverside cafe",
]
MOTION_EVAL = [
    "a seaside town", "a jungle clearing", "a shopping street", "a mountain meadow", "a canal in a city",
    "a sports field", "a botanical garden", "a railway yard", "a lakeside campsite", "a busy pier",
    "a pine forest", "a town fountain", "a flower market", "a frozen pond", "a beach boardwalk",
    "a construction site", "a zoo enclosure", "a harbor at dawn", "a rice field", "a city rooftop",
]


def p(text: str) -> str:
    return f"{text}, {STYLE}"


def build() -> dict[str, list[dict]]:
    speed_pairs = []
    for i, (subject, fast, slow, places) in enumerate(SPEED_PAIRS):
        for j, place in enumerate(places):
            speed_pairs.append({
                "id": f"speed_{i:02d}_{j}",
                "pos": p(f"{subject} {fast} {place}"),
                "neg": p(f"{subject} {slow} {place}"),
            })
    speed_eval = [
        {
            "id": f"eval_speed_{i:02d}",
            "neutral": p(f"{subject} {verb} {place}"),
            "pos": p(f"{subject} {verb} very fast {place}"),
            "neg": p(f"{subject} {verb} very slowly {place}"),
        }
        for i, (subject, verb, place) in enumerate(SPEED_EVAL)
    ]
    camera_pairs = [
        {"id": f"camera_{i:02d}", "pos": p(f"{scene}, the camera pans left"), "neg": p(f"{scene}, the camera pans right")}
        for i, scene in enumerate(CAMERA_SCENES)
    ]
    camera_eval = [
        {
            "id": f"eval_camera_{i:02d}",
            "neutral": p(scene),
            "pos": p(f"{scene}, the camera pans left"),
            "neg": p(f"{scene}, the camera pans right"),
        }
        for i, scene in enumerate(CAMERA_EVAL)
    ]
    # Camera moving forward vs a still camera, on the camera scenes. Added 3 Nov 2026: the camera pilot found that the
    # model ignores pan direction and zoom direction at 17 frames but follows this (configs/camera_pilot.yaml).
    dolly_pairs = [
        {"id": f"dolly_{i:02d}", "pos": p(f"{scene}, {DOLLY_POS}"), "neg": p(f"{scene}, {DOLLY_NEG}")}
        for i, scene in enumerate(CAMERA_SCENES)
    ]
    dolly_eval = [
        {"id": f"eval_dolly_{i:02d}", "neutral": p(scene), "pos": p(f"{scene}, {DOLLY_POS}"),
         "neg": p(f"{scene}, {DOLLY_NEG}")}
        for i, scene in enumerate(CAMERA_EVAL)
    ]
    dolly2_pairs = [
        {"id": f"dolly2_{i:02d}", "pos": p(f"{scene}, {DOLLY2_POS}"), "neg": p(f"{scene}, {DOLLY2_NEG}")}
        for i, scene in enumerate(CAMERA_SCENES)
    ]
    dolly2_eval = [
        {"id": f"eval_dolly2_{i:02d}", "neutral": p(scene), "pos": p(f"{scene}, {DOLLY2_POS}"),
         "neg": p(f"{scene}, {DOLLY2_NEG}")}
        for i, scene in enumerate(CAMERA_EVAL)
    ]
    outcome = {}
    for name, (plain, pos, neg) in (("pan", PAN), ("zoom", ZOOM)):
        outcome[f"record_{name}.json"] = [{"id": f"{name}_rec_{i:02d}", "prompt": p(f"{scene}, {plain}")}
                                          for i, scene in enumerate(CAMERA_SCENES)]
        outcome[f"eval_{name}.json"] = [
            {"id": f"eval_{name}_{i:02d}", "neutral": p(f"{scene}, {plain}"), "pos": p(f"{scene}, {pos}"),
             "neg": p(f"{scene}, {neg}")}
            for i, scene in enumerate(CAMERA_EVAL)
        ]
    motion_pairs = [
        {
            "id": f"motion_{i:02d}",
            "pos": p(f"{scene}, busy with lots of movement"),
            "neg": p(f"{scene}, calm and almost motionless"),
        }
        for i, scene in enumerate(MOTION_SCENES)
    ]
    motion_eval = [
        {
            "id": f"eval_motion_{i:02d}",
            "neutral": p(scene),
            "pos": p(f"{scene}, busy with lots of movement"),
            "neg": p(f"{scene}, calm and almost motionless"),
        }
        for i, scene in enumerate(MOTION_EVAL)
    ]
    return {
        "pairs_speed.json": speed_pairs,
        "eval_speed.json": speed_eval,
        "pairs_camera.json": camera_pairs,
        "eval_camera.json": camera_eval,
        "pairs_motion.json": motion_pairs,
        "eval_motion.json": motion_eval,
        "pairs_dolly.json": dolly_pairs,
        "eval_dolly.json": dolly_eval,
        "pairs_dolly2.json": dolly2_pairs,
        "eval_dolly2.json": dolly2_eval,
        **outcome,
    }


def main() -> None:
    for name, items in build().items():
        (HERE / name).write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: {len(items)} entries")


if __name__ == "__main__":
    main()
