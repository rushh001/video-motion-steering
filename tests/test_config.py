"""Config loading, prompt files and sweep conditions. CPU only, no model download."""
from steer.data import all_prompts, load_config, load_eval, load_pairs, load_record, split_pairs
from steer.sweep import build_conditions, cond_key


def test_configs_inherit_and_override():
    cfg = load_config("configs/confirm.yaml")
    assert cfg["name"] == "confirm"
    assert cfg["model"]["id"] == "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"   # from default.yaml
    assert cfg["sweep"]["methods"] == ["add", "norm", "cap"]          # overridden
    assert load_config("configs/shared_vector.yaml")["sweep"]["n_prompts"] == 22  # two levels of base


def test_prompt_files_are_complete_and_minimal_pairs():
    cfg = load_config("configs/default.yaml")
    for attr, a in cfg["attributes"].items():
        evals = load_eval(cfg, attr)
        assert len(evals) >= 20 and all({"neutral", "pos", "neg"} <= set(e) for e in evals)
        if "pairs" in a:
            pairs = load_pairs(cfg, attr)
            assert len(pairs) >= 30 and all(p["pos"] != p["neg"] for p in pairs)
        else:  # outcome-labelled: one direction-free prompt per scene
            assert len(load_record(cfg, attr)) >= 30 and "outcome" in a
    assert len(all_prompts(cfg)) == len(set(all_prompts(cfg)))


def test_split_is_deterministic_and_disjoint():
    pairs = load_pairs(load_config("configs/default.yaml"))
    train, held = split_pairs(pairs, 0.2)
    assert split_pairs(pairs, 0.2) == (train, held)
    assert not {p["id"] for p in train} & {p["id"] for p in held}
    assert len(held) == 12 and len(train) == 48


def test_screening_grid_size_and_unique_keys():
    cfg = load_config("configs/screening.yaml")
    conds = build_conditions(cfg)
    assert len(conds) == 1 * 6 * 5 * 3  # methods x block groups x windows x alphas
    keys = {cond_key("p", 0, c) for c in conds}
    assert len(keys) == len(conds)


def test_confirm_has_baselines_and_skips_shared_cap():
    cfg = load_config("configs/confirm.yaml")
    conds = build_conditions(cfg)
    kinds = {c["kind"] for c in conds}
    assert {"steer", "prompt_pos", "prompt_neg", "text_emb"} <= kinds
    cfg["sweep"]["vector_modes"] = ["per_step", "shared"]
    both = build_conditions(cfg)
    assert not [c for c in both if c.get("method") == "cap" and c["vector_mode"] == "shared"]


def test_shared_vector_adds_to_confirm_without_key_clashes():
    confirm, shared = load_config("configs/confirm.yaml"), load_config("configs/shared_vector.yaml")
    assert shared["name"] == confirm["name"]  # same folder, so confirm's per-step "add" videos are reused
    a = {cond_key("p", 0, c) for c in build_conditions(confirm)}
    b = {cond_key("p", 0, c) for c in build_conditions(shared)}
    assert b and not a & b


def test_variant_and_attribute_paths_never_clash(monkeypatch, tmp_path):
    from steer.data import Paths
    from steer.model import fingerprint

    monkeypatch.setenv("VMS_OUTPUT", str(tmp_path))
    speed, long33, camera = (load_config(f"configs/{n}.yaml") for n in ("confirm", "long33", "camera"))
    p = {n: Paths(c) for n, c in (("speed", speed), ("long33", long33), ("camera", camera))}
    assert p["long33"].vectors.name == "vectors_speed_f33.pt" and p["long33"].activations.name == "speed_f33"
    assert len({x.vectors for x in p.values()}) == 3 and len({x.activations for x in p.values()}) == 3
    assert fingerprint(long33) != fingerprint(speed)  # 33-frame vectors can never be used for 17-frame videos


def test_e6_and_e7_sweep_sizes():
    for name, size in (("camera", 8 * 93), ("motion", 8 * 93), ("long33", 22 * 19)):
        cfg = load_config(f"configs/{name}.yaml")
        sw = cfg["sweep"]
        assert sw["n_prompts"] * len(sw["seeds"]) * (len(build_conditions(cfg)) + 1) == size, name
