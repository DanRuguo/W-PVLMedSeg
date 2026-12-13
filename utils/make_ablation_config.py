import argparse
from pathlib import Path

import yaml


DECODER_DEFAULTS = {
    "TEXT_GUIDANCE": True,
    "USE_LOCAL": True,
    "USE_GLOBAL": True,
    "GLOBAL_ATTENTION": True,
    "SECOND_PASS": True,
    "USE_D2S_UPSAMPLE": True,
    "LOCAL_MIXSTYLE": True,
    "LOCAL_MIXSTYLE_P": 0.50,
    "LOCAL_MIXSTYLE_ALPHA": 0.30,
}


def ensure_path(cfg, *keys):
    cur = cfg
    for key in keys:
        cur = cur.setdefault(key, {})
    return cur


def zero_train_aug_probabilities(cfg):
    aug = ensure_path(cfg, "TRAIN", "AUG")
    for key in list(aug.keys()):
        if key.endswith("_P"):
            aug[key] = 0.0


def disable_flip_aug(cfg):
    aug = ensure_path(cfg, "TRAIN", "AUG")
    for key in list(aug.keys()):
        if "HFLIP" in key or "VFLIP" in key:
            if key.endswith("_P"):
                aug[key] = 0.0


def keep_simple_rotation_only(cfg):
    zero_train_aug_probabilities(cfg)
    disable_flip_aug(cfg)
    aug = ensure_path(cfg, "TRAIN", "AUG")
    rotate_pairs = [
        ("ULTRASOUND_ROTATE_P", "ULTRASOUND_ROTATE_DEG"),
        ("MRI_ROTATE_P", "MRI_ROTATE_DEG"),
        ("ENDO_ROTATE_P", "ENDO_ROTATE_DEG"),
        ("DERM_ROTATE_P", "DERM_ROTATE_DEG"),
        ("EUS_ROTATE_P", "EUS_ROTATE_DEG"),
        ("CXR_ROTATE_P", "CXR_ROTATE_DEG"),
    ]
    for prob_key, deg_key in rotate_pairs:
        if prob_key in aug:
            aug[prob_key] = 0.5
        if deg_key in aug:
            aug[deg_key] = 20.0


def disable_deterministic_preprocess(cfg):
    pp = ensure_path(cfg, "DATASET", "PREPROCESS")
    pp.update({
        "ULTRASOUND_PREPROCESS": False,
        "EUS_USE_OFFICIAL": True,
        "EUS_PERCENTILE_CLIP": False,
        "EUS_CLAHE": False,
        "EUS_CROP_DARK_FRAME": False,
        "MRI_USE_OFFICIAL": True,
        "MRI_FOLLOW_OFFICIAL_PIPELINE": True,
        "MRI_PERCENTILE_CLIP": False,
        "MRI_CROP_FOREGROUND": False,
        "CXR_PERCENTILE_CLIP": False,
        "CXR_ENHANCE_TRAIN": False,
        "CXR_ENHANCE_EVAL": False,
        "ENDO_CROP_VALID_FOV": False,
        "ENDO_ENHANCE_TRAIN": False,
        "ENDO_ENHANCE_EVAL": False,
        "DERM_COLOR_CONSTANCY": False,
        "DERM_ENHANCE_TRAIN": False,
        "DERM_ENHANCE_EVAL": False,
        "DERM_CROP_DARK_FRAME": False,
    })


def disable_sampling_balance(cfg):
    train = ensure_path(cfg, "TRAIN")
    train.update({
        "ULTRASOUND_EMPTY_KEEP_PROB": 1.0,
        "ULTRASOUND_POSITIVE_REPEAT": 1,
        "ULTRASOUND_SMALL_REPEAT": 1,
        "MRI_EMPTY_KEEP_PROB": 1.0,
        "MRI_POSITIVE_REPEAT": 1,
        "EUS_EMPTY_KEEP_PROB": 1.0,
        "EUS_POSITIVE_REPEAT": 1,
    })


def disable_tta_and_postprocess(cfg):
    tta = ensure_path(cfg, "TEST", "TTA")
    tta.update({
        "HFLIP": False,
        "PROMPT_AWARE_HFLIP": False,
        "VFLIP": False,
        "ROT90": [],
        "SCALES": [],
    })
    post = ensure_path(cfg, "TEST", "POSTPROCESS")
    post["ENABLE"] = False


def apply_medclipseg_light_pipeline(cfg):
    pp = ensure_path(cfg, "DATASET", "PREPROCESS")
    pp["NORMALIZE"] = "imagenet_clip"
    pp["KEEP_ASPECT_RATIO"] = False
    pp["PAD_MODE"] = "edge"
    disable_deterministic_preprocess(cfg)
    keep_simple_rotation_only(cfg)
    disable_sampling_balance(cfg)
    disable_tta_and_postprocess(cfg)


def apply_variant_mutations(cfg, variant):
    if variant == "no_pvl_adapter":
        cfg.setdefault("MODEL", {})["LAYERS"] = []
    elif variant == "preproc_medclipseg_light":
        apply_medclipseg_light_pipeline(cfg)
    elif variant == "preproc_no_train_aug":
        zero_train_aug_probabilities(cfg)
    elif variant == "preproc_no_det_preprocess":
        disable_deterministic_preprocess(cfg)
    elif variant == "preproc_no_sampling_balance":
        disable_sampling_balance(cfg)


def main():
    parser = argparse.ArgumentParser(description="Generate a temporary config with ablation-only keys.")
    parser.add_argument("--base", required=True, help="Base dataset config YAML.")
    parser.add_argument("--output", required=True, help="Output temporary YAML path.")
    parser.add_argument("--variant", default="full", help="Ablation variant id.")
    args = parser.parse_args()

    base = Path(args.base)
    out = Path(args.output)
    with base.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    decoder = ensure_path(cfg, "MODEL", "DECODER")
    for key, value in DECODER_DEFAULTS.items():
        decoder.setdefault(key, value)

    cfg.setdefault("ABLATION", {})["VARIANT"] = args.variant
    apply_variant_mutations(cfg, args.variant)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False)
    print(out)


if __name__ == "__main__":
    main()
