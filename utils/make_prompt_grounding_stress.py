#!/usr/bin/env python
"""Generate prompt variants for prompt-grounding stress tests.

The generated files follow the existing testing convention:
  <prompt_folder>/Test_text_<mode>.xlsx
so they can be consumed directly by:
  python test.py --prompt_design <mode>
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path
from typing import Iterable, List

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.prompt_utils import has_direction_words, maybe_swap_text_for_flip  # noqa: E402
from utils.main_utils import load_cfg_from_cfg_file  # noqa: E402


DEFAULT_MODES = (
    "no_text",
    "fixed_text",
    "wrong_prompt",
    "synonym_prompt",
    "direction_wrong",
)

NO_TEXT_PROMPT = "medical image."
FIXED_PROMPT = "segment the target region in this medical image."

SYNONYM_RULES = (
    (r"\btumours\b", "neoplasms"),
    (r"\btumors\b", "neoplasms"),
    (r"\btumour\b", "neoplasm"),
    (r"\btumor\b", "neoplasm"),
    (r"\bpolyp\b", "growth"),
    (r"\bpolyps\b", "growths"),
    (r"\blesion\b", "abnormal region"),
    (r"\blesions\b", "abnormal regions"),
    (r"\bmass\b", "lesion"),
    (r"\bmasses\b", "lesions"),
    (r"\bnodule\b", "lesion"),
    (r"\bnodules\b", "lesions"),
    (r"\binfection\b", "opacity"),
    (r"\binfections\b", "opacities"),
    (r"\bmask\b", "region"),
    (r"\bmasks\b", "regions"),
    (r"\barea\b", "region"),
    (r"\bareas\b", "regions"),
    (r"\bsmall\b", "tiny"),
    (r"\bmedium\b", "moderate"),
    (r"\blarge\b", "big"),
    (r"\birregular\b", "uneven"),
    (r"\bcircular\b", "round"),
    (r"\bcircle-shaped\b", "round"),
    (r"\boval\b", "elliptical"),
    (r"\bdark\b", "hypointense"),
    (r"\bbright\b", "hyperintense"),
)

DIRECTION_DROP_RULES = (
    r"\bleft\s*[- ]?sided\b",
    r"\bright\s*[- ]?sided\b",
    r"\bleft\s*[- ]?side\b",
    r"\bright\s*[- ]?side\b",
    r"\bleft\s*[- ]?lobe\b",
    r"\bright\s*[- ]?lobe\b",
    r"\bleft\s*[- ]?lung\b",
    r"\bright\s*[- ]?lung\b",
    r"\bleft\s*[- ]?breast\b",
    r"\bright\s*[- ]?breast\b",
    r"\bleft\s*[- ]?kidney\b",
    r"\bright\s*[- ]?kidney\b",
    r"\bleft\s*[- ]?ovary\b",
    r"\bright\s*[- ]?ovary\b",
    r"\bupper\b",
    r"\blower\b",
    r"\bsuperior\b",
    r"\binferior\b",
    r"\bleft\b",
    r"\bright\b",
    r"\btop\b",
    r"\bbottom\b",
)


def parse_csv(raw: str) -> List[str]:
    values = [x.strip() for x in raw.split(",") if x.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list")
    return values


def description_column(df: pd.DataFrame) -> str:
    for name in ("Description", "description"):
        if name in df.columns:
            return name
    raise KeyError("Prompt file must contain a Description or description column")


def as_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def case_code(src: str) -> str:
    if src.isupper():
        return "upper"
    if src[:1].isupper():
        return "title"
    return "lower"


def apply_case(dst: str, code: str) -> str:
    if code == "upper":
        return dst.upper()
    if code == "title":
        return dst[:1].upper() + dst[1:]
    return dst


def regex_replace_preserve_case(text: str, rules: Iterable[tuple[str, str]]) -> str:
    out = text
    for pattern, replacement in rules:
        def repl(match, replacement=replacement):
            return apply_case(replacement, case_code(match.group(0)))

        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
    return out


def clean_spaces(text: str) -> str:
    out = re.sub(r"\s+", " ", text)
    out = re.sub(r"\s+([,.;:])", r"\1", out)
    out = re.sub(r"\(\s+", "(", out)
    out = re.sub(r"\s+\)", ")", out)
    out = re.sub(r"\b(in|on|at|of|the)\s+([,.;:])", r"\2", out, flags=re.IGNORECASE)
    return out.strip()


def drop_direction_words(text: str) -> str:
    if not any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in DIRECTION_DROP_RULES):
        return text
    out = text
    for pattern in DIRECTION_DROP_RULES:
        out = re.sub(pattern, "", out, flags=re.IGNORECASE)
    return clean_spaces(out) or NO_TEXT_PROMPT


def derange_texts(texts: List[str], seed: int) -> List[str]:
    if len(texts) <= 1:
        return [FIXED_PROMPT for _ in texts]

    rng = random.Random(seed)
    indices = list(range(len(texts)))
    rng.shuffle(indices)

    for _ in range(10):
        if all(i != indices[i] for i in range(len(indices))):
            break
        rng.shuffle(indices)
    else:
        indices = indices[1:] + indices[:1]

    return [texts[j] for j in indices]


def make_variant(df: pd.DataFrame, mode: str, seed: int, no_text_prompt: str, fixed_prompt: str) -> pd.DataFrame:
    out = df.copy()
    col = description_column(out)
    texts = [as_text(x) for x in out[col].tolist()]

    if mode == "no_text":
        new_texts = [no_text_prompt for _ in texts]
    elif mode == "fixed_text":
        new_texts = [fixed_prompt for _ in texts]
    elif mode == "wrong_prompt":
        new_texts = derange_texts(texts, seed=seed)
    elif mode == "synonym_prompt":
        new_texts = [regex_replace_preserve_case(t, SYNONYM_RULES) for t in texts]
    elif mode == "direction_wrong":
        new_texts = [maybe_swap_text_for_flip(t, horizontal=True, vertical=True) for t in texts]
    elif mode == "direction_drop":
        new_texts = [drop_direction_words(t) for t in texts]
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    out[col] = new_texts
    return out


def count_changed(original: pd.Series, variant: pd.Series) -> int:
    return sum(as_text(a) != as_text(b) for a, b in zip(original.tolist(), variant.tolist()))


def resolve_prompt_path(config_file: str, source_design: str) -> tuple[str, Path, Path]:
    cfg = load_cfg_from_cfg_file(config_file)
    dataset_name = str(cfg.DATASET.NAME)
    prompt_dir = Path(str(cfg.DATASET.TEXT_PROMPT_PATH))
    if not prompt_dir.is_absolute():
        prompt_dir = REPO_ROOT / prompt_dir
    source_file = prompt_dir / f"Test_text_{source_design}.xlsx"
    return dataset_name, prompt_dir, source_file


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate Test_text_<mode>.xlsx prompt files for prompt-grounding stress tests."
    )
    parser.add_argument(
        "--config-file",
        nargs="+",
        required=True,
        help="One or more dataset config files, e.g. configs/BUSI.yaml configs/BUSBRA.yaml",
    )
    parser.add_argument(
        "--source-design",
        default="original",
        help="Existing Test_text_<source-design>.xlsx file used as input. Default: original",
    )
    parser.add_argument(
        "--modes",
        type=parse_csv,
        default=list(DEFAULT_MODES),
        help=(
            "Comma-separated variants to generate. Supported: "
            "no_text,fixed_text,wrong_prompt,synonym_prompt,direction_wrong,direction_drop"
        ),
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for wrong_prompt shuffling. Default: 0")
    parser.add_argument("--no-text-prompt", default=NO_TEXT_PROMPT)
    parser.add_argument("--fixed-prompt", default=FIXED_PROMPT)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing generated files.")
    parser.add_argument("--dry-run", action="store_true", help="Print intended outputs without writing files.")
    args = parser.parse_args()

    supported = set(DEFAULT_MODES) | {"direction_drop"}
    unknown = [m for m in args.modes if m not in supported]
    if unknown:
        raise SystemExit(f"Unsupported mode(s): {', '.join(unknown)}")

    for config_file in args.config_file:
        dataset_name, prompt_dir, source_file = resolve_prompt_path(config_file, args.source_design)
        if not source_file.exists():
            raise FileNotFoundError(source_file)

        df = pd.read_excel(source_file)
        col = description_column(df)
        original_text = df[col].copy()
        direction_count = sum(has_direction_words(as_text(x)) for x in original_text.tolist())

        print(f"[{dataset_name}] source={source_file} rows={len(df)} direction_rows={direction_count}")
        for mode in args.modes:
            output_file = prompt_dir / f"Test_text_{mode}.xlsx"
            variant = make_variant(
                df,
                mode=mode,
                seed=args.seed,
                no_text_prompt=args.no_text_prompt,
                fixed_prompt=args.fixed_prompt,
            )
            changed = count_changed(original_text, variant[col])

            if output_file.exists() and not args.overwrite:
                print(f"  skip {mode}: exists ({output_file}), changed_rows={changed}")
                continue

            if args.dry_run:
                print(f"  dry-run {mode}: would write {output_file}, changed_rows={changed}")
                continue

            output_file.parent.mkdir(parents=True, exist_ok=True)
            variant.to_excel(output_file, index=False)
            print(f"  wrote {mode}: {output_file}, changed_rows={changed}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
