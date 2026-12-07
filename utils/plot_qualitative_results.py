"""Build qualitative result figures for W-PVLMedSeg.

The script uses existing artifacts only:
- original images and masks from data/<dataset>/Test_Folder/{img,label}
- predicted masks from outputs_wpvlmedseg_*/*/seg_results
- uncertainty maps from outputs_wpvlmedseg_*/*/unc_results
- per-sample DSC/NSD from test_Prompt-original.csv

Generated figures:
- assets/WPVLMedSeg_Seg.png
- paper/images/qualitative_main.png
- paper/images/qualitative_failure_uncertainty.png
- paper/images/qualitative_supplement_grid.png
- paper/images/qualitative_data_efficiency.png
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps


SOURCE_DATASETS = {"BUSI", "Kvasir", "ISIC", "BTMRI"}
EFFICIENCY_DATASETS = ["Covid19", "EUS", "BUSI", "BTMRI", "Kvasir", "ISIC"]
ALL_DATASETS = [
    "BUSI",
    "BUSBRA",
    "BUSUC",
    "BUID",
    "UDIAT",
    "Kvasir",
    "ColonDB",
    "ClinicDB",
    "CVC300",
    "BKAI",
    "ISIC",
    "UWaterlooSkinCancer",
    "BTMRI",
    "BRISC",
    "Covid19",
    "EUS",
]

DISPLAY_NAME = {
    "UWaterlooSkinCancer": "UWaterloo",
    "Covid19": "QaTa-COV19",
}

MODALITY = {
    "BUSI": "US",
    "BUSBRA": "US",
    "BUSUC": "US",
    "BUID": "US",
    "UDIAT": "US",
    "Kvasir": "Endo",
    "ColonDB": "Endo",
    "ClinicDB": "Endo",
    "CVC300": "Endo",
    "BKAI": "Endo",
    "ISIC": "Derm",
    "UWaterlooSkinCancer": "Derm",
    "BTMRI": "MRI",
    "BRISC": "MRI",
    "Covid19": "CXR",
    "EUS": "EUS",
}

_FILE_INDEX_CACHE: Dict[Tuple[Path, str, str], Dict[str, Path]] = {}

MAIN_CASES = [
    ("BUSI", "Source ultrasound"),
    ("BUSBRA", "OOD ultrasound"),
    ("Kvasir", "Source endoscopy"),
    ("ClinicDB", "OOD endoscopy"),
    ("ISIC", "Source dermoscopy"),
    ("UWaterlooSkinCancer", "OOD dermoscopy"),
    ("BTMRI", "Source MRI"),
    ("BRISC", "OOD MRI"),
]

FAILURE_CASES = [
    ("UDIAT", "tiny lesion"),
    ("CVC300", "small polyp"),
    ("BTMRI", "tiny/empty MRI"),
    ("EUS", "empty or weak target"),
    ("BUSBRA", "low-contrast US"),
    ("BRISC", "OOD MRI shift"),
]


@dataclass
class MetricRow:
    name: str
    dsc: float
    nsd: float


@dataclass
class ResultSet:
    dataset_dir_name: str
    base_dataset: str
    root: Path
    pred_dir: Path
    unc_dir: Optional[Path]
    csv_path: Path
    rows: List[MetricRow]


@dataclass
class Case:
    dataset: str
    name: str
    dsc: float
    nsd: float
    pred_path: Path
    unc_path: Optional[Path]
    image_path: Path
    mask_path: Path
    tag: str
    result_set: ResultSet


def display_name(dataset: str) -> str:
    return DISPLAY_NAME.get(dataset, dataset)


def safe_float(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def read_metric_rows(csv_path: Path) -> List[MetricRow]:
    rows: List[MetricRow] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("Name") or row.get("name") or row.get("Image") or row.get("image")
            if not name:
                continue
            rows.append(MetricRow(name=name, dsc=safe_float(row.get("DSC", "")), nsd=safe_float(row.get("NSD", ""))))
    return rows


def find_first_model_dir(seed_dir: Path) -> Optional[Path]:
    dirs = [p for p in seed_dir.iterdir() if p.is_dir()]
    if dirs:
        return sorted(dirs, key=lambda p: p.name)[0]
    return None


def find_result_set(root: Path, dataset_dir_name: str, base_dataset: Optional[str] = None) -> Optional[ResultSet]:
    base_dataset = base_dataset or dataset_dir_name.split("_")[0]
    dataset_root = root / dataset_dir_name
    seg_root = dataset_root / "seg_results"
    if not seg_root.exists():
        return None

    seed_dirs = [p for p in seg_root.iterdir() if p.is_dir()]
    if not seed_dirs:
        return None
    seed_dir = sorted(seed_dirs, key=lambda p: p.name)[0]
    pred_dir = find_first_model_dir(seed_dir)
    if pred_dir is None:
        return None

    csv_path = seed_dir / "test_Prompt-original.csv"
    if not csv_path.exists():
        return None

    unc_dir = None
    candidate_unc = dataset_root / "unc_results" / seed_dir.name / pred_dir.name
    if candidate_unc.exists():
        unc_dir = candidate_unc

    rows = read_metric_rows(csv_path)
    return ResultSet(
        dataset_dir_name=dataset_dir_name,
        base_dataset=base_dataset,
        root=root,
        pred_dir=pred_dir,
        unc_dir=unc_dir,
        csv_path=csv_path,
        rows=rows,
    )


def build_file_index(folder: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    if not folder.exists():
        return index
    for path in folder.iterdir():
        if not path.is_file():
            continue
        index[path.name.lower()] = path
        index[path.stem.lower()] = path
        stem = path.stem.lower()
        if stem.endswith("_segmentation"):
            index[stem[: -len("_segmentation")]] = path
    return index


def lookup_keys(name: str) -> List[str]:
    key_name = name.lower()
    key_stem = Path(name).stem.lower()
    keys = [key_name, key_stem]
    for suffix in ("_segmentation", "_mask", "_label"):
        if key_stem.endswith(suffix):
            keys.append(key_stem[: -len(suffix)])
    return keys


def find_image_and_mask(repo: Path, dataset: str, name: str) -> Tuple[Optional[Path], Optional[Path]]:
    test_root = repo / "data" / dataset / "Test_Folder"
    img_dir = test_root / "img"
    mask_dir = test_root / "label"
    img_key = (repo, dataset, "img")
    mask_key = (repo, dataset, "label")
    if img_key not in _FILE_INDEX_CACHE:
        _FILE_INDEX_CACHE[img_key] = build_file_index(img_dir)
    if mask_key not in _FILE_INDEX_CACHE:
        _FILE_INDEX_CACHE[mask_key] = build_file_index(mask_dir)
    img_index = _FILE_INDEX_CACHE[img_key]
    mask_index = _FILE_INDEX_CACHE[mask_key]

    image = None
    mask = None
    for key in lookup_keys(name):
        image = image or img_index.get(key)
        mask = mask or mask_index.get(key)
    return image, mask


def mask_foreground_ratio(mask_path: Path) -> float:
    mask = np.array(Image.open(mask_path).convert("L"))
    return float((mask > 127).mean())


def valid_case_from_row(repo: Path, result: ResultSet, row: MetricRow) -> Optional[Case]:
    pred_path = result.pred_dir / row.name
    if not pred_path.exists():
        return None
    image_path, mask_path = find_image_and_mask(repo, result.base_dataset, row.name)
    if image_path is None or mask_path is None:
        return None
    unc_path = result.unc_dir / row.name if result.unc_dir is not None else None
    if unc_path is not None and not unc_path.exists():
        unc_path = None
    tag = "Source" if result.base_dataset in SOURCE_DATASETS else "OOD"
    return Case(
        dataset=result.base_dataset,
        name=row.name,
        dsc=row.dsc,
        nsd=row.nsd,
        pred_path=pred_path,
        unc_path=unc_path,
        image_path=image_path,
        mask_path=mask_path,
        tag=tag,
        result_set=result,
    )


def row_score(row: MetricRow) -> float:
    nsd = row.nsd if math.isfinite(row.nsd) else row.dsc
    return 0.65 * row.dsc + 0.35 * nsd


def select_high_metric_case(
    repo: Path,
    result: ResultSet,
    min_fg: float = 0.001,
    max_fg: float = 0.65,
    max_tries: int = 8000,
) -> Optional[Case]:
    rows = [r for r in result.rows if math.isfinite(r.dsc)]
    rows.sort(key=lambda r: (-row_score(r), -r.dsc, -(r.nsd if math.isfinite(r.nsd) else r.dsc)))
    fallback: Optional[Case] = None
    for row in rows[:max_tries]:
        case = valid_case_from_row(repo, result, row)
        if case is None:
            continue
        if fallback is None:
            fallback = case
        try:
            fg_ratio = mask_foreground_ratio(case.mask_path)
            if min_fg <= fg_ratio <= max_fg:
                return case
        except Exception:
            return case
    return fallback


def select_hard_case(repo: Path, result: ResultSet, min_fg: float = 0.0005, max_tries: int = 200) -> Optional[Case]:
    rows = [r for r in result.rows if math.isfinite(r.dsc)]
    rows.sort(key=lambda r: r.dsc)
    fallback: Optional[Case] = None
    for row in rows[:max_tries]:
        case = valid_case_from_row(repo, result, row)
        if case is None:
            continue
        if fallback is None:
            fallback = case
        try:
            if mask_foreground_ratio(case.mask_path) >= min_fg:
                return case
        except Exception:
            return case
    return fallback


def load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def load_mask(path: Path, size: Tuple[int, int]) -> np.ndarray:
    mask = Image.open(path).convert("L")
    if mask.size != size:
        mask = mask.resize(size, Image.Resampling.NEAREST)
    return np.array(mask) > 127


def resize_to_square(arr: np.ndarray, size: int = 224, is_mask: bool = False) -> np.ndarray:
    if arr.ndim == 2:
        img = Image.fromarray((arr.astype(np.uint8) * 255) if is_mask else arr.astype(np.uint8), mode="L")
        bg_color = 0
    else:
        img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        bg_color = (0, 0, 0)
    resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
    img.thumbnail((size, size), resample=resample)
    canvas = Image.new(img.mode, (size, size), bg_color)
    x = (size - img.size[0]) // 2
    y = (size - img.size[1]) // 2
    canvas.paste(img, (x, y))
    out = np.array(canvas)
    if is_mask:
        return out > 127
    return out


def edge(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    if m.size == 0:
        return m
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    center = padded[1:-1, 1:-1]
    eroded = (
        center
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return center & ~eroded


def dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    out = mask.astype(bool)
    for _ in range(radius):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return out


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], alpha: float) -> np.ndarray:
    out = image.astype(np.float32).copy()
    c = np.array(color, dtype=np.float32)
    out[mask] = (1.0 - alpha) * out[mask] + alpha * c
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_contour(image: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], radius: int = 1) -> np.ndarray:
    out = image.copy()
    e = dilate(edge(mask), radius=radius)
    out[e] = np.array(color, dtype=np.uint8)
    return out


def make_case_images(case: Case, cell: int = 224) -> Dict[str, np.ndarray]:
    raw = load_rgb(case.image_path)
    h, w = raw.shape[:2]
    gt = load_mask(case.mask_path, (w, h))
    pred = load_mask(case.pred_path, (w, h))

    raw_sq = resize_to_square(raw, cell)
    gt_sq = resize_to_square(gt, cell, is_mask=True)
    pred_sq = resize_to_square(pred, cell, is_mask=True)

    image = raw_sq
    gt_vis = draw_contour(raw_sq, gt_sq, (255, 183, 0), radius=2)
    pred_vis = overlay_mask(raw_sq, pred_sq, (0, 126, 220), 0.45)
    pred_vis = draw_contour(pred_vis, gt_sq, (255, 183, 0), radius=1)
    pred_vis = draw_contour(pred_vis, pred_sq, (0, 126, 220), radius=1)

    tp = gt_sq & pred_sq
    fp = (~gt_sq) & pred_sq
    fn = gt_sq & (~pred_sq)
    err = raw_sq.copy()
    err = overlay_mask(err, tp, (0, 126, 220), 0.38)
    err = overlay_mask(err, fp, (230, 70, 70), 0.55)
    err = overlay_mask(err, fn, (255, 210, 0), 0.65)
    err = draw_contour(err, gt_sq, (255, 183, 0), radius=1)

    if case.unc_path is not None:
        unc = load_rgb(case.unc_path)
        unc_vis = resize_to_square(unc, cell)
    else:
        unc_vis = np.zeros_like(raw_sq)
        pil = Image.fromarray(unc_vis)
        draw = ImageDraw.Draw(pil)
        draw.text((cell // 2 - 34, cell // 2 - 8), "N/A", fill=(180, 180, 180))
        unc_vis = np.array(pil)

    return {"image": image, "gt": gt_vis, "pred": pred_vis, "error": err, "unc": unc_vis}


def imshow(ax, arr: np.ndarray):
    ax.imshow(arr)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def save_figure(fig, path: Path, dpi: int = 300):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def add_row_label(ax, text: str, fontsize: int = 8):
    ax.axis("off")
    ax.text(
        0.02,
        0.5,
        text,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color="#111111",
    )


def build_main_figure(cases: Sequence[Case], output: Path):
    columns = ["Case", "Image", "GT contour", "Prediction", "Uncertainty"]
    fig, axes = plt.subplots(
        len(cases),
        len(columns),
        figsize=(10.4, 1.75 * len(cases)),
        gridspec_kw={"width_ratios": [0.88, 1, 1, 1, 1]},
    )
    if len(cases) == 1:
        axes = axes[None, :]
    for j, col in enumerate(columns):
        axes[0, j].set_title(col, fontsize=10, fontweight="bold", pad=8)
    for i, case in enumerate(cases):
        imgs = make_case_images(case)
        label = (
            f"{display_name(case.dataset)} ({MODALITY.get(case.dataset, '')})\n"
            f"{case.tag}\n"
            f"DSC {case.dsc*100:.1f}\n"
            f"NSD {case.nsd*100:.1f}"
        )
        add_row_label(axes[i, 0], label, fontsize=8)
        for j, key in enumerate(["image", "gt", "pred", "unc"], start=1):
            imshow(axes[i, j], imgs[key])
    fig.text(0.5, 0.01, "Orange contour: ground truth. Blue overlay: W-PVLMedSeg prediction.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=0.18, w_pad=0.18)
    save_figure(fig, output)


def build_failure_figure(cases: Sequence[Case], output: Path):
    columns = ["Case", "Image", "GT contour", "Prediction", "Error map", "Uncertainty"]
    fig, axes = plt.subplots(
        len(cases),
        len(columns),
        figsize=(12.3, 1.85 * len(cases)),
        gridspec_kw={"width_ratios": [0.88, 1, 1, 1, 1, 1]},
    )
    if len(cases) == 1:
        axes = axes[None, :]
    for j, col in enumerate(columns):
        axes[0, j].set_title(col, fontsize=10, fontweight="bold", pad=8)
    for i, case in enumerate(cases):
        imgs = make_case_images(case)
        label = (
            f"{display_name(case.dataset)}\n"
            f"{textwrap.fill(case.tag, width=14)}\n"
            f"DSC {case.dsc*100:.1f}"
        )
        add_row_label(axes[i, 0], label, fontsize=8)
        for j, key in enumerate(["image", "gt", "pred", "error", "unc"], start=1):
            imshow(axes[i, j], imgs[key])
    fig.text(
        0.5,
        0.01,
        "Error map: true positive in blue, false positive in red, false negative in yellow.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=0.2, w_pad=0.18)
    save_figure(fig, output)


def build_supplement_grid(cases: Sequence[Case], output: Path):
    ncols = 4
    nrows = math.ceil(len(cases) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(10.4, 3.05 * nrows))
    axes = np.asarray(axes).reshape(nrows, ncols)
    for ax in axes.ravel():
        ax.axis("off")
    for idx, case in enumerate(cases):
        r, c = divmod(idx, ncols)
        imgs = make_case_images(case, cell=260)
        imshow(axes[r, c], imgs["pred"])
        title = (
            f"{display_name(case.dataset)} | {MODALITY.get(case.dataset, '')} | {case.tag}\n"
            f"DSC {case.dsc*100:.1f} / NSD {case.nsd*100:.1f}"
        )
        axes[r, c].set_title(title, fontsize=8.5, fontweight="bold", pad=8)
    fig.text(0.5, 0.015, "Orange contour: ground truth. Blue overlay: W-PVLMedSeg prediction.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=1.05, w_pad=0.25)
    save_figure(fig, output)


def build_data_efficiency_figure(repo: Path, output: Path, efficiency_root: Path):
    ratio_labels = [("10", "_10"), ("25", "_25"), ("50", "_50"), ("100", "")]
    selected: List[Tuple[str, str, Dict[str, Case]]] = []

    for dataset in EFFICIENCY_DATASETS:
        results: Dict[str, ResultSet] = {}
        for ratio, suffix in ratio_labels:
            dataset_dir = f"{dataset}{suffix}"
            result = find_result_set(efficiency_root, dataset_dir, base_dataset=dataset)
            if result is None:
                continue
            results[ratio] = result
        if len(results) != len(ratio_labels):
            continue

        row_by_ratio = {ratio: {r.name: r for r in result.rows} for ratio, result in results.items()}
        common = set.intersection(*(set(v.keys()) for v in row_by_ratio.values()))
        def candidate_score(name: str) -> float:
            ratio_scores = [row_score(row_by_ratio[ratio][name]) for ratio in ["10", "25", "50", "100"]]
            full_score = ratio_scores[-1]
            mean_score = float(np.mean(ratio_scores))
            min_score = float(np.min(ratio_scores))
            improvement = max(0.0, row_by_ratio["100"][name].dsc - row_by_ratio["10"][name].dsc)
            score = 0.60 * full_score + 0.30 * mean_score + 0.10 * min_score + 0.03 * improvement
            if full_score < 0.75:
                score -= 1.0
            if min_score < 0.20:
                score -= 0.15
            return score

        # EUS and Covid19 can contain thousands of test cases. Rank by CSV metrics
        # first, then validate only the strongest candidates that have usable masks.
        candidate_names = sorted(common, key=candidate_score, reverse=True)[:8000]

        best_name = None
        best_score = -999.0
        for name in candidate_names:
            case_full = valid_case_from_row(repo, results["100"], row_by_ratio["100"][name])
            case_10 = valid_case_from_row(repo, results["10"], row_by_ratio["10"][name])
            if case_full is None or case_10 is None:
                continue
            try:
                fg_ratio = mask_foreground_ratio(case_full.mask_path)
                if fg_ratio < 0.001 or fg_ratio > 0.65:
                    continue
            except Exception:
                pass
            score = candidate_score(name)
            if score > best_score:
                best_score = score
                best_name = name
        if best_name is None:
            continue
        cases_by_ratio: Dict[str, Case] = {}
        for ratio in ["10", "25", "50", "100"]:
            cases_by_ratio[ratio] = valid_case_from_row(repo, results[ratio], row_by_ratio[ratio][best_name])
        if all(cases_by_ratio.values()):
            selected.append((dataset, best_name, cases_by_ratio))

    columns = ["Dataset", "Image + GT", "10%", "25%", "50%", "100%"]
    fig, axes = plt.subplots(
        len(selected),
        len(columns),
        figsize=(12.8, 2.2 * max(1, len(selected))),
        gridspec_kw={"width_ratios": [0.7, 1, 1, 1, 1, 1]},
    )
    if len(selected) == 1:
        axes = axes[None, :]
    for j, col in enumerate(columns):
        axes[0, j].set_title(col, fontsize=10, fontweight="bold", pad=8)

    for i, (dataset, _name, cases_by_ratio) in enumerate(selected):
        base_case = cases_by_ratio["100"]
        imgs = make_case_images(base_case)
        add_row_label(axes[i, 0], display_name(dataset), fontsize=8.5)
        imshow(axes[i, 1], imgs["gt"])
        axes[i, 1].set_xlabel("GT contour", fontsize=8, fontweight="bold", labelpad=3)
        for j, ratio in enumerate(["10", "25", "50", "100"], start=2):
            case = cases_by_ratio[ratio]
            imgs = make_case_images(case)
            imshow(axes[i, j], imgs["pred"])
            axes[i, j].set_xlabel(f"DSC {case.dsc*100:.1f}", fontsize=8, fontweight="bold", labelpad=3)
    fig.text(0.5, 0.01, "Same test sample evaluated with models trained from different annotation ratios.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=0.85, w_pad=0.16)
    save_figure(fig, output)


def collect_cases(repo: Path, ood_root: Path, efficiency_root: Path) -> Tuple[List[Case], List[Case], List[Case]]:
    main_cases: List[Case] = []
    for dataset, tag in MAIN_CASES:
        result = find_result_set(ood_root, dataset)
        if result is None:
            result = find_result_set(efficiency_root, dataset)
        if result is None:
            continue
        case = select_high_metric_case(repo, result)
        if case is not None:
            case.tag = tag
            main_cases.append(case)

    failure_cases: List[Case] = []
    for dataset, tag in FAILURE_CASES:
        result = find_result_set(ood_root, dataset)
        if result is None:
            result = find_result_set(efficiency_root, dataset)
        if result is None:
            continue
        case = select_hard_case(repo, result)
        if case is not None:
            case.tag = tag
            failure_cases.append(case)

    supplement_cases: List[Case] = []
    for dataset in ALL_DATASETS:
        result = find_result_set(ood_root, dataset)
        if result is None:
            result = find_result_set(efficiency_root, dataset)
        if result is None:
            continue
        case = select_high_metric_case(repo, result)
        if case is not None:
            case.tag = "Source" if dataset in SOURCE_DATASETS else "OOD"
            if dataset in {"Covid19", "EUS"}:
                case.tag = "ID"
            supplement_cases.append(case)

    return main_cases, failure_cases, supplement_cases


def main():
    parser = argparse.ArgumentParser(description="Plot qualitative W-PVLMedSeg figures.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    paper_images = repo / "paper" / "images"
    assets = repo / "assets"
    ood_root = repo / "outputs_wpvlmedseg_ood"
    efficiency_root = repo / "outputs_wpvlmedseg_efficiency"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 10,
            "figure.dpi": args.dpi,
        }
    )

    main_cases, failure_cases, supplement_cases = collect_cases(repo, ood_root, efficiency_root)
    if not main_cases:
        raise RuntimeError("No main qualitative cases were found.")

    main_path = paper_images / "qualitative_main.png"
    build_main_figure(main_cases, main_path)
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(main_path, assets / "WPVLMedSeg_Seg.png")

    if failure_cases:
        build_failure_figure(failure_cases, paper_images / "qualitative_failure_uncertainty.png")
    if supplement_cases:
        build_supplement_grid(supplement_cases, paper_images / "qualitative_supplement_grid.png")
    build_data_efficiency_figure(repo, paper_images / "qualitative_data_efficiency.png", efficiency_root)

    print("Generated qualitative figures:")
    for path in [
        main_path,
        assets / "WPVLMedSeg_Seg.png",
        paper_images / "qualitative_failure_uncertainty.png",
        paper_images / "qualitative_supplement_grid.png",
        paper_images / "qualitative_data_efficiency.png",
    ]:
        if path.exists():
            print(f"- {path.relative_to(repo)}")


if __name__ == "__main__":
    main()
