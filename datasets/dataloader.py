
import os
import random
from typing import Callable, Optional, Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as F

from .prompt_utils import has_direction_words, maybe_swap_text_for_flip

CLIP_NORMALIZE = T.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)
OPENCLIP_NORMALIZE = T.Normalize(
    mean=[0.48145466, 0.4578275, 0.40821073],
    std=[0.26862954, 0.26130258, 0.27577711],
)

ENDO_DATASETS = {"kvasir", "colondb", "clinicdb", "cvc300", "bkai"}
ULTRASOUND_DATASETS = {"busi", "busbra", "busuc", "buid", "udiat"}
DERM_DATASETS = {"isic", "uwaterlooskincancer"}
MRI_DATASETS = {"btmri", "brisc"}
CXR_DATASETS = {"covid19", "qatacov19"}
EUS_DATASETS = {"eus"}


def _cfg_get(cfg, path, default=None):
    if cfg is None:
        return default
    cur = cfg
    for key in path.split('.'):
        if hasattr(cur, key):
            cur = getattr(cur, key)
        elif isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return default
    return cur


def _pp_get(cfg, key, default=None):
    return _cfg_get(cfg, f'DATASET.PREPROCESS.{key}', default)


def _aug_get(cfg, key, default=None):
    return _cfg_get(cfg, f'TRAIN.AUG.{key}', default)


def _base_task_name(task_name: str) -> str:
    return str(task_name).split('_')[0].lower()


def infer_modality(task_name: str, cfg=None) -> str:
    modality = _cfg_get(cfg, 'DATASET.MODALITY', None)
    if modality is not None:
        return str(modality).lower()

    name = _base_task_name(task_name)
    if name in ENDO_DATASETS:
        return 'endo'
    if name in ULTRASOUND_DATASETS:
        return 'ultrasound'
    if name in DERM_DATASETS:
        return 'derm'
    if name in MRI_DATASETS:
        return 'mri'
    if name in CXR_DATASETS:
        return 'cxr'
    if name in EUS_DATASETS:
        return 'eus'
    return 'rgb'


def get_normalize_transform(cfg=None):
    mode = str(_pp_get(cfg, 'NORMALIZE', 'imagenet_clip')).lower()
    if mode in {'open_clip', 'openai_clip', 'openai'}:
        return OPENCLIP_NORMALIZE
    return CLIP_NORMALIZE


def to_long_tensor(pic):
    if isinstance(pic, Image.Image):
        pic = np.array(pic, dtype=np.uint8)
    return torch.from_numpy(np.array(pic, dtype=np.uint8)).long()


def correct_dims(*images):
    out = []
    for img in images:
        if img.ndim == 2:
            out.append(np.expand_dims(img, axis=2))
        else:
            out.append(img)
    return out[0] if len(out) == 1 else out


def binarize_mask(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.dtype == np.bool_:
        return mask.astype(np.uint8)
    max_val = float(np.max(mask)) if mask.size else 0.0
    if max_val <= 1.0:
        return (mask > 0).astype(np.uint8)
    return (mask >= threshold).astype(np.uint8)


def percentile_clip(gray: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    lo = np.percentile(gray, low)
    hi = np.percentile(gray, high)
    gray = np.clip(gray.astype(np.float32), lo, hi)
    gray = (gray - lo) / max(hi - lo, 1e-6)
    return np.clip(gray * 255.0, 0, 255).astype(np.uint8)


def _largest_bbox(binary: np.ndarray):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = 1 + int(np.argmax(areas))
    x = stats[idx, cv2.CC_STAT_LEFT]
    y = stats[idx, cv2.CC_STAT_TOP]
    w = stats[idx, cv2.CC_STAT_WIDTH]
    h = stats[idx, cv2.CC_STAT_HEIGHT]
    return x, y, w, h


def crop_valid_fov(image: np.ndarray, mask: Optional[np.ndarray] = None, gray_thr: int = 8, min_keep_ratio: float = 0.55, return_meta: bool = False):
    orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
    crop_meta = {
        'crop_xywh': np.array([0, 0, orig_w, orig_h], dtype=np.int32),
        'crop_applied': np.array([0], dtype=np.int32),
    }

    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[..., 0]
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    valid = (gray > gray_thr).astype(np.uint8)
    valid = cv2.morphologyEx(valid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    valid = cv2.morphologyEx(valid, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    bbox = _largest_bbox(valid)
    if bbox is None:
        return (image, mask, crop_meta) if return_meta else (image, mask)

    x, y, w, h = bbox
    keep_ratio = (w * h) / float(max(1, image.shape[0] * image.shape[1]))
    if keep_ratio < min_keep_ratio:
        return (image, mask, crop_meta) if return_meta else (image, mask)

    crop_meta['crop_xywh'] = np.array([x, y, w, h], dtype=np.int32)
    crop_meta['crop_applied'] = np.array([1], dtype=np.int32)
    image = image[y:y + h, x:x + w]
    if mask is not None:
        mask = mask[y:y + h, x:x + w]
    return (image, mask, crop_meta) if return_meta else (image, mask)


def crop_dark_frame(image: np.ndarray, mask: Optional[np.ndarray] = None, gray_thr: int = 12, min_keep_ratio: float = 0.60, return_meta: bool = False):
    orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
    crop_meta = {
        'crop_xywh': np.array([0, 0, orig_w, orig_h], dtype=np.int32),
        'crop_applied': np.array([0], dtype=np.int32),
    }

    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[..., 0]
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    valid = (gray > gray_thr).astype(np.uint8)
    valid = cv2.morphologyEx(valid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    valid = cv2.morphologyEx(valid, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    bbox = _largest_bbox(valid)
    if bbox is None:
        return (image, mask, crop_meta) if return_meta else (image, mask)

    x, y, w, h = bbox
    keep_ratio = (w * h) / float(max(1, image.shape[0] * image.shape[1]))
    if keep_ratio < min_keep_ratio:
        return (image, mask, crop_meta) if return_meta else (image, mask)

    crop_meta['crop_xywh'] = np.array([x, y, w, h], dtype=np.int32)
    crop_meta['crop_applied'] = np.array([1], dtype=np.int32)
    image = image[y:y + h, x:x + w]
    if mask is not None:
        mask = mask[y:y + h, x:x + w]
    return (image, mask, crop_meta) if return_meta else (image, mask)


def enhance_endo_luminance(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = percentile_clip(l, 1.0, 99.0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _ensure_gray_uint8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[..., 0]
    else:
        gray = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)
    return gray.astype(np.uint8)


def _ultrasound_percentile_normalize(gray: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    lo = np.percentile(gray, low)
    hi = np.percentile(gray, high)
    if hi <= lo:
        return np.clip(gray / 255.0, 0.0, 1.0).astype(np.float32)
    gray = np.clip((gray - lo) / (hi - lo), 0.0, 1.0)
    return gray.astype(np.float32)


def _ultrasound_apply_clahe(gray_float: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    gray_u8 = np.clip(gray_float * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])))
    return clahe.apply(gray_u8).astype(np.float32) / 255.0


def _ultrasound_apply_depth_attenuation(gray_float: np.ndarray, top_gain=(0.98, 1.08), bottom_gain=(0.62, 0.92)) -> np.ndarray:
    h, w = gray_float.shape[:2]
    top = random.uniform(float(top_gain[0]), float(top_gain[1]))
    bottom = random.uniform(float(bottom_gain[0]), float(bottom_gain[1]))
    grad = np.linspace(top, bottom, h, dtype=np.float32).reshape(h, 1)
    return np.clip(gray_float * grad, 0.0, 1.0)


def _ultrasound_apply_shadow(gray_float: np.ndarray, alpha=(0.10, 0.28), sigma_ratio=(0.08, 0.22), top_frac=(0.08, 0.35)) -> np.ndarray:
    h, w = gray_float.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = random.uniform(0.15, 0.85) * max(w - 1, 1)
    sigma = random.uniform(float(sigma_ratio[0]), float(sigma_ratio[1])) * max(w, 1)
    start_y = random.uniform(float(top_frac[0]), float(top_frac[1])) * max(h - 1, 1)
    ramp = np.clip((yy - start_y) / max(h - start_y, 1.0), 0.0, 1.0)
    band = np.exp(-0.5 * ((xx - cx) / max(sigma, 1.0)) ** 2)
    strength = random.uniform(float(alpha[0]), float(alpha[1]))
    shadow = 1.0 - strength * band * ramp
    return np.clip(gray_float * shadow, 0.0, 1.0)


def _estimate_colorfulness(image: np.ndarray) -> float:
    if image.ndim < 3 or image.shape[2] < 3:
        return 0.0
    rgb = image[..., :3].astype(np.float32)
    rg = np.abs(rgb[..., 0] - rgb[..., 1])
    yb = np.abs(0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2])
    return float(np.sqrt(rg.var() + yb.var()) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def _augment_ultrasound_gray_exact(gray_float: np.ndarray, cfg=None) -> np.ndarray:
    if random.random() < float(_aug_get(cfg, 'ULTRASOUND_CLAHE_P', 0.30)):
        gray_float = _ultrasound_apply_clahe(
            gray_float,
            clip_limit=float(_aug_get(cfg, 'ULTRASOUND_CLAHE_CLIP_LIMIT', 2.0)),
            tile_grid_size=tuple(int(x) for x in _aug_get(cfg, 'ULTRASOUND_CLAHE_TILE', [8, 8])),
        )

    if random.random() < float(_aug_get(cfg, 'ULTRASOUND_GAMMA_P', 0.30)):
        gamma_min, gamma_max = _aug_get(cfg, 'ULTRASOUND_GAMMA_RANGE', [0.75, 1.35])
        gamma = random.uniform(float(gamma_min), float(gamma_max))
        gray_float = np.power(np.clip(gray_float, 1e-6, 1.0), gamma)

    if random.random() < float(_aug_get(cfg, 'ULTRASOUND_DEPTH_ATTEN_P', 0.0)):
        gray_float = _ultrasound_apply_depth_attenuation(
            gray_float,
            top_gain=tuple(float(x) for x in _aug_get(cfg, 'ULTRASOUND_DEPTH_ATTEN_TOP_RANGE', [0.98, 1.08])),
            bottom_gain=tuple(float(x) for x in _aug_get(cfg, 'ULTRASOUND_DEPTH_ATTEN_BOTTOM_RANGE', [0.62, 0.92])),
        )

    if random.random() < float(_aug_get(cfg, 'ULTRASOUND_SHADOW_P', 0.0)):
        gray_float = _ultrasound_apply_shadow(
            gray_float,
            alpha=tuple(float(x) for x in _aug_get(cfg, 'ULTRASOUND_SHADOW_ALPHA', [0.10, 0.28])),
            sigma_ratio=tuple(float(x) for x in _aug_get(cfg, 'ULTRASOUND_SHADOW_SIGMA_RATIO', [0.08, 0.22])),
            top_frac=tuple(float(x) for x in _aug_get(cfg, 'ULTRASOUND_SHADOW_TOP_FRAC', [0.08, 0.35])),
        )

    if random.random() < float(_aug_get(cfg, 'ULTRASOUND_BLUR_P', 0.15)):
        k = random.choice([3, 5])
        gray_float = cv2.GaussianBlur(gray_float, (k, k), 0)

    if random.random() < float(_aug_get(cfg, 'ULTRASOUND_NOISE_P', 0.20)):
        std = float(_aug_get(cfg, 'ULTRASOUND_NOISE_STD', 0.02))
        gray_float = gray_float + np.random.normal(0.0, std, size=gray_float.shape).astype(np.float32)

    return np.clip(gray_float, 0.0, 1.0)


def _prepare_ultrasound_pil_image(image: np.ndarray, cfg=None, is_train: bool = False) -> Image.Image:
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.ndim == 3 and image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    image = image.astype(np.uint8)

    use_preprocess = bool(_pp_get(cfg, 'ULTRASOUND_PREPROCESS', True))
    if not use_preprocess:
        return Image.fromarray(image)

    p_low, p_high = _pp_get(cfg, 'ULTRASOUND_PERCENTILES', [1.0, 99.0])
    default_mode = 'auto' if _base_task_name(str(_cfg_get(cfg, 'DATASET.NAME', ''))) == 'buid' else 'gray'
    input_mode = str(_pp_get(cfg, 'ULTRASOUND_INPUT_MODE', default_mode)).lower()
    if input_mode == 'auto':
        color_thr = float(_pp_get(cfg, 'ULTRASOUND_COLORFULNESS_THR', 6.0))
        input_mode = 'rgb' if _estimate_colorfulness(image) >= color_thr else 'gray'

    if input_mode in {'rgb', 'color'}:
        if bool(_pp_get(cfg, 'ULTRASOUND_RGB_LUMA_ONLY', True)):
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            l = _ultrasound_percentile_normalize(l.astype(np.float32), float(p_low), float(p_high))
            if is_train and bool(_aug_get(cfg, 'ULTRASOUND_ENABLE', True)):
                l = _augment_ultrasound_gray_exact(l, cfg=cfg)
            l = np.clip(l * 255.0, 0, 255).astype(np.uint8)
            image = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)
        return Image.fromarray(image.astype(np.uint8))

    gray = _ensure_gray_uint8(image).astype(np.float32)
    gray = _ultrasound_percentile_normalize(gray, float(p_low), float(p_high))
    if is_train and bool(_aug_get(cfg, 'ULTRASOUND_ENABLE', True)):
        gray = _augment_ultrasound_gray_exact(gray, cfg=cfg)
    image = np.stack([gray, gray, gray], axis=-1)
    image = (image * 255.0).astype(np.uint8)
    return Image.fromarray(image)


def _ultrasound_random_resized_crop_pair(image: Image.Image, mask: Image.Image, scale=(0.85, 1.0)):
    w, h = image.size
    s = random.uniform(float(scale[0]), float(scale[1]))
    crop_w = max(8, int(w * s))
    crop_h = max(8, int(h * s))
    if crop_w >= w or crop_h >= h:
        return image, mask
    left = random.randint(0, w - crop_w)
    top = random.randint(0, h - crop_h)
    image = F.resized_crop(image, top, left, crop_h, crop_w, (h, w), interpolation=T.InterpolationMode.BILINEAR)
    mask = F.resized_crop(mask, top, left, crop_h, crop_w, (h, w), interpolation=T.InterpolationMode.NEAREST)
    return image, mask


def _ultrasound_random_focus_crop_pair(image: Image.Image, mask: Image.Image, scale=(0.70, 1.0), min_fg_keep: float = 0.95, tries: int = 10):
    mask_np = np.array(mask, dtype=np.uint8)
    ys, xs = np.where(mask_np > 0)
    if len(xs) == 0:
        return _ultrasound_random_resized_crop_pair(image, mask, scale=scale)

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    w, h = image.size
    fg_sum = int(mask_np.sum())

    for _ in range(max(1, int(tries))):
        ratio = random.uniform(float(scale[0]), float(scale[1]))
        crop_w = max(int(round(w * ratio)), (x1 - x0 + 1) + 4)
        crop_h = max(int(round(h * ratio)), (y1 - y0 + 1) + 4)
        crop_w = min(crop_w, w)
        crop_h = min(crop_h, h)

        min_left = max(0, x1 - crop_w + 1)
        max_left = min(x0, w - crop_w)
        min_top = max(0, y1 - crop_h + 1)
        max_top = min(y0, h - crop_h)

        left = min_left if max_left < min_left else random.randint(min_left, max_left)
        top = min_top if max_top < min_top else random.randint(min_top, max_top)

        crop_mask = mask_np[top:top + crop_h, left:left + crop_w]
        if crop_mask.sum() < min_fg_keep * fg_sum:
            continue

        image_crop = F.resized_crop(image, top, left, crop_h, crop_w, (h, w), interpolation=T.InterpolationMode.BILINEAR)
        mask_crop = F.resized_crop(mask, top, left, crop_h, crop_w, (h, w), interpolation=T.InterpolationMode.NEAREST)
        return image_crop, mask_crop

    return image, mask


def _ultrasound_random_rotate(image: Image.Image, mask: Image.Image, max_deg: float = 20.0):
    angle = random.uniform(-max_deg, max_deg)
    img_np = np.array(image)
    mask_np = np.array(mask)
    h, w = img_np.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
    img_np = cv2.warpAffine(img_np, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask_np = cv2.warpAffine(mask_np, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return Image.fromarray(img_np.astype(np.uint8)), Image.fromarray(mask_np.astype(np.uint8))


def _ultrasound_meta(image: np.ndarray, output_size):
    target_h, target_w = int(output_size[0]), int(output_size[1])
    orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
    resize_meta = {
        'orig_hw': np.array([orig_h, orig_w], dtype=np.int32),
        'resized_hw': np.array([target_h, target_w], dtype=np.int32),
        'pad_tblr': np.array([0, 0, 0, 0], dtype=np.int32),
        'keep_aspect_ratio': np.array([0], dtype=np.int32),
    }
    crop_meta = {
        'crop_xywh': np.array([0, 0, orig_w, orig_h], dtype=np.int32),
        'crop_applied': np.array([0], dtype=np.int32),
    }
    return resize_meta, crop_meta


def _prepare_ultrasound_pair(sample, image: np.ndarray, mask: np.ndarray, output_size, cfg=None, is_train: bool = False):
    if mask.ndim == 3:
        mask = mask[..., 0]

    resize_meta, crop_meta = _ultrasound_meta(image, output_size)
    image = preprocess_image_by_modality(image, 'ultrasound', is_train=is_train, cfg=cfg)
    image = Image.fromarray(image.astype(np.uint8))
    mask = Image.fromarray(mask.astype(np.uint8))

    if is_train and bool(_aug_get(cfg, 'ULTRASOUND_ENABLE', True)):
        focus_scale = _aug_get(cfg, 'ULTRASOUND_FOCUS_CROP_SCALE', [0.70, 1.0])
        if random.random() < float(_aug_get(cfg, 'ULTRASOUND_FOCUS_CROP_P', 0.0)):
            image, mask = _ultrasound_random_focus_crop_pair(
                image,
                mask,
                scale=(float(focus_scale[0]), float(focus_scale[1])),
                min_fg_keep=float(_aug_get(cfg, 'ULTRASOUND_FOCUS_MIN_FG_KEEP', 0.95)),
            )

        crop_scale = _aug_get(cfg, 'ULTRASOUND_RANDOM_RESIZED_CROP_SCALE', [0.85, 1.0])
        if random.random() < float(_aug_get(cfg, 'ULTRASOUND_RANDOM_RESIZED_CROP_P', 0.35)):
            image, mask = _ultrasound_random_resized_crop_pair(
                image,
                mask,
                scale=(float(crop_scale[0]), float(crop_scale[1])),
            )
        if random.random() < float(_aug_get(cfg, 'ULTRASOUND_HFLIP_P', 0.50)):
            image = F.hflip(image)
            mask = F.hflip(mask)
            if bool(_cfg_get(cfg, 'TRAIN.PROMPT_AWARE.ENABLED', False)):
                sample['text_prompt'] = maybe_swap_text_for_flip(sample.get('text_prompt', ''), horizontal=True)
        if random.random() < float(_aug_get(cfg, 'ULTRASOUND_ROTATE_P', 0.50)):
            image, mask = _ultrasound_random_rotate(
                image,
                mask,
                max_deg=float(_aug_get(cfg, 'ULTRASOUND_ROTATE_DEG', 15.0)),
            )

    keep_ar = bool(_pp_get(cfg, 'KEEP_ASPECT_RATIO', False))
    if keep_ar:
        image_np = np.array(image).astype(np.uint8)
        mask_np = np.array(mask).astype(np.uint8)
        image_np, mask_np, resize_meta = resize_image_and_mask(
            image_np,
            mask_np,
            output_size,
            keep_aspect_ratio=True,
            pad_mode=str(_pp_get(cfg, 'PAD_MODE', 'edge')),
            return_meta=True,
        )
        image = Image.fromarray(image_np.astype(np.uint8))
        mask = Image.fromarray(mask_np.astype(np.uint8))
    else:
        pil_size = (int(output_size[1]), int(output_size[0]))
        if image.size != pil_size:
            image = image.resize(pil_size, resample=Image.BICUBIC)
        if mask.size != pil_size:
            mask = mask.resize(pil_size, resample=Image.NEAREST)

    return image, mask, resize_meta, crop_meta


def _finalize_transformed_sample(sample, image, mask, resize_meta, crop_meta, cfg=None):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image.astype(np.uint8))
    if not isinstance(mask, Image.Image):
        mask = Image.fromarray(mask.astype(np.uint8))

    image = F.to_tensor(image)
    image = get_normalize_transform(cfg)(image)
    mask = to_long_tensor(mask)

    sample['image'] = image
    sample['ground_truth_mask'] = mask
    sample['meta_orig_hw'] = torch.as_tensor(resize_meta['orig_hw'], dtype=torch.int32)
    sample['meta_resized_hw'] = torch.as_tensor(resize_meta['resized_hw'], dtype=torch.int32)
    sample['meta_pad_tblr'] = torch.as_tensor(resize_meta['pad_tblr'], dtype=torch.int32)
    sample['meta_keep_ar'] = torch.as_tensor(resize_meta['keep_aspect_ratio'], dtype=torch.int32)
    sample['meta_crop_xywh'] = torch.as_tensor(crop_meta['crop_xywh'], dtype=torch.int32)
    sample['meta_crop_applied'] = torch.as_tensor(crop_meta['crop_applied'], dtype=torch.int32)
    return sample


def _apply_ultrasound_exact_pipeline(sample, output_size, cfg=None, is_train: bool = False):
    image, mask = sample['image'], sample['ground_truth_mask']
    image, mask, resize_meta, crop_meta = _prepare_ultrasound_pair(
        sample,
        image,
        mask,
        output_size,
        cfg=cfg,
        is_train=is_train,
    )
    return _finalize_transformed_sample(sample, image, mask, resize_meta, crop_meta, cfg=cfg)


def enhance_cxr_contrast(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size=(8, 8),
    percentile_clip_range=None,
) -> np.ndarray:
    gray = _ensure_gray_uint8(image)
    if percentile_clip_range is not None:
        low, high = percentile_clip_range
        gray = percentile_clip(gray, float(low), float(high))
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])))
    gray = clahe.apply(gray)
    return np.stack([gray, gray, gray], axis=-1)


def derm_color_constancy(image: np.ndarray, power: float = 6.0, eps: float = 1e-6) -> np.ndarray:
    img = image.astype(np.float32) / 255.0
    img = np.maximum(img, eps)
    illum = np.power(np.mean(np.power(img, power), axis=(0, 1)), 1.0 / power)
    illum = illum / max(np.linalg.norm(illum), eps)
    illum = illum * np.sqrt(3.0)
    img = img / illum.reshape(1, 1, 3)
    img = img / max(np.percentile(img, 99.0), eps)
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def enhance_derm_contrast(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def enhance_eus_contrast(
    image: np.ndarray,
    clip_limit: float = 1.6,
    tile_grid_size=(8, 8),
    use_percentile: bool = True,
    use_clahe: bool = True,
) -> np.ndarray:
    gray = _ensure_gray_uint8(image)
    if use_percentile:
        gray = percentile_clip(gray, 1.0, 99.0)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size))
        gray = clahe.apply(gray)
    return np.stack([gray, gray, gray], axis=-1).astype(np.uint8)


def preprocess_image_by_modality(image: np.ndarray, modality: str, is_train: bool = False, cfg=None) -> np.ndarray:
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.ndim == 3 and image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)

    if modality == 'ultrasound':
        return np.array(_prepare_ultrasound_pil_image(image, cfg=cfg, is_train=is_train), dtype=np.uint8)

    if modality == 'eus':
        use_official = bool(_pp_get(cfg, 'EUS_USE_OFFICIAL', False))
        if use_official:
            return image.astype(np.uint8)

        use_percentile = bool(_pp_get(cfg, 'EUS_PERCENTILE_CLIP', True))
        use_clahe = bool(_pp_get(cfg, 'EUS_CLAHE', False))
        if use_percentile or use_clahe:
            image = enhance_eus_contrast(
                image,
                clip_limit=float(_pp_get(cfg, 'EUS_CLAHE_CLIP_LIMIT', 1.6)),
                tile_grid_size=tuple(int(x) for x in _pp_get(cfg, 'EUS_CLAHE_GRID', [8, 8])),
                use_percentile=use_percentile,
                use_clahe=use_clahe,
            )
        return image.astype(np.uint8)

    if modality == 'mri':
        use_official = bool(_pp_get(cfg, 'MRI_USE_OFFICIAL', _pp_get(cfg, 'MRI_FOLLOW_OFFICIAL_PIPELINE', True)))
        if use_official:
            return image.astype(np.uint8)

        if bool(_pp_get(cfg, 'MRI_PERCENTILE_CLIP', False)):
            gray = _ensure_gray_uint8(image)
            gray = percentile_clip(gray, 1.0, 99.0)
            image = np.stack([gray, gray, gray], axis=-1)
        return image.astype(np.uint8)

    if modality == 'cxr':
        gray = _ensure_gray_uint8(image)
        if bool(_pp_get(cfg, 'CXR_PERCENTILE_CLIP', False)):
            low = float(_pp_get(cfg, 'CXR_CLIP_LOW', 1.0))
            high = float(_pp_get(cfg, 'CXR_CLIP_HIGH', 99.0))
            gray = percentile_clip(gray, low, high)
        image = np.stack([gray, gray, gray], axis=-1)
        do_enhance = bool(_pp_get(cfg, 'CXR_ENHANCE_TRAIN', False)) if is_train else bool(_pp_get(cfg, 'CXR_ENHANCE_EVAL', False))
        if do_enhance:
            image = enhance_cxr_contrast(
                image,
                clip_limit=float(_pp_get(cfg, 'CXR_CLAHE_CLIP_LIMIT', 2.0)),
                tile_grid_size=tuple(int(x) for x in _pp_get(cfg, 'CXR_CLAHE_TILE', [8, 8])),
                percentile_clip_range=None,
            )
        return image.astype(np.uint8)

    if modality == 'endo':
        do_enhance = bool(_pp_get(cfg, 'ENDO_ENHANCE_TRAIN', False)) if is_train else bool(_pp_get(cfg, 'ENDO_ENHANCE_EVAL', False))
        if do_enhance:
            image = enhance_endo_luminance(image)
        return image.astype(np.uint8)

    if modality == 'derm':
        if bool(_pp_get(cfg, 'DERM_COLOR_CONSTANCY', True)):
            image = derm_color_constancy(image, power=float(_pp_get(cfg, 'DERM_COLOR_CONSTANCY_POWER', 6.0)))
        do_enhance = bool(_pp_get(cfg, 'DERM_ENHANCE_TRAIN', False)) if is_train else bool(_pp_get(cfg, 'DERM_ENHANCE_EVAL', False))
        if do_enhance:
            image = enhance_derm_contrast(image)
        return image.astype(np.uint8)

    return image.astype(np.uint8)


def _cv2_border_type(pad_mode: str):
    pad_mode = str(pad_mode).lower()
    if pad_mode == 'reflect':
        return cv2.BORDER_REFLECT_101
    if pad_mode == 'edge':
        return cv2.BORDER_REPLICATE
    return cv2.BORDER_CONSTANT


def resize_image_and_mask(
    image: np.ndarray,
    mask: np.ndarray,
    output_size: Sequence[int],
    keep_aspect_ratio: bool = False,
    pad_mode: str = 'edge',
    return_meta: bool = False,
):
    target_h, target_w = int(output_size[0]), int(output_size[1])
    orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
    meta = {
        'orig_hw': np.array([orig_h, orig_w], dtype=np.int32),
        'resized_hw': np.array([target_h, target_w], dtype=np.int32),
        'pad_tblr': np.array([0, 0, 0, 0], dtype=np.int32),
        'keep_aspect_ratio': np.array([1 if keep_aspect_ratio else 0], dtype=np.int32),
    }

    if not keep_aspect_ratio:
        image = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        if return_meta:
            return image, mask, meta
        return image, mask

    h, w = image.shape[:2]
    if h == 0 or w == 0:
        raise ValueError(f'Invalid image size: {(h, w)}')

    scale = min(target_h / float(h), target_w / float(w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left

    border_type = _cv2_border_type(pad_mode)
    image = cv2.copyMakeBorder(image, pad_top, pad_bottom, pad_left, pad_right, border_type, value=0)
    mask = cv2.copyMakeBorder(mask, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)

    meta['resized_hw'] = np.array([new_h, new_w], dtype=np.int32)
    meta['pad_tblr'] = np.array([pad_top, pad_bottom, pad_left, pad_right], dtype=np.int32)
    if return_meta:
        return image, mask, meta
    return image, mask


def random_resized_crop_pair(image: np.ndarray, mask: np.ndarray, scale=(0.80, 1.0)):
    h, w = image.shape[:2]
    ratio = random.uniform(scale[0], scale[1])
    crop_h = max(1, int(h * ratio))
    crop_w = max(1, int(w * ratio))
    if crop_h >= h or crop_w >= w:
        return image, mask
    top = random.randint(0, h - crop_h)
    left = random.randint(0, w - crop_w)
    image = image[top:top + crop_h, left:left + crop_w]
    mask = mask[top:top + crop_h, left:left + crop_w]
    image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return image, mask


def random_focus_crop_pair(image: np.ndarray, mask: np.ndarray, scale=(0.75, 1.0), min_fg_keep: float = 0.90, tries: int = 10):
    h, w = image.shape[:2]
    fg = np.argwhere(mask > 0)
    if fg.size == 0:
        return random_resized_crop_pair(image, mask, scale=scale)

    ys, xs = fg[:, 0], fg[:, 1]
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    fg_sum = max(1, int(mask.sum()))

    for _ in range(max(1, int(tries))):
        ratio = random.uniform(scale[0], scale[1])
        crop_h = max(int(round(h * ratio)), (y1 - y0 + 1) + 4)
        crop_w = max(int(round(w * ratio)), (x1 - x0 + 1) + 4)
        crop_h = min(crop_h, h)
        crop_w = min(crop_w, w)

        min_top = max(0, y1 - crop_h + 1)
        max_top = min(y0, h - crop_h)
        min_left = max(0, x1 - crop_w + 1)
        max_left = min(x0, w - crop_w)

        top = min_top if max_top < min_top else random.randint(min_top, max_top)
        left = min_left if max_left < min_left else random.randint(min_left, max_left)

        crop_img = image[top:top + crop_h, left:left + crop_w]
        crop_mask = mask[top:top + crop_h, left:left + crop_w]
        if crop_mask.sum() < min_fg_keep * fg_sum:
            continue

        crop_img = cv2.resize(crop_img, (w, h), interpolation=cv2.INTER_LINEAR)
        crop_mask = cv2.resize(crop_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return crop_img, crop_mask

    return image, mask


def rotate_pair(image: np.ndarray, mask: np.ndarray, max_deg: float = 10.0):
    angle = random.uniform(-max_deg, max_deg)
    h, w = image.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
    image = cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return image, mask


def adjust_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    table = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(image, table)


def apply_rect_dropout(image: np.ndarray, max_regions: int = 2, area_ratio=(0.01, 0.05)) -> np.ndarray:
    h, w = image.shape[:2]
    mean_color = tuple(int(x) for x in image.reshape(-1, image.shape[-1]).mean(axis=0))
    num_regions = random.randint(1, max_regions)
    for _ in range(num_regions):
        region_area = random.uniform(area_ratio[0], area_ratio[1]) * h * w
        rect_h = max(4, int(round(np.sqrt(region_area))))
        rect_w = max(4, int(round(region_area / max(rect_h, 1))))
        rect_h = min(rect_h, h)
        rect_w = min(rect_w, w)
        top = random.randint(0, max(0, h - rect_h))
        left = random.randint(0, max(0, w - rect_w))
        image[top:top + rect_h, left:left + rect_w] = mean_color
    return image


def apply_random_endoscopic_viewport(image: np.ndarray, mask: np.ndarray, fov_ratio=(0.84, 0.98), vignette_p: float = 0.5):
    h, w = image.shape[:2]
    cy = 0.5 * h + random.uniform(-0.03, 0.03) * h
    cx = 0.5 * w + random.uniform(-0.03, 0.03) * w
    ry = 0.5 * h * random.uniform(fov_ratio[0], fov_ratio[1])
    rx = 0.5 * w * random.uniform(fov_ratio[0], fov_ratio[1])

    yy, xx = np.ogrid[:h, :w]
    norm = ((yy - cy) / max(ry, 1e-6)) ** 2 + ((xx - cx) / max(rx, 1e-6)) ** 2
    valid = norm <= 1.0

    out = image.copy()
    out[~valid] = 0

    if random.random() < vignette_p:
        falloff = np.clip(1.15 - np.sqrt(np.clip(norm, 0.0, None)), 0.65, 1.0).astype(np.float32)
        out = np.clip(out.astype(np.float32) * falloff[..., None], 0, 255).astype(np.uint8)

    if mask is not None:
        mask = mask.copy()
        mask[~valid] = 0
    return out, mask


def apply_random_derm_frame(image: np.ndarray, mask: np.ndarray, border_ratio=(0.04, 0.18), pad_value=0):
    h, w = image.shape[:2]
    bw = int(round(random.uniform(border_ratio[0], border_ratio[1]) * min(h, w)))
    bw = max(2, min(bw, min(h, w) // 4))
    mode = random.choice(['all', 'tb', 'lr', 'corner'])
    out = image.copy()
    if mode in {'all', 'tb'}:
        out[:bw, :] = pad_value
        out[-bw:, :] = pad_value
    if mode in {'all', 'lr'}:
        out[:, :bw] = pad_value
        out[:, -bw:] = pad_value
    if mode == 'corner':
        out[:bw, :] = pad_value
        out[:, :bw] = pad_value
    return out, mask


def apply_random_derm_zoom_out(
    image: np.ndarray,
    mask: np.ndarray,
    scale=(0.68, 0.92),
    center_jitter: float = 0.10,
    black_pad_p: float = 0.70,
    pad_mode: str = 'edge',
    pad_value: int = 0,
):
    h, w = image.shape[:2]
    s = float(random.uniform(scale[0], scale[1]))
    new_h = max(8, min(h, int(round(h * s))))
    new_w = max(8, min(w, int(round(w * s))))

    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
    small_img = cv2.resize(image, (new_w, new_h), interpolation=interp)
    small_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    if random.random() < black_pad_p:
        canvas = np.full((h, w, image.shape[2]), pad_value, dtype=image.dtype)
    else:
        if str(pad_mode).lower() == 'reflect':
            canvas = np.full((h, w, image.shape[2]), pad_value, dtype=image.dtype)
        else:
            mean_color = small_img.reshape(-1, small_img.shape[-1]).mean(axis=0).astype(image.dtype)
            canvas = np.tile(mean_color.reshape(1, 1, -1), (h, w, 1))

    canvas_mask = np.zeros((h, w), dtype=mask.dtype)

    max_off_y = max(0, h - new_h)
    max_off_x = max(0, w - new_w)
    base_y = max_off_y // 2
    base_x = max_off_x // 2
    jitter_y = int(round(center_jitter * max_off_y))
    jitter_x = int(round(center_jitter * max_off_x))
    top = int(np.clip(base_y + (random.randint(-jitter_y, jitter_y) if jitter_y > 0 else 0), 0, max_off_y))
    left = int(np.clip(base_x + (random.randint(-jitter_x, jitter_x) if jitter_x > 0 else 0), 0, max_off_x))

    canvas[top:top + new_h, left:left + new_w] = small_img
    canvas_mask[top:top + new_h, left:left + new_w] = small_mask
    return canvas, canvas_mask


def apply_random_hair_occlusion(image: np.ndarray, num_hairs=(3, 12), thickness=(1, 3), darkness=(5, 60)):
    h, w = image.shape[:2]
    out = image.copy()
    n = random.randint(int(num_hairs[0]), int(num_hairs[1]))
    for _ in range(n):
        color = int(random.uniform(darkness[0], darkness[1]))
        start = (random.randint(0, w - 1), random.randint(0, h - 1))
        length = random.uniform(0.15, 0.55) * min(h, w)
        angle = random.uniform(0, np.pi)
        dx = int(np.cos(angle) * length)
        dy = int(np.sin(angle) * length)
        ctrl = (
            int(np.clip(start[0] + dx * 0.5 + random.uniform(-0.12, 0.12) * w, 0, w - 1)),
            int(np.clip(start[1] + dy * 0.5 + random.uniform(-0.12, 0.12) * h, 0, h - 1)),
        )
        end = (int(np.clip(start[0] + dx, 0, w - 1)), int(np.clip(start[1] + dy, 0, h - 1)))
        curve = np.array([start, ctrl, end], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [curve], False, (color, color, color), thickness=random.randint(int(thickness[0]), int(thickness[1])), lineType=cv2.LINE_AA)
    return out


def _sample_range(value, default_pair):
    if value is None:
        lo, hi = default_pair
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        lo, hi = float(value[0]), float(value[1])
    else:
        lo = hi = float(value)
    if lo > hi:
        lo, hi = hi, lo
    return random.uniform(float(lo), float(hi))


def apply_random_bias_field(image: np.ndarray, coeff_range=(0.10, 0.35), downsample=(24, 24), eps: float = 1e-6) -> np.ndarray:
    h, w = image.shape[:2]
    dh = max(2, min(h, int(downsample[0])))
    dw = max(2, min(w, int(downsample[1])))
    coeff = _sample_range(coeff_range, (0.10, 0.35))

    coarse = np.random.normal(0.0, 1.0, size=(dh, dw)).astype(np.float32)
    coarse = cv2.GaussianBlur(coarse, (0, 0), sigmaX=max(dw / 6.0, 1.0), sigmaY=max(dh / 6.0, 1.0))
    field = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    field = field - float(field.mean())
    field = field / max(float(field.std()), eps)
    field = np.exp(coeff * field).astype(np.float32)

    img = image.astype(np.float32)
    if img.ndim == 2:
        out = img * field
    else:
        out = img * field[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_random_zoom_out_pair(
    image: np.ndarray,
    mask: np.ndarray,
    scale=(0.80, 0.96),
    center_jitter: float = 0.08,
    pad_mode: str = 'edge',
    pad_value: int = 0,
):
    h, w = image.shape[:2]
    s = float(random.uniform(scale[0], scale[1]))
    new_h = max(8, min(h, int(round(h * s))))
    new_w = max(8, min(w, int(round(w * s))))

    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
    small_img = cv2.resize(image, (new_w, new_h), interpolation=interp)
    small_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    if str(pad_mode).lower() == 'constant':
        canvas = np.full((h, w, image.shape[2]), pad_value, dtype=image.dtype)
    else:
        mean_color = small_img.reshape(-1, small_img.shape[-1]).mean(axis=0).astype(image.dtype)
        canvas = np.tile(mean_color.reshape(1, 1, -1), (h, w, 1))

    canvas_mask = np.zeros((h, w), dtype=mask.dtype)

    max_off_y = max(0, h - new_h)
    max_off_x = max(0, w - new_w)
    base_y = max_off_y // 2
    base_x = max_off_x // 2
    jitter_y = int(round(center_jitter * max_off_y))
    jitter_x = int(round(center_jitter * max_off_x))
    top = int(np.clip(base_y + (random.randint(-jitter_y, jitter_y) if jitter_y > 0 else 0), 0, max_off_y))
    left = int(np.clip(base_x + (random.randint(-jitter_x, jitter_x) if jitter_x > 0 else 0), 0, max_off_x))

    canvas[top:top + new_h, left:left + new_w] = small_img
    canvas_mask[top:top + new_h, left:left + new_w] = small_mask
    return canvas, canvas_mask


def apply_speckle_noise(image: np.ndarray, std: float = 0.06) -> np.ndarray:
    img = image.astype(np.float32) / 255.0
    noise = np.random.normal(0.0, std, size=img.shape).astype(np.float32)
    img = img + img * noise
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def apply_endo_aug(image: np.ndarray, mask: np.ndarray, cfg=None, text: str = ''):
    if random.random() < float(_aug_get(cfg, 'HFLIP_P', 0.5)):
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
        if bool(_cfg_get(cfg, 'TRAIN.PROMPT_AWARE.ENABLED', False)):
            text = maybe_swap_text_for_flip(text, horizontal=True)

    if random.random() < float(_aug_get(cfg, 'ENDO_ROTATE_P', 0.20)):
        image, mask = rotate_pair(image, mask, float(_aug_get(cfg, 'ENDO_ROTATE_DEG', 10.0)))

    focus_p = float(_aug_get(cfg, 'ENDO_FOCUS_CROP_P', 0.35))
    if random.random() < focus_p:
        scale = _aug_get(cfg, 'ENDO_FOCUS_SCALE', [0.75, 1.0])
        image, mask = random_focus_crop_pair(
            image,
            mask,
            scale=(float(scale[0]), float(scale[1])),
            min_fg_keep=float(_aug_get(cfg, 'ENDO_MIN_FG_KEEP', 0.90)),
        )

    if random.random() < float(_aug_get(cfg, 'ENDO_COLOR_P', 0.35)):
        alpha = random.uniform(0.90, 1.10)
        beta = random.uniform(-10.0, 10.0)
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] *= random.uniform(0.92, 1.12)
        hsv[..., 0] += random.uniform(-3.0, 3.0)
        hsv[..., 0] %= 180.0
        hsv[..., 1:] = np.clip(hsv[..., 1:], 0, 255)
        image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if random.random() < float(_aug_get(cfg, 'ENDO_GAMMA_P', 0.20)):
        image = adjust_gamma(image, random.uniform(0.92, 1.08))

    if random.random() < float(_aug_get(cfg, 'ENDO_BLUR_P', 0.10)):
        image = cv2.GaussianBlur(image, (3, 3), 0)

    if random.random() < float(_aug_get(cfg, 'ENDO_NOISE_P', 0.05)):
        noise = np.random.normal(0.0, float(_aug_get(cfg, 'ENDO_NOISE_STD', 3.0)), size=image.shape).astype(np.float32)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if random.random() < float(_aug_get(cfg, 'ENDO_OCCLUSION_P', 0.12)):
        image = apply_rect_dropout(
            image,
            max_regions=int(_aug_get(cfg, 'ENDO_OCCLUSION_REGIONS', 2)),
            area_ratio=tuple(float(x) for x in _aug_get(cfg, 'ENDO_OCCLUSION_AREA', [0.01, 0.05])),
        )

    if random.random() < float(_aug_get(cfg, 'ENDO_VIEWPORT_P', 0.20)):
        image, mask = apply_random_endoscopic_viewport(
            image,
            mask,
            fov_ratio=tuple(float(x) for x in _aug_get(cfg, 'ENDO_VIEWPORT_RATIO', [0.84, 0.98])),
            vignette_p=float(_aug_get(cfg, 'ENDO_VIEWPORT_VIGNETTE_P', 0.50)),
        )

    return image, mask, text


def apply_derm_aug(image: np.ndarray, mask: np.ndarray, cfg=None, text: str = ''):
    if random.random() < float(_aug_get(cfg, 'HFLIP_P', 0.5)):
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
        if bool(_cfg_get(cfg, 'TRAIN.PROMPT_AWARE.ENABLED', False)):
            text = maybe_swap_text_for_flip(text, horizontal=True)
    if random.random() < float(_aug_get(cfg, 'VFLIP_P', 0.25)):
        image = cv2.flip(image, 0)
        mask = cv2.flip(mask, 0)
        if bool(_cfg_get(cfg, 'TRAIN.PROMPT_AWARE.ENABLED', False)):
            text = maybe_swap_text_for_flip(text, vertical=True)

    if random.random() < float(_aug_get(cfg, 'DERM_ROTATE_P', 0.35)):
        image, mask = rotate_pair(image, mask, float(_aug_get(cfg, 'DERM_ROTATE_DEG', 25.0)))

    focus_p = float(_aug_get(cfg, 'DERM_FOCUS_CROP_P', 0.35))
    if random.random() < focus_p:
        scale = _aug_get(cfg, 'DERM_FOCUS_SCALE', [0.72, 1.0])
        image, mask = random_focus_crop_pair(
            image,
            mask,
            scale=(float(scale[0]), float(scale[1])),
            min_fg_keep=float(_aug_get(cfg, 'DERM_MIN_FG_KEEP', 0.92)),
        )

    if random.random() < float(_aug_get(cfg, 'DERM_COLOR_P', 0.35)):
        alpha = random.uniform(0.92, 1.10)
        beta = random.uniform(-8.0, 8.0)
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] *= random.uniform(0.92, 1.15)
        hsv[..., 0] += random.uniform(-4.0, 4.0)
        hsv[..., 0] %= 180.0
        hsv[..., 1:] = np.clip(hsv[..., 1:], 0, 255)
        image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if random.random() < float(_aug_get(cfg, 'DERM_GAMMA_P', 0.20)):
        image = adjust_gamma(image, random.uniform(0.90, 1.12))

    if random.random() < float(_aug_get(cfg, 'DERM_BLUR_P', 0.08)):
        image = cv2.GaussianBlur(image, (3, 3), 0)

    if random.random() < float(_aug_get(cfg, 'DERM_NOISE_P', 0.04)):
        noise = np.random.normal(0.0, float(_aug_get(cfg, 'DERM_NOISE_STD', 2.0)), size=image.shape).astype(np.float32)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if random.random() < float(_aug_get(cfg, 'DERM_HAIR_P', 0.20)):
        image = apply_random_hair_occlusion(
            image,
            num_hairs=tuple(int(x) for x in _aug_get(cfg, 'DERM_HAIR_COUNT', [3, 10])),
            thickness=tuple(int(x) for x in _aug_get(cfg, 'DERM_HAIR_THICKNESS', [1, 3])),
            darkness=tuple(float(x) for x in _aug_get(cfg, 'DERM_HAIR_DARKNESS', [5, 55])),
        )

    if random.random() < float(_aug_get(cfg, 'DERM_FRAME_P', 0.12)):
        image, mask = apply_random_derm_frame(
            image,
            mask,
            border_ratio=tuple(float(x) for x in _aug_get(cfg, 'DERM_FRAME_RATIO', [0.04, 0.18])),
            pad_value=int(_aug_get(cfg, 'DERM_FRAME_VALUE', 0)),
        )

    if random.random() < float(_aug_get(cfg, 'DERM_ZOOM_OUT_P', 0.0)):
        image, mask = apply_random_derm_zoom_out(
            image,
            mask,
            scale=tuple(float(x) for x in _aug_get(cfg, 'DERM_ZOOM_OUT_SCALE', [0.68, 0.92])),
            center_jitter=float(_aug_get(cfg, 'DERM_ZOOM_OUT_CENTER_JITTER', 0.10)),
            black_pad_p=float(_aug_get(cfg, 'DERM_ZOOM_OUT_BLACK_PAD_P', 0.70)),
            pad_mode=str(_aug_get(cfg, 'DERM_ZOOM_OUT_PAD_MODE', 'edge')),
            pad_value=int(_aug_get(cfg, 'DERM_FRAME_VALUE', 0)),
        )

    return image, mask, text


def apply_cxr_aug(image: np.ndarray, mask: np.ndarray, cfg=None, text: str = ''):
    if random.random() < float(_aug_get(cfg, 'CXR_ROTATE_P', 0.35)):
        image, mask = rotate_pair(image, mask, float(_aug_get(cfg, 'CXR_ROTATE_DEG', 7.0)))

    if random.random() < float(_aug_get(cfg, 'CXR_ZOOM_OUT_P', 0.12)):
        image, mask = apply_random_zoom_out_pair(
            image,
            mask,
            scale=tuple(float(x) for x in _aug_get(cfg, 'CXR_ZOOM_OUT_SCALE', [0.90, 0.98])),
            center_jitter=float(_aug_get(cfg, 'CXR_ZOOM_OUT_CENTER_JITTER', 0.04)),
            pad_mode=str(_pp_get(cfg, 'PAD_MODE', 'edge')),
            pad_value=int(_aug_get(cfg, 'CXR_ZOOM_OUT_PAD_VALUE', 0)),
        )

    if random.random() < float(_aug_get(cfg, 'CXR_CONTRAST_P', 0.35)):
        alpha = _sample_range(_aug_get(cfg, 'CXR_CONTRAST_RANGE', [0.92, 1.10]), (0.92, 1.10))
        beta = _sample_range(_aug_get(cfg, 'CXR_BRIGHTNESS_RANGE', [-8.0, 8.0]), (-8.0, 8.0))
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if random.random() < float(_aug_get(cfg, 'CXR_GAMMA_P', 0.20)):
        gamma = _sample_range(_aug_get(cfg, 'CXR_GAMMA_RANGE', [0.92, 1.08]), (0.92, 1.08))
        image = adjust_gamma(image, gamma)

    if random.random() < float(_aug_get(cfg, 'CXR_CLAHE_P', 0.0)):
        image = enhance_cxr_contrast(
            image,
            clip_limit=float(_aug_get(cfg, 'CXR_CLAHE_CLIP_LIMIT', 1.8)),
            tile_grid_size=tuple(int(x) for x in _aug_get(cfg, 'CXR_CLAHE_TILE', [8, 8])),
            percentile_clip_range=None,
        )

    if random.random() < float(_aug_get(cfg, 'CXR_NOISE_P', 0.08)):
        noise_std = float(_aug_get(cfg, 'CXR_NOISE_STD', 2.0))
        noise = np.random.normal(0.0, noise_std, size=image.shape).astype(np.float32)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if random.random() < float(_aug_get(cfg, 'CXR_BLUR_P', 0.06)):
        image = cv2.GaussianBlur(image, (3, 3), 0)

    return image, mask, text


def apply_eus_aug(image: np.ndarray, mask: np.ndarray, cfg=None, text: str = ''):
    if random.random() < float(_aug_get(cfg, 'EUS_HFLIP_P', 0.0)):
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
        if bool(_cfg_get(cfg, 'TRAIN.PROMPT_AWARE.ENABLED', False)):
            text = maybe_swap_text_for_flip(text, horizontal=True)
    if random.random() < float(_aug_get(cfg, 'EUS_VFLIP_P', 0.0)):
        image = cv2.flip(image, 0)
        mask = cv2.flip(mask, 0)
        if bool(_cfg_get(cfg, 'TRAIN.PROMPT_AWARE.ENABLED', False)):
            text = maybe_swap_text_for_flip(text, vertical=True)

    if random.random() < float(_aug_get(cfg, 'EUS_ROTATE_P', 0.30)):
        image, mask = rotate_pair(image, mask, float(_aug_get(cfg, 'EUS_ROTATE_DEG', 8.0)))

    focus_p = float(_aug_get(cfg, 'EUS_FOCUS_CROP_P', 0.30))
    if random.random() < focus_p:
        scale = _aug_get(cfg, 'EUS_FOCUS_SCALE', [0.82, 1.0])
        image, mask = random_focus_crop_pair(
            image,
            mask,
            scale=(float(scale[0]), float(scale[1])),
            min_fg_keep=float(_aug_get(cfg, 'EUS_MIN_FG_KEEP', 0.88)),
        )

    if random.random() < float(_aug_get(cfg, 'EUS_INTENSITY_P', 0.35)):
        alpha = random.uniform(float(_aug_get(cfg, 'EUS_ALPHA_MIN', 0.92)), float(_aug_get(cfg, 'EUS_ALPHA_MAX', 1.10)))
        beta = random.uniform(float(_aug_get(cfg, 'EUS_BETA_MIN', -8.0)), float(_aug_get(cfg, 'EUS_BETA_MAX', 8.0)))
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if random.random() < float(_aug_get(cfg, 'EUS_GAMMA_P', 0.20)):
        image = adjust_gamma(image, random.uniform(float(_aug_get(cfg, 'EUS_GAMMA_MIN', 0.92)), float(_aug_get(cfg, 'EUS_GAMMA_MAX', 1.10))))

    if random.random() < float(_aug_get(cfg, 'EUS_CLAHE_P', 0.20)):
        image = enhance_eus_contrast(
            image,
            clip_limit=float(_aug_get(cfg, 'EUS_CLAHE_CLIP_LIMIT', 1.6)),
            tile_grid_size=tuple(int(x) for x in _aug_get(cfg, 'EUS_CLAHE_GRID', [8, 8])),
            use_percentile=bool(_aug_get(cfg, 'EUS_CLAHE_USE_PERCENTILE', False)),
            use_clahe=True,
        )

    if random.random() < float(_aug_get(cfg, 'EUS_SPECKLE_P', 0.12)):
        image = apply_speckle_noise(image, float(_aug_get(cfg, 'EUS_SPECKLE_STD', 0.06)))

    if random.random() < float(_aug_get(cfg, 'EUS_BLUR_P', 0.08)):
        image = cv2.GaussianBlur(image, (3, 3), 0)

    return image, mask, text


def apply_mri_aug(image: np.ndarray, mask: np.ndarray, cfg=None, text: str = ''):
    if random.random() < float(_aug_get(cfg, 'MRI_HFLIP_P', 0.0)):
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
        if bool(_cfg_get(cfg, 'TRAIN.PROMPT_AWARE.ENABLED', False)):
            text = maybe_swap_text_for_flip(text, horizontal=True)

    if random.random() < float(_aug_get(cfg, 'MRI_ROTATE_P', 0.5)):
        image, mask = rotate_pair(image, mask, float(_aug_get(cfg, 'MRI_ROTATE_DEG', 20.0)))

    focus_p = float(_aug_get(cfg, 'MRI_FOCUS_CROP_P', 0.0))
    if random.random() < focus_p:
        scale = _aug_get(cfg, 'MRI_FOCUS_SCALE', [0.78, 1.0])
        min_fg_keep = float(_aug_get(cfg, 'MRI_MIN_FG_KEEP', 0.88))
        if mask.sum() > 0:
            image, mask = random_focus_crop_pair(
                image,
                mask,
                scale=(float(scale[0]), float(scale[1])),
                min_fg_keep=min_fg_keep,
            )
        else:
            image, mask = random_resized_crop_pair(
                image,
                mask,
                scale=(float(scale[0]), float(scale[1])),
            )

    if random.random() < float(_aug_get(cfg, 'MRI_ZOOM_OUT_P', 0.0)):
        image, mask = apply_random_zoom_out_pair(
            image,
            mask,
            scale=tuple(float(x) for x in _aug_get(cfg, 'MRI_ZOOM_OUT_SCALE', [0.82, 0.96])),
            center_jitter=float(_aug_get(cfg, 'MRI_ZOOM_OUT_CENTER_JITTER', 0.08)),
            pad_mode=str(_pp_get(cfg, 'PAD_MODE', 'edge')),
            pad_value=int(_aug_get(cfg, 'MRI_ZOOM_OUT_PAD_VALUE', 0)),
        )

    if random.random() < float(_aug_get(cfg, 'MRI_CONTRAST_P', 0.0)):
        alpha = _sample_range(_aug_get(cfg, 'MRI_CONTRAST_RANGE', [0.90, 1.12]), (0.90, 1.12))
        beta = _sample_range(_aug_get(cfg, 'MRI_BRIGHTNESS_RANGE', [-10.0, 10.0]), (-10.0, 10.0))
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if random.random() < float(_aug_get(cfg, 'MRI_GAMMA_P', 0.0)):
        gamma = _sample_range(_aug_get(cfg, 'MRI_GAMMA_RANGE', [0.88, 1.14]), (0.88, 1.14))
        image = adjust_gamma(image, gamma)

    if random.random() < float(_aug_get(cfg, 'MRI_BIAS_FIELD_P', 0.0)):
        image = apply_random_bias_field(
            image,
            coeff_range=tuple(float(x) for x in _aug_get(cfg, 'MRI_BIAS_FIELD_COEFF', [0.10, 0.35])),
            downsample=tuple(int(x) for x in _aug_get(cfg, 'MRI_BIAS_FIELD_DOWNSAMPLE', [24, 24])),
        )

    if random.random() < float(_aug_get(cfg, 'MRI_NOISE_P', 0.0)):
        noise_std = float(_aug_get(cfg, 'MRI_NOISE_STD', 3.0))
        noise = np.random.normal(0.0, noise_std, size=image.shape).astype(np.float32)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if random.random() < float(_aug_get(cfg, 'MRI_BLUR_P', 0.0)):
        image = cv2.GaussianBlur(image, (3, 3), 0)

    return image, mask, text


def apply_default_aug(image: np.ndarray, mask: np.ndarray, cfg=None, text: str = ''):
    if random.random() < float(_aug_get(cfg, 'HFLIP_P', 0.5)):
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
        if bool(_cfg_get(cfg, 'TRAIN.PROMPT_AWARE.ENABLED', False)):
            text = maybe_swap_text_for_flip(text, horizontal=True)
    if random.random() < float(_aug_get(cfg, 'DEFAULT_ROTATE_P', 0.25)):
        image, mask = rotate_pair(image, mask, float(_aug_get(cfg, 'DEFAULT_ROTATE_DEG', 15.0)))
    return image, mask, text


class ValGenerator(object):
    def __init__(self, output_size, cfg=None, task_name: Optional[str] = None):
        self.output_size = output_size
        self.cfg = cfg
        self.task_name = task_name

    def __call__(self, sample):
        image, mask = sample['image'], sample['ground_truth_mask']
        task_name = sample.get('dataset_name', self.task_name)
        modality = infer_modality(task_name, self.cfg)

        if mask.ndim == 3:
            mask = mask[..., 0]

        if modality == 'ultrasound':
            image, mask, resize_meta, crop_meta = _prepare_ultrasound_pair(
                sample,
                image,
                mask,
                self.output_size,
                cfg=self.cfg,
                is_train=False,
            )
        else:
            crop_meta = {
                'crop_xywh': np.array([0, 0, int(image.shape[1]), int(image.shape[0])], dtype=np.int32),
                'crop_applied': np.array([0], dtype=np.int32),
            }
            if modality == 'endo' and bool(_pp_get(self.cfg, 'ENDO_CROP_VALID_FOV', False)):
                image, mask, crop_meta = crop_valid_fov(
                    image,
                    mask,
                    gray_thr=int(_pp_get(self.cfg, 'ENDO_CROP_GRAY_THR', 8)),
                    min_keep_ratio=float(_pp_get(self.cfg, 'ENDO_CROP_MIN_KEEP_RATIO', 0.55)),
                    return_meta=True,
                )
            if modality == 'derm' and bool(_pp_get(self.cfg, 'DERM_CROP_DARK_FRAME', False)):
                image, mask, crop_meta = crop_dark_frame(
                    image,
                    mask,
                    gray_thr=int(_pp_get(self.cfg, 'DERM_CROP_GRAY_THR', 12)),
                    min_keep_ratio=float(_pp_get(self.cfg, 'DERM_CROP_MIN_KEEP_RATIO', 0.60)),
                    return_meta=True,
                )
            if modality == 'mri' and bool(_pp_get(self.cfg, 'MRI_CROP_FOREGROUND', False)):
                image, mask, crop_meta = crop_valid_fov(
                    image,
                    mask,
                    gray_thr=int(_pp_get(self.cfg, 'MRI_CROP_GRAY_THR', 4)),
                    min_keep_ratio=float(_pp_get(self.cfg, 'MRI_CROP_MIN_KEEP_RATIO', 0.70)),
                    return_meta=True,
                )
            if modality == 'eus' and (not bool(_pp_get(self.cfg, 'EUS_USE_OFFICIAL', False))) and bool(_pp_get(self.cfg, 'EUS_CROP_DARK_FRAME', False)):
                image, mask, crop_meta = crop_dark_frame(
                    image,
                    mask,
                    gray_thr=int(_pp_get(self.cfg, 'EUS_CROP_GRAY_THR', 10)),
                    min_keep_ratio=float(_pp_get(self.cfg, 'EUS_CROP_MIN_KEEP_RATIO', 0.72)),
                    return_meta=True,
                )

            image = preprocess_image_by_modality(image, modality, is_train=False, cfg=self.cfg)
            image, mask, resize_meta = resize_image_and_mask(
                image,
                mask,
                self.output_size,
                keep_aspect_ratio=bool(_pp_get(self.cfg, 'KEEP_ASPECT_RATIO', modality in {'endo', 'derm'})),
                pad_mode=str(_pp_get(self.cfg, 'PAD_MODE', 'edge')),
                return_meta=True,
            )

        return _finalize_transformed_sample(sample, image, mask, resize_meta, crop_meta, cfg=self.cfg)


class RandomGenerator(object):
    def __init__(self, output_size, cfg=None, task_name: Optional[str] = None):
        self.output_size = output_size
        self.cfg = cfg
        self.task_name = task_name

    def __call__(self, sample):
        image, mask = sample['image'], sample['ground_truth_mask']
        task_name = sample.get('dataset_name', self.task_name)
        modality = infer_modality(task_name, self.cfg)

        if mask.ndim == 3:
            mask = mask[..., 0]

        if modality == 'ultrasound':
            image, mask, resize_meta, crop_meta = _prepare_ultrasound_pair(
                sample,
                image,
                mask,
                self.output_size,
                cfg=self.cfg,
                is_train=True,
            )
        else:
            crop_meta = {
                'crop_xywh': np.array([0, 0, int(image.shape[1]), int(image.shape[0])], dtype=np.int32),
                'crop_applied': np.array([0], dtype=np.int32),
            }
            if modality == 'endo' and bool(_pp_get(self.cfg, 'ENDO_CROP_VALID_FOV', False)):
                image, mask, crop_meta = crop_valid_fov(
                    image,
                    mask,
                    gray_thr=int(_pp_get(self.cfg, 'ENDO_CROP_GRAY_THR', 8)),
                    min_keep_ratio=float(_pp_get(self.cfg, 'ENDO_CROP_MIN_KEEP_RATIO', 0.55)),
                    return_meta=True,
                )
            if modality == 'derm' and bool(_pp_get(self.cfg, 'DERM_CROP_DARK_FRAME', False)):
                image, mask, crop_meta = crop_dark_frame(
                    image,
                    mask,
                    gray_thr=int(_pp_get(self.cfg, 'DERM_CROP_GRAY_THR', 12)),
                    min_keep_ratio=float(_pp_get(self.cfg, 'DERM_CROP_MIN_KEEP_RATIO', 0.60)),
                    return_meta=True,
                )
            if modality == 'mri' and bool(_pp_get(self.cfg, 'MRI_CROP_FOREGROUND', False)):
                image, mask, crop_meta = crop_valid_fov(
                    image,
                    mask,
                    gray_thr=int(_pp_get(self.cfg, 'MRI_CROP_GRAY_THR', 4)),
                    min_keep_ratio=float(_pp_get(self.cfg, 'MRI_CROP_MIN_KEEP_RATIO', 0.70)),
                    return_meta=True,
                )
            if modality == 'eus' and (not bool(_pp_get(self.cfg, 'EUS_USE_OFFICIAL', False))) and bool(_pp_get(self.cfg, 'EUS_CROP_DARK_FRAME', False)):
                image, mask, crop_meta = crop_dark_frame(
                    image,
                    mask,
                    gray_thr=int(_pp_get(self.cfg, 'EUS_CROP_GRAY_THR', 10)),
                    min_keep_ratio=float(_pp_get(self.cfg, 'EUS_CROP_MIN_KEEP_RATIO', 0.72)),
                    return_meta=True,
                )

            image = preprocess_image_by_modality(image, modality, is_train=True, cfg=self.cfg)

            eus_use_official = modality == 'eus' and bool(_pp_get(self.cfg, 'EUS_USE_OFFICIAL', False))
            if modality == 'mri' and bool(_pp_get(self.cfg, 'MRI_USE_OFFICIAL', _pp_get(self.cfg, 'MRI_FOLLOW_OFFICIAL_PIPELINE', True))):
                image, mask, sample['text_prompt'] = apply_mri_aug(image, mask, cfg=self.cfg, text=sample.get('text_prompt', ''))
                image, mask, resize_meta = resize_image_and_mask(
                    image,
                    mask,
                    self.output_size,
                    keep_aspect_ratio=bool(_pp_get(self.cfg, 'KEEP_ASPECT_RATIO', False)),
                    pad_mode=str(_pp_get(self.cfg, 'PAD_MODE', 'edge')),
                    return_meta=True,
                )
            elif eus_use_official:
                if random.random() > 0.5:
                    image, mask = rotate_pair(image, mask, float(_aug_get(self.cfg, 'EUS_OFFICIAL_ROTATE_DEG', 20.0)))
                image, mask, resize_meta = resize_image_and_mask(
                    image,
                    mask,
                    self.output_size,
                    keep_aspect_ratio=bool(_pp_get(self.cfg, 'KEEP_ASPECT_RATIO', False)),
                    pad_mode=str(_pp_get(self.cfg, 'PAD_MODE', 'edge')),
                    return_meta=True,
                )
            else:
                image, mask, resize_meta = resize_image_and_mask(
                    image,
                    mask,
                    self.output_size,
                    keep_aspect_ratio=bool(_pp_get(self.cfg, 'KEEP_ASPECT_RATIO', modality in {'endo', 'derm'})),
                    pad_mode=str(_pp_get(self.cfg, 'PAD_MODE', 'edge')),
                    return_meta=True,
                )

                if modality == 'endo':
                    image, mask, sample['text_prompt'] = apply_endo_aug(image, mask, cfg=self.cfg, text=sample.get('text_prompt', ''))
                elif modality == 'derm':
                    image, mask, sample['text_prompt'] = apply_derm_aug(image, mask, cfg=self.cfg, text=sample.get('text_prompt', ''))
                elif modality == 'eus':
                    image, mask, sample['text_prompt'] = apply_eus_aug(image, mask, cfg=self.cfg, text=sample.get('text_prompt', ''))
                elif modality == 'cxr':
                    image, mask, sample['text_prompt'] = apply_cxr_aug(image, mask, cfg=self.cfg, text=sample.get('text_prompt', ''))
                else:
                    image, mask, sample['text_prompt'] = apply_default_aug(image, mask, cfg=self.cfg, text=sample.get('text_prompt', ''))

        return _finalize_transformed_sample(sample, image, mask, resize_meta, crop_meta, cfg=self.cfg)


class DatasetSegmentation(Dataset):
    def __init__(
        self,
        dataset_path: str,
        task_name: str,
        row_text: list,
        joint_transform: Callable = None,
        one_hot_mask: int = False,
        image_size: int = 224,
        cfg=None,
    ) -> None:
        self.dataset_path = dataset_path
        self.image_size = image_size
        self.input_path = os.path.join(dataset_path, 'img')
        self.output_path = os.path.join(dataset_path, 'label')
        self.one_hot_mask = one_hot_mask
        self.task_name = task_name
        self.cfg = cfg
        self.data_pairs = self._build_pairs(row_text)
        self.data_pairs = sorted(self.data_pairs, key=lambda x: x[0])

        modality = infer_modality(task_name, cfg)
        if modality == 'mri' and self._is_train_split():
            self.data_pairs = self._filter_mri_empty_pairs(self.data_pairs)
            self.data_pairs = self._rebalance_mri_positive_pairs(self.data_pairs)
        if modality == 'eus' and self._is_train_split() and (not bool(_pp_get(cfg, 'EUS_USE_OFFICIAL', False))):
            self.data_pairs = self._rebalance_eus_pairs(self.data_pairs)
        if modality == 'ultrasound' and self._is_train_split():
            self.data_pairs = self._rebalance_ultrasound_pairs(self.data_pairs)

        self.joint_transform = joint_transform if joint_transform is not None else (lambda x: x)

    def _build_pairs(self, row_text):
        pairs = []
        for row in row_text:
            image_name = row.get('Image') or row.get('image')
            text = row.get('Description') or row.get('description') or ''
            mask_name = row.get('Ground Truth') or row.get('Mask') or row.get('mask') or image_name
            if image_name is None:
                continue
            pairs.append((image_name, mask_name, text))
        return pairs

    def _is_train_split(self) -> bool:
        split_name = os.path.basename(os.path.normpath(self.dataset_path)).lower()
        return split_name.startswith('train_folder')

    def _filter_mri_empty_pairs(self, pairs):
        keep_prob = float(_cfg_get(self.cfg, 'TRAIN.MRI_EMPTY_KEEP_PROB', 1.0))
        if keep_prob >= 0.999:
            return pairs

        filtered = []
        threshold = int(_cfg_get(self.cfg, 'DATASET.MASK_THRESHOLD', 127))
        for image_name, mask_name, text in pairs:
            try:
                mask_path, _ = self._resolve_mask_path(mask_name, image_name)
                mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
                if mask is None:
                    continue
                mask = binarize_mask(mask, threshold=threshold)
                if mask.sum() == 0:
                    if random.random() < keep_prob:
                        filtered.append((image_name, mask_name, text))
                else:
                    filtered.append((image_name, mask_name, text))
            except FileNotFoundError:
                continue

        return filtered if len(filtered) > 0 else pairs

    def _rebalance_mri_positive_pairs(self, pairs):
        repeat = int(_cfg_get(self.cfg, 'TRAIN.MRI_POSITIVE_REPEAT', 1))
        if repeat <= 1:
            return pairs

        threshold = int(_cfg_get(self.cfg, 'DATASET.MASK_THRESHOLD', 127))
        balanced = []
        for image_name, mask_name, text in pairs:
            is_positive = False
            try:
                mask_path, _ = self._resolve_mask_path(mask_name, image_name)
                mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
                if mask is not None:
                    mask = binarize_mask(mask, threshold=threshold)
                    is_positive = bool(mask.sum() > 0)
            except FileNotFoundError:
                is_positive = False

            copies = repeat if is_positive else 1
            for _ in range(max(1, copies)):
                balanced.append((image_name, mask_name, text))

        return balanced

    def _rebalance_ultrasound_pairs(self, pairs):
        empty_keep_prob = float(_cfg_get(self.cfg, 'TRAIN.ULTRASOUND_EMPTY_KEEP_PROB', 1.0))
        positive_repeat = int(_cfg_get(self.cfg, 'TRAIN.ULTRASOUND_POSITIVE_REPEAT', 1))
        small_repeat = int(_cfg_get(self.cfg, 'TRAIN.ULTRASOUND_SMALL_REPEAT', 1))
        small_area_thr = float(_cfg_get(self.cfg, 'TRAIN.ULTRASOUND_SMALL_AREA_THR', 0.05))

        if empty_keep_prob >= 0.999 and positive_repeat <= 1 and small_repeat <= 1:
            return pairs

        threshold = int(_cfg_get(self.cfg, 'DATASET.MASK_THRESHOLD', 127))
        balanced = []
        for image_name, mask_name, text in pairs:
            copies = 1
            keep = True
            try:
                mask_path, _ = self._resolve_mask_path(mask_name, image_name)
                mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
                if mask is None:
                    continue
                mask = binarize_mask(mask, threshold=threshold)
                area = float(mask.mean())
                if area <= 0.0:
                    keep = random.random() < empty_keep_prob
                else:
                    copies = max(copies, positive_repeat)
                    if area <= small_area_thr:
                        copies = max(copies, small_repeat)
            except FileNotFoundError:
                keep = False

            if not keep:
                continue
            for _ in range(max(1, copies)):
                balanced.append((image_name, mask_name, text))

        return balanced if len(balanced) > 0 else pairs


    def _rebalance_eus_pairs(self, pairs):
        empty_keep_prob = float(_cfg_get(self.cfg, 'TRAIN.EUS_EMPTY_KEEP_PROB', 1.0))
        positive_repeat = int(_cfg_get(self.cfg, 'TRAIN.EUS_POSITIVE_REPEAT', 1))
        if empty_keep_prob >= 0.999 and positive_repeat <= 1:
            return pairs

        threshold = int(_cfg_get(self.cfg, 'DATASET.MASK_THRESHOLD', 127))
        filtered = []
        positives = []
        for image_name, mask_name, text in pairs:
            is_positive = None
            stem = str(image_name).upper()
            if stem.startswith('C'):
                is_positive = True
            elif stem.startswith('H'):
                is_positive = False

            if is_positive is None:
                try:
                    mask_path, _ = self._resolve_mask_path(mask_name, image_name)
                    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
                    if mask is None:
                        continue
                    is_positive = bool(binarize_mask(mask, threshold=threshold).sum() > 0)
                except FileNotFoundError:
                    continue

            item = (image_name, mask_name, text)
            if is_positive:
                positives.append(item)
                filtered.append(item)
            else:
                if random.random() < empty_keep_prob:
                    filtered.append(item)

        if positive_repeat > 1 and positives:
            for _ in range(positive_repeat - 1):
                filtered.extend(positives)

        return filtered if len(filtered) > 0 else pairs

    def _resolve_mask_path(self, mask_filename: str, image_filename: str):
        candidates = []
        if mask_filename:
            candidates.append(mask_filename)
        stem, ext = os.path.splitext(image_filename)
        candidates.extend([
            image_filename,
            f'{stem}_Segmentation{ext or ".png"}',
            f'{stem}_mask{ext or ".png"}',
            f'{stem}.png',
        ])

        seen = set()
        for cand in candidates:
            if not cand or cand in seen:
                continue
            seen.add(cand)
            path = os.path.join(self.output_path, cand)
            if os.path.exists(path):
                return path, cand

        prefix = os.path.splitext(mask_filename or image_filename)[0]
        for fname in sorted(os.listdir(self.output_path)):
            if os.path.splitext(fname)[0] == prefix or fname.startswith(prefix):
                return os.path.join(self.output_path, fname), fname

        raise FileNotFoundError(os.path.join(self.output_path, mask_filename or image_filename))

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, idx):
        image_filename, mask_filename, text = self.data_pairs[idx]
        image_path = os.path.join(self.input_path, image_filename)
        mask_path, resolved_mask_name = self._resolve_mask_path(mask_filename, image_filename)

        modality = infer_modality(self.task_name, self.cfg)
        if modality == 'mri' and bool(_pp_get(self.cfg, 'MRI_USE_COLOR_IO', True)):
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        else:
            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(image_path)
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(mask_path)

        threshold = int(_cfg_get(self.cfg, 'DATASET.MASK_THRESHOLD', 127))
        mask = binarize_mask(mask, threshold=threshold)
        image, mask = correct_dims(image, mask)

        inputs = {
            'image': image,
            'ground_truth_mask': mask,
            'image_name': image_filename,
            'mask_name': resolved_mask_name,
            'text_prompt': text,
            'dataset_name': self.task_name,
            'modality_name': modality,
            'has_direction_words': torch.tensor(int(has_direction_words(text)), dtype=torch.int64),
        }
        inputs = self.joint_transform(inputs)

        if self.one_hot_mask:
            m = inputs['ground_truth_mask']
            if isinstance(m, np.ndarray):
                m = torch.from_numpy(m)
            if m.ndim == 2:
                m = m.unsqueeze(0)
            inputs['ground_truth_mask'] = torch.zeros(
                (self.one_hot_mask, m.shape[-2], m.shape[-1]),
                dtype=torch.float32,
            ).scatter_(0, m.long(), 1)

        return inputs
