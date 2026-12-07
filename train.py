import argparse
import logging
import os
import random
from statistics import mean

import monai
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.modules.loss import BCEWithLogitsLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from datasets.dataloader import DatasetSegmentation, RandomGenerator, ValGenerator
from trainers import *
from utils.main_utils import load_cfg_from_cfg_file, read_text


def _cfg_get(cfg, path, default=None):
    cur = cfg
    for key in path.split("."):
        if cur is None:
            return default
        if hasattr(cur, key):
            cur = getattr(cur, key)
        elif isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return default
    return cur


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", required=True, type=str, help="Path to config file")
    parser.add_argument("--resume", action="store_true", help="Whether to resume training")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for reproducibility.")
    parser.add_argument("--data_percentage", type=int, default=100, help="Percentage of data to use.")
    parser.add_argument("--output-dir", type=str, default="", help="output directory")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER, help="modify config options using the command-line")
    args = parser.parse_args()
    cfg = load_cfg_from_cfg_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.update({k: v for k, v in vars(args).items()})
    return cfg


def logger_config(log_path):
    logger = logging.getLogger()
    logger.handlers = []
    logger.setLevel(level=logging.INFO)
    handler = logging.FileHandler(log_path, encoding="UTF-8")
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(message)s")
    handler.setFormatter(formatter)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.addHandler(console)
    return logger


def _single_loss(logits, masks, ce_loss, dice_loss, cfg):
    loss_ce = ce_loss(logits, masks.float())
    loss_dice = dice_loss(logits, masks)
    return cfg.TRAIN.DICE_WEIGHT * loss_dice + cfg.TRAIN.CE_WEIGHT * loss_ce


def calc_loss(logits, masks, ce_loss, dice_loss, cfg, aux_logits=None, sample_weights=None):
    if sample_weights is None and not bool(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.ENABLED", False)):
        loss = _single_loss(logits, masks, ce_loss, dice_loss, cfg)
    else:
        per_sample = _single_loss_vector(logits, masks, cfg)
        if sample_weights is not None:
            per_sample = per_sample * sample_weights
            loss = per_sample.sum() / sample_weights.sum().clamp_min(1e-6)
        else:
            loss = per_sample.mean()

    aux_weight = float(getattr(cfg.TRAIN, "AUX_WEIGHT", 0.0))
    if aux_weight > 0 and aux_logits:
        aux_weights = list(getattr(cfg.TRAIN, "AUX_WEIGHTS", [0.5, 0.3, 0.2]))
        aux_total = 0.0
        for i, aux_logit in enumerate(aux_logits):
            w = aux_weights[i] if i < len(aux_weights) else aux_weights[-1]
            resized_mask = F.interpolate(masks.unsqueeze(1).float(), size=aux_logit.shape[-2:], mode="nearest").squeeze(1)
            if sample_weights is not None or bool(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.ENABLED", False)):
                aux_ps = _single_loss_vector(aux_logit, resized_mask, cfg)
                if sample_weights is not None:
                    aux_ps = aux_ps * sample_weights
                    aux_term = aux_ps.sum() / sample_weights.sum().clamp_min(1e-6)
                else:
                    aux_term = aux_ps.mean()
            else:
                aux_term = _single_loss(aux_logit, resized_mask, ce_loss, dice_loss, cfg)
            aux_total = aux_total + float(w) * aux_term
        loss = loss + aux_weight * aux_total
    return loss


def forward_model(model, images, text, modality=None, num_samples=30):
    if getattr(model, "supports_modality_adapter", False):
        return model(images, text=text, modality=modality, num_samples=num_samples)
    return model(images, text=text, num_samples=num_samples)


def _mask_boundary_band(masks, radius: int = 1):
    masks = masks.float().unsqueeze(1)
    k = 2 * int(radius) + 1
    dil = F.max_pool2d(masks, kernel_size=k, stride=1, padding=radius)
    ero = -F.max_pool2d(-masks, kernel_size=k, stride=1, padding=radius)
    band = (dil - ero).clamp(0.0, 1.0)
    return band.squeeze(1)


def _condseg_size_weights(masks, cfg):
    if not bool(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.ENABLED", False)):
        return None
    area = masks.float().mean(dim=(-2, -1))
    small_thr = float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.SMALL_AREA_THR", 0.05))
    gain = float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.SMALL_GAIN", 1.0))
    empty_weight = float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.EMPTY_WEIGHT", 0.35))
    weights = 1.0 + gain * torch.clamp((small_thr - area) / max(small_thr, 1e-6), min=0.0, max=1.0)
    weights = torch.where(area <= 0.0, torch.full_like(weights, empty_weight), weights)
    return weights.detach()


def _single_loss_vector(logits, masks, cfg):
    masks = masks.float()
    bce = F.binary_cross_entropy_with_logits(logits, masks, reduction="none").flatten(1).mean(dim=1)
    probs = torch.sigmoid(logits)
    inter = (probs * masks).flatten(1).sum(dim=1)
    denom = probs.flatten(1).sum(dim=1) + masks.flatten(1).sum(dim=1)
    dice = 1.0 - (2.0 * inter + 1e-7) / (denom + 1e-7)
    loss = cfg.TRAIN.DICE_WEIGHT * dice + cfg.TRAIN.CE_WEIGHT * bce

    edge_weight = float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.EDGE_WEIGHT", 0.0))
    if edge_weight > 0:
        band = _mask_boundary_band(masks, radius=int(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.EDGE_RADIUS", 1)))
        if band.sum() > 0:
            edge_bce = F.binary_cross_entropy_with_logits(logits, masks, reduction="none")
            edge_bce = (edge_bce * band).flatten(1).sum(dim=1) / band.flatten(1).sum(dim=1).clamp_min(1.0)
            loss = loss + edge_weight * edge_bce
    return loss


def _strong_image_view(images, cfg):
    if not bool(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.ENABLED", False)):
        return images
    x = images.clone()
    if random.random() < float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.NOISE_P", 0.6)):
        std = float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.NOISE_STD", 0.08))
        x = x + torch.randn_like(x) * std
    if random.random() < float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.BLUR_P", 0.35)):
        x = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
    if random.random() < float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.DROPOUT_P", 0.35)):
        keep = 1.0 - float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.DROPOUT_RATIO", 0.08))
        mask = (torch.rand_like(x[:, :1]) < keep).float()
        x = x * mask
    if random.random() < float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.CONTRAST_P", 0.4)):
        alpha = float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.CONTRAST_ALPHA", 0.10))
        mean = x.mean(dim=(-2, -1), keepdim=True)
        x = mean + (1.0 + random.uniform(-alpha, alpha)) * (x - mean)
    return x


def _condseg_consistency_loss(model, images, texts, modality, teacher_probs, cfg):
    if not bool(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.ENABLED", False)):
        return teacher_probs.new_tensor(0.0)
    strong_images = _strong_image_view(images, cfg)
    strong_out = forward_model(model, strong_images, text=texts, modality=modality, num_samples=1)
    strong_logits = strong_out[0] if isinstance(strong_out, tuple) else strong_out
    student_probs = torch.sigmoid(strong_logits)
    conf_thr = float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.CONF_THRESH", 0.70))
    valid = ((teacher_probs >= conf_thr) | (teacher_probs <= (1.0 - conf_thr))).float()
    if valid.sum() < 1:
        valid = torch.ones_like(valid)
    cons = F.binary_cross_entropy(student_probs, teacher_probs, reduction="none")
    return (cons * valid).sum() / valid.sum().clamp_min(1.0)


def _is_optional_state_key(key: str) -> bool:
    return key.startswith("text_query_adapter.") or key.startswith("w_decoder.condseg_")


def load_model_state_compatible(model, state_dict, logger=None):
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing_other = [k for k in missing if not _is_optional_state_key(k)]
    unexpected_other = [k for k in unexpected if not _is_optional_state_key(k)]
    if missing_other or unexpected_other:
        raise RuntimeError(f"Checkpoint mismatch. missing={missing_other}, unexpected={unexpected_other}")
    if logger is not None and (missing or unexpected):
        logger.info(
            "Loaded checkpoint with optional-module key differences: "
            f"missing={list(missing)}, unexpected={list(unexpected)}"
        )


def evaluate_validation_loss(model, val_dataloader, device, ce_loss, dice_loss, cfg):
    model.eval()
    val_losses = []
    dice_scores = []
    with torch.no_grad():
        for batch in tqdm(val_dataloader, desc="Validation"):
            images = batch["image"].to(device)
            masks = batch["ground_truth_mask"].to(device)
            text = batch["text_prompt"]
            logits = forward_model(model, images, text=text, modality=batch.get("modality_name", None), num_samples=1)[0]
            loss = calc_loss(logits, masks, ce_loss, dice_loss, cfg)
            val_losses.append(loss.item())

            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            if preds.ndim == 3:
                preds = preds.unsqueeze(1)
            if masks.ndim == 3:
                masks = masks.unsqueeze(1)
            intersection = (preds * masks).sum(dim=(1, 2, 3))
            union = preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
            dice = (2.0 * intersection + 1e-7) / (union + 1e-7)
            dice_scores.extend(dice.cpu().numpy())

    model.train()
    return mean(val_losses), mean(dice_scores)


def build_model(cfg):
    if cfg.MODEL.CLIP_MODEL == "unimedclip":
        return build_wpvlmedseg_unimedclip(cfg)
    if cfg.MODEL.CLIP_MODEL == "biomedclip":
        return build_wpvlmedseg_biomedclip(cfg)
    if cfg.MODEL.CLIP_MODEL == "clip":
        return build_wpvlmedseg_clip(cfg)
    if cfg.MODEL.CLIP_MODEL == "pubmedclip":
        return build_wpvlmedseg_pubmedclip(cfg)
    raise NotImplementedError(cfg.MODEL.CLIP_MODEL)


def build_optimizer(model, cfg):
    base_lr = float(cfg.TRAIN.LEARNING_RATE)
    gate_lr = float(getattr(cfg.TRAIN, "GATE_LR", base_lr * 0.5))
    adapter_lr_mult = float(_cfg_get(cfg, "MODEL.TEXT_QUERY_ADAPTER.LR_MULT", 1.0))
    wd = float(getattr(cfg.TRAIN, "WEIGHT_DECAY", 1e-4))

    adapter_params, gate_params, other_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "text_query_adapter" in name:
            adapter_params.append(p)
        elif "hybrid_alpha" in name:
            gate_params.append(p)
        else:
            other_params.append(p)

    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": base_lr, "weight_decay": wd})
    if adapter_params:
        param_groups.append({"params": adapter_params, "lr": base_lr * adapter_lr_mult, "weight_decay": wd})
    if gate_params:
        param_groups.append({"params": gate_params, "lr": gate_lr, "weight_decay": 0.0})

    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999))


cfg = get_arguments()
cfg.DATASET.NAME = cfg.DATASET.NAME + f"_{cfg.data_percentage}" if cfg.data_percentage != 100 else cfg.DATASET.NAME
os.makedirs(os.path.join(cfg.output_dir, cfg.DATASET.NAME, "trained_models", f"seed{cfg.seed}"), exist_ok=True)
logger = logger_config(os.path.join(cfg.output_dir, cfg.DATASET.NAME, "trained_models", f"seed{cfg.seed}", "log.txt"))
logger.info("************")
logger.info("** Config **")
logger.info("************")
logger.info(cfg)

if cfg.seed >= 0:
    logger.info(f"Setting fixed seed: {cfg.seed}")
    set_random_seed(cfg.seed)


def worker_init_fn(worker_id):
    seed = cfg.seed + worker_id
    random.seed(seed)
    np.random.seed(seed)


ce_loss = BCEWithLogitsLoss()
dice_loss = monai.losses.DiceLoss(include_background=False, sigmoid=True, reduction="mean")

train_tf = transforms.Compose([RandomGenerator(output_size=[cfg.DATASET.SIZE, cfg.DATASET.SIZE], task_name=cfg.DATASET.NAME, cfg=cfg)])
val_tf = ValGenerator(output_size=[cfg.DATASET.SIZE, cfg.DATASET.SIZE], task_name=cfg.DATASET.NAME, cfg=cfg)

train_text_file = f"Train_text_{cfg.data_percentage}.xlsx" if cfg.data_percentage != 100 else "Train_text.xlsx"
use_full_val_text = bool(getattr(cfg.TRAIN, "USE_FULL_VAL_TEXT", False))
if cfg.data_percentage != 100 and use_full_val_text:
    val_text_file = "Val_text.xlsx"
else:
    val_text_file = f"Val_text_{cfg.data_percentage}.xlsx" if cfg.data_percentage != 100 else "Val_text.xlsx"
train_text = read_text(cfg.DATASET.TEXT_PROMPT_PATH + train_text_file)
val_text = read_text(cfg.DATASET.TEXT_PROMPT_PATH + val_text_file)

train_dataset = DatasetSegmentation(cfg.DATASET.TRAIN_PATH, cfg.DATASET.NAME, train_text, train_tf, image_size=cfg.DATASET.SIZE, cfg=cfg)
val_dataset = DatasetSegmentation(cfg.DATASET.VAL_PATH, cfg.DATASET.NAME, val_text, val_tf, image_size=cfg.DATASET.SIZE, cfg=cfg)

train_dataloader = DataLoader(
    train_dataset,
    batch_size=cfg.TRAIN.BATCH_SIZE,
    shuffle=True,
    worker_init_fn=worker_init_fn,
    num_workers=int(getattr(cfg.TRAIN, "NUM_WORKERS", 8)),
    pin_memory=True,
)
val_dataloader = DataLoader(
    val_dataset,
    batch_size=cfg.TRAIN.BATCH_SIZE,
    shuffle=False,
    worker_init_fn=worker_init_fn,
    num_workers=int(getattr(cfg.TRAIN, "NUM_WORKERS", 8)),
    pin_memory=True,
)

model = build_model(cfg)
enabled = {name for name, param in model.named_parameters() if param.requires_grad}
logger.info(f"Parameters to be updated: {enabled}")
logger.info(f"Number of trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

optimizer = build_optimizer(model, cfg)
num_epochs = int(cfg.TRAIN.NUM_EPOCHS)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=float(getattr(cfg.TRAIN, "MIN_LR", 1e-5)))

backbone_name = cfg.MODEL.BACKBONE.replace("/", "-")
results_name = f"WPVLMedSeg_{cfg.MODEL.CLIP_MODEL}_{backbone_name}"
resume_path = os.path.join(cfg.output_dir, cfg.DATASET.NAME, "trained_models", f"seed{cfg.seed}", f"{results_name}_latest.pth")

start_epoch = 0
best_dice = 0.0
if cfg.resume and os.path.exists(resume_path):
    checkpoint = torch.load(resume_path, map_location=cfg.MODEL.DEVICE)
    load_model_state_compatible(model, checkpoint["model"], logger=logger)
    try:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint.get("scheduler", {}))
    except ValueError as exc:
        logger.info(f"Skip optimizer/scheduler state due to parameter-group change: {exc}")
    start_epoch = checkpoint["epoch"] + 1
    best_dice = checkpoint.get("best_dice", 0.0)
    logger.info(f"Loaded checkpoint from epoch {start_epoch}, best dice: {best_dice:.4f}")

model.train().to(cfg.MODEL.DEVICE)
grad_clip = float(getattr(cfg.TRAIN, "GRAD_CLIP", 0.0))

for epoch in range(start_epoch, num_epochs):
    epoch_losses = []
    for batch in tqdm(train_dataloader):
        images = batch["image"].to(cfg.MODEL.DEVICE)
        masks = batch["ground_truth_mask"].to(cfg.MODEL.DEVICE)
        texts = batch["text_prompt"]
        modalities = batch.get("modality_name", None)

        out = forward_model(
            model,
            images=images,
            text=texts,
            modality=modalities,
        )
        if isinstance(out, tuple) and len(out) == 3:
            seg_logits, clip_loss, aux_logits = out
        else:
            seg_logits, clip_loss = out
            aux_logits = None

        sample_weights = _condseg_size_weights(masks, cfg)
        loss = calc_loss(seg_logits, masks, ce_loss, dice_loss, cfg, aux_logits=aux_logits, sample_weights=sample_weights)
        loss = loss + float(cfg.TRAIN.CLIP_WEIGHT) * clip_loss

        cons_w = float(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.CONSISTENCY_WEIGHT", 0.20))
        if bool(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.ENABLED", False)) and cons_w > 0:
            teacher_probs = torch.sigmoid(seg_logits.detach())
            consistency = _condseg_consistency_loss(model, images, texts, modalities, teacher_probs, cfg)
            loss = loss + cons_w * consistency

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        epoch_losses.append(loss.item())

    scheduler.step()
    mean_epoch_loss = mean(epoch_losses)
    mean_val_loss, mean_val_dice = evaluate_validation_loss(model, val_dataloader, cfg.MODEL.DEVICE, ce_loss, dice_loss, cfg)
    logger.info(f"EPOCH: {epoch + 1} | Training Loss: {mean_epoch_loss:.4f} | Validation Loss: {mean_val_loss:.4f} | Validation Dice: {mean_val_dice:.4f}")

    if mean_val_dice > best_dice:
        logger.info(f"New best Dice: {best_dice:.4f} -> {mean_val_dice:.4f}")
        best_dice = mean_val_dice
        torch.save(
            {
                "model": model.state_dict(),
                "epoch": epoch,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_dice": best_dice,
            },
            os.path.join(cfg.output_dir, cfg.DATASET.NAME, "trained_models", f"seed{cfg.seed}", f"{results_name}_best_dice.pth"),
        )

    torch.save(
        {
            "model": model.state_dict(),
            "epoch": epoch,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_dice": best_dice,
        },
        os.path.join(cfg.output_dir, cfg.DATASET.NAME, "trained_models", f"seed{cfg.seed}", f"{results_name}_latest.pth"),
    )
