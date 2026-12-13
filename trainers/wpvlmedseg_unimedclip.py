import os
from typing import Optional

import torch
import torch.nn as nn
from torch.nn import functional as F
from huggingface_hub import hf_hub_download

from clip.interpolate import interpolate_positional_embedding

from open_clip_lib import create_model_and_transforms, HFTokenizer, get_mean_std

from .layers import PVL_Adapter
from .scale_block import ScaleBlock
from .local_cnn_encoder import LocalCNNEncoder
from .global_pyramid_builder import GlobalPyramidBuilder
from .w_pvl_decoder import WPVLDecoder
from .w_pvl_sr_decoder import WPVLStyleRobustDecoder


DEFAULT_MODEL_REPO_ID = os.environ.get("WPVLMEDSEG_MODEL_REPO_ID", "DanRuguo/W-PVLMedSeg")
DEFAULT_TEXT_ENCODER_NAME = os.environ.get(
    "WPVLMEDSEG_TEXT_ENCODER_PATH",
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
)

MODALITY_TO_ID = {
    "rgb": 0,
    "default": 0,
    "ultrasound": 1,
    "us": 1,
    "endo": 2,
    "endoscopy": 2,
    "derm": 3,
    "dermoscopy": 3,
    "mri": 4,
    "mr": 4,
    "cxr": 5,
    "xray": 5,
    "x-ray": 5,
    "eus": 6,
    "ct": 7,
    "pet": 8,
}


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


def download_checkpoint(filename: str):
    ckpt_dir = "checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    local_path = os.path.join(ckpt_dir, filename)

    if os.path.isfile(local_path):
        print(f"Found checkpoint: {local_path}")
        return local_path

    if os.environ.get("WPVLMEDSEG_MODEL_REPO_ID"):
        repo_id = os.environ["WPVLMEDSEG_MODEL_REPO_ID"]
        print(f"Checkpoint not found locally. Attempting download from {repo_id}...")
        try:
            hf_hub_download(
                repo_id=repo_id,
                repo_type="model",
                filename=f"checkpoints/{filename}",
                local_dir=".",
                local_dir_use_symlinks=False,
            )
            return local_path
        except Exception:
            pass

    raise FileNotFoundError(
        f"Pretrained backbone checkpoint '{local_path}' was not found. "
        "Please download the official UniMed-CLIP checkpoint directly from "
        "https://github.com/muzairkhattak/UniMed-CLIP (subject to upstream CC BY-NC 4.0 terms) "
        f"and place it at '{local_path}'."
    )


def load_unimedclip_to_device(cfg):
    if cfg.MODEL.BACKBONE == "ViT-B/16":
        model_name = "ViT-B-16-quickgelu"
        pretrained_weights = download_checkpoint("unimed_clip_vit_b16.pt")
    elif cfg.MODEL.BACKBONE == "ViT-L/14":
        model_name = "ViT-L-14-336-quickgelu"
        pretrained_weights = download_checkpoint("unimed_clip_vit_l14_base_text_encoder.pt")
    else:
        raise NotImplementedError(f"Backbone {cfg.MODEL.BACKBONE} not implemented.")

    text_encoder_name = DEFAULT_TEXT_ENCODER_NAME
    mean, std = get_mean_std()
    device = cfg.MODEL.DEVICE
    model, _, _ = create_model_and_transforms(
        model_name,
        pretrained_weights,
        precision="amp",
        device=device,
        force_quick_gelu=True,
        mean=mean,
        std=std,
        inmem=True,
        text_encoder_name=text_encoder_name,
    )
    return model.to(device).eval()


class ModalityTextQueryAdapter(nn.Module):
    """Lightweight modality-conditioned residual adapter for segmentation text queries."""

    def __init__(self, text_dim: int, num_modalities: int = 9, hidden_dim: Optional[int] = None,
                 dropout: float = 0.05, residual_scale_init: float = 0.0):
        super().__init__()
        hidden_dim = hidden_dim or text_dim
        self.modality_embed = nn.Embedding(num_modalities, text_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, text_dim),
        )
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))

    def forward(self, text_features, modality_ids):
        modality_features = self.modality_embed(modality_ids.to(text_features.device))
        delta = self.mlp(text_features + modality_features)
        adapted = text_features + torch.tanh(self.residual_scale) * delta
        return adapted


class CustomCLIP(nn.Module):
    def __init__(self, cfg, clip_model, output_hidden_states=False):
        super().__init__()
        self.cfg = cfg
        self.vision_model = clip_model.visual
        self.text_model = clip_model.text_encoder
        self.logit_scale = clip_model.logit_scale
        self.temperature = cfg.MODEL.TEMPERATURE
        self.fusion_stages = cfg.MODEL.LAYERS

        if cfg.MODEL.BACKBONE == "ViT-B/16":
            self.embed_dim = 768
            self.patch_size = 16
            self.text_proj_dim = 512
        elif cfg.MODEL.BACKBONE == "ViT-L/14":
            self.embed_dim = 1024
            self.patch_size = 14
            self.text_proj_dim = 768
            raise NotImplementedError("ViT-L/14 not implemented yet.")
        else:
            raise NotImplementedError(f"Backbone {cfg.MODEL.BACKBONE} not implemented.")

        self.output_hidden_states = output_hidden_states
        self.dtype = self.text_model.transformer.dtype
        self.im_size = cfg.DATASET.SIZE
        self.allow_positional_interpolation = bool(getattr(cfg.MODEL, "ALLOW_POSITIONAL_INTERPOLATION", True))
        self.supports_scaled_inference = self.allow_positional_interpolation
        self.supports_modality_adapter = True
        self.device = cfg.MODEL.DEVICE
        self.tokenizer = HFTokenizer(
            DEFAULT_TEXT_ENCODER_NAME,
            context_length=256,
            **{},
        )

        adapter_channels = cfg.MODEL.ADAPTER_DIM
        self.num_upscale = cfg.MODEL.NUM_UPSCALE
        self.beta = cfg.MODEL.BETA
        self.gate_init = cfg.MODEL.GATE_INIT

        self.mask_head = nn.Sequential(
            nn.Linear(self.text_proj_dim, self.text_proj_dim),
            nn.GELU(),
            nn.Linear(self.text_proj_dim, self.text_proj_dim),
            nn.GELU(),
            nn.Linear(self.text_proj_dim, self.text_proj_dim),
        )

        self.clip_upscale = nn.Sequential(
            *[ScaleBlock(self.text_proj_dim) for _ in range(self.num_upscale)],
        )

        decoder_cfg = getattr(cfg.MODEL, "DECODER", None)
        self.decoder_type = getattr(decoder_cfg, "TYPE", "baseline") if decoder_cfg is not None else "baseline"
        self.global_layers = getattr(decoder_cfg, "GLOBAL_LAYERS", [2, 5, 8, 11]) if decoder_cfg is not None else [2, 5, 8, 11]
        self.global_layers_one_based = getattr(decoder_cfg, "GLOBAL_LAYERS_ONE_BASED", True) if decoder_cfg is not None else True
        self.local_channels = getattr(decoder_cfg, "LOCAL_CHANNELS", [48, 96, 192, 384]) if decoder_cfg is not None else [48, 96, 192, 384]
        self.hybrid_fuse = getattr(decoder_cfg, "HYBRID_FUSE", True) if decoder_cfg is not None else True
        self.return_aux = getattr(decoder_cfg, "RETURN_AUX", True) if decoder_cfg is not None else True
        alpha_init = getattr(decoder_cfg, "HYBRID_ALPHA_INIT", -1.2) if decoder_cfg is not None else -1.2
        self.hybrid_alpha = nn.Parameter(torch.tensor(float(alpha_init)))

        self.local_encoder = None
        self.global_pyramid = None
        self.w_decoder = None

        text_adapter_cfg = getattr(cfg.MODEL, "TEXT_QUERY_ADAPTER", None)
        self.text_query_adapter_enabled = bool(getattr(text_adapter_cfg, "ENABLED", False)) if text_adapter_cfg is not None else False
        self.default_modality = str(_cfg_get(cfg, "DATASET.MODALITY", _cfg_get(cfg, "DATASET.NAME", "rgb"))).lower()
        self.text_query_adapter = None
        if self.text_query_adapter_enabled:
            hidden_dim = int(getattr(text_adapter_cfg, "HIDDEN_DIM", self.text_proj_dim))
            if hidden_dim <= 0:
                hidden_dim = self.text_proj_dim
            self.text_query_adapter = ModalityTextQueryAdapter(
                text_dim=self.text_proj_dim,
                num_modalities=int(getattr(text_adapter_cfg, "NUM_MODALITIES", max(MODALITY_TO_ID.values()) + 1)),
                hidden_dim=hidden_dim,
                dropout=float(getattr(text_adapter_cfg, "DROPOUT", 0.05)),
                residual_scale_init=float(getattr(text_adapter_cfg, "RESIDUAL_SCALE_INIT", 0.0)),
            )
        self.condseg_lite_enabled = bool(_cfg_get(cfg, "TRAIN.CONDSEG_LITE.ENABLED", False))

        self.local_mixstyle = getattr(decoder_cfg, "LOCAL_MIXSTYLE", True) if decoder_cfg is not None else True
        self.local_mixstyle_p = getattr(decoder_cfg, "LOCAL_MIXSTYLE_P", 0.5) if decoder_cfg is not None else 0.5
        self.local_mixstyle_alpha = getattr(decoder_cfg, "LOCAL_MIXSTYLE_ALPHA", 0.3) if decoder_cfg is not None else 0.3
        self.local_drop_p = float(getattr(decoder_cfg, "LOCAL_DROP_P", 0.0)) if decoder_cfg is not None else 0.0

        if self.decoder_type in ("w_pvl", "w_pvl_sr"):
            self.local_encoder = LocalCNNEncoder(
                in_channels=3,
                channels=tuple(self.local_channels),
                use_mixstyle=bool(self.local_mixstyle),
                mixstyle_p=float(self.local_mixstyle_p),
                mixstyle_alpha=float(self.local_mixstyle_alpha),
            )
            self.global_pyramid = GlobalPyramidBuilder(
                clip_dim=self.embed_dim,
                out_channels=tuple(self.local_channels),
                selected_layers=tuple(self.global_layers),
                one_based_idx=self.global_layers_one_based,
            )
            decoder_cls = WPVLStyleRobustDecoder if self.decoder_type == "w_pvl_sr" else WPVLDecoder
            decoder_kwargs = dict(
                channels=tuple(self.local_channels),
                text_dim=self.text_proj_dim,
                out_dim=self.text_proj_dim,
            )
            if self.decoder_type == "w_pvl_sr":
                decoder_kwargs["condseg_lite_enabled"] = self.condseg_lite_enabled
            self.w_decoder = decoder_cls(**decoder_kwargs)

        self.pvl_adapters = nn.ModuleList([
            PVL_Adapter(
                in_channels_vis=self.embed_dim,
                in_channels_txt=self.embed_dim,
                adapter_channels=adapter_channels,
                beta=self.beta,
                gate_init=self.gate_init,
            )
            for _ in range(len(self.fusion_stages))
        ])

    def encode_text_image(self, tokenized_prompts, text_prompts, image, attention_mask: Optional[torch.LongTensor] = None):
        if attention_mask is None:
            attention_mask = (tokenized_prompts != self.text_model.config.pad_token_id).long()

        x_txt = self.text_model.transformer.embeddings(inputs_embeds=text_prompts)
        extended_attention_mask = attention_mask[:, None, None, :]
        extended_attention_mask = extended_attention_mask.to(dtype=self.dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(self.dtype).min

        x_img = self.vision_model.conv1(image)
        x_img = x_img.reshape(x_img.shape[0], x_img.shape[1], -1)
        x_img = x_img.permute(0, 2, 1)
        x_img = torch.cat(
            [
                self.vision_model.class_embedding.to(x_img.dtype)
                + torch.zeros(x_img.shape[0], 1, x_img.shape[-1], dtype=x_img.dtype, device=x_img.device),
                x_img,
            ],
            dim=1,
        )

        pos_embed = self.vision_model.positional_embedding
        if x_img.shape[1] != pos_embed.shape[0]:
            if not self.allow_positional_interpolation:
                raise ValueError(
                    f"Fixed positional embedding length {pos_embed.shape[0]} does not match token length {x_img.shape[1]}. "
                    f"Enable MODEL.ALLOW_POSITIONAL_INTERPOLATION to use scaled inputs."
                )
            pos_embed = interpolate_positional_embedding(
                positional_embedding=pos_embed,
                x=x_img,
                patch_size=self.patch_size,
                w=image.shape[-1],
                h=image.shape[-2],
            )
        x_img = x_img + pos_embed.to(x_img.dtype)
        x_img = self.vision_model.ln_pre(x_img)
        x_img = x_img.permute(1, 0, 2)

        hidden_states = []
        for i, (block, layer) in enumerate(zip(self.vision_model.transformer.resblocks, self.text_model.transformer.encoder.layer)):
            if i in self.fusion_stages:
                vis_pvl, txt_pvl = self.pvl_adapters[self.fusion_stages.index(i)](x_img.transpose(1, 0), x_txt)
                x_txt = x_txt + txt_pvl
                x_img = x_img + vis_pvl.transpose(1, 0)

            x_img = block(x_img)
            x_txt = layer(x_txt, attention_mask=extended_attention_mask)
            hidden_states.append(x_img)
            x_txt = x_txt[0]

        x_img = x_img.permute(1, 0, 2)
        x_img = self.vision_model.ln_post(x_img)
        if self.vision_model.proj is not None:
            x_img = x_img @ self.vision_model.proj

        pooled_out = x_txt[:, 0, :]
        projected = self.text_model.proj(pooled_out)
        x_txt = self.text_model.proj(x_txt)

        if self.output_hidden_states:
            return x_img, hidden_states, projected
        return x_img, projected

    def _baseline_patch_decoder(self, image_features, B, H, W):
        seg_feats = image_features[:, 1:, :]
        seg_feats = seg_feats / seg_feats.norm(dim=-1, keepdim=True)
        h_patch = H // self.patch_size
        w_patch = W // self.patch_size
        seg_feats = seg_feats.reshape(B, h_patch, w_patch, -1).permute(0, 3, 1, 2)
        seg_feats = self.clip_upscale(seg_feats)
        return F.normalize(seg_feats, dim=1)

    def _modality_ids(self, modality, batch_size: int, device):
        if isinstance(modality, torch.Tensor):
            ids = modality.to(device=device, dtype=torch.long).flatten()
            if ids.numel() == 1 and batch_size > 1:
                ids = ids.repeat(batch_size)
            return ids[:batch_size]

        if modality is None:
            modality = self.default_modality

        if isinstance(modality, str):
            names = [modality] * batch_size
        else:
            names = list(modality)
            if len(names) == 1 and batch_size > 1:
                names = names * batch_size

        ids = [MODALITY_TO_ID.get(str(name).lower(), MODALITY_TO_ID["rgb"]) for name in names[:batch_size]]
        if len(ids) < batch_size:
            ids.extend([ids[-1] if ids else MODALITY_TO_ID["rgb"]] * (batch_size - len(ids)))
        return torch.as_tensor(ids, dtype=torch.long, device=device)

    def adapt_text_features(self, text_features, modality=None):
        if not self.text_query_adapter_enabled or self.text_query_adapter is None:
            return text_features
        modality_ids = self._modality_ids(modality, text_features.shape[0], text_features.device)
        return self.text_query_adapter(text_features, modality_ids)

    def _project_mask_logits(self, text_features, seg_feats):
        norm_text = text_features / text_features.norm(dim=-1, keepdim=True)
        seg_logits = torch.einsum(
            "bqc, bchw -> bqhw",
            self.mask_head(norm_text).unsqueeze(1),
            seg_feats,
        )
        seg_logits = F.interpolate(seg_logits, self.im_size, mode="bilinear", align_corners=False).squeeze(1)
        return seg_logits

    def compute_seg_logits(self, image, image_features, text_features, hidden_states, B, H, W, local_feats=None):
        cls_token = image_features[:, 0, :]
        cls_token = cls_token / cls_token.norm(dim=-1, keepdim=True)

        clip_feats = self._baseline_patch_decoder(image_features, B, H, W)
        aux_logits = []

        if self.decoder_type in ("w_pvl", "w_pvl_sr"):
            if local_feats is None:
                local_feats = self.local_encoder(image)
            global_feats = self.global_pyramid(hidden_states=hidden_states, B=B, H=H, W=W, patch_size=self.patch_size)
            dec_out = self.w_decoder(local_feats=local_feats, global_feats=global_feats, text_feat=text_features)
            if isinstance(dec_out, tuple):
                w_feats, aux_feats = dec_out
            else:
                w_feats, aux_feats = dec_out, []

            w_feats = F.normalize(w_feats, dim=1)
            if self.training and self.local_drop_p > 0:
                drop_mask = (torch.rand(B, 1, 1, 1, device=w_feats.device) < self.local_drop_p).to(w_feats.dtype)
                w_feats = F.normalize((1.0 - drop_mask) * w_feats + drop_mask * clip_feats, dim=1)
            if self.hybrid_fuse:
                alpha = torch.sigmoid(self.hybrid_alpha)
                seg_feats = alpha * w_feats + (1.0 - alpha) * clip_feats
                seg_feats = F.normalize(seg_feats, dim=1)
            else:
                seg_feats = w_feats

            if self.return_aux and aux_feats:
                aux_logits = [self._project_mask_logits(text_features, F.normalize(feat, dim=1)) for feat in aux_feats]
        else:
            seg_feats = clip_feats

        seg_logits = self._project_mask_logits(text_features, seg_feats)
        return seg_logits, cls_token, aux_logits

    def soft_cross_entropy(self, pred_logits, soft_targets):
        log_probs = F.log_softmax(pred_logits, dim=-1)
        loss = -(soft_targets * log_probs).sum(dim=-1).mean()
        return loss

    def forward(self, image, text, num_samples=30, modality=None, dataset_name=None):
        B, C, H, W = image.shape
        tokenized_prompts = self.tokenizer(text).to(self.device)
        with torch.no_grad():
            prompts = self.text_model.transformer.embeddings.word_embeddings(tokenized_prompts).type(self.dtype)

        local_feats = self.local_encoder(image) if self.decoder_type in ("w_pvl", "w_pvl_sr") else None

        if self.training:
            encoded = self.encode_text_image(tokenized_prompts, prompts, image)
            if self.output_hidden_states:
                image_features, hidden_states, text_features = encoded
            else:
                image_features, text_features = encoded
                hidden_states = None

            seg_text_features = self.adapt_text_features(text_features, modality=modality)
            seg_logits, cls_token, aux_logits = self.compute_seg_logits(
                image=image,
                image_features=image_features,
                text_features=seg_text_features,
                hidden_states=hidden_states,
                local_feats=local_feats,
                B=B,
                H=H,
                W=W,
            )

            patch_logits = image_features[:, 1:, :]
            patch_logits = patch_logits / patch_logits.norm(dim=-1, keepdim=True)
            patch_mean = patch_logits.mean(dim=1)

            logits_per_image = (patch_mean @ text_features.T) / self.temperature
            logits_per_text = (text_features @ patch_mean.T) / self.temperature
            with torch.no_grad():
                text_sim = (text_features @ text_features.T) / self.temperature
                text_sim = text_sim / text_sim.norm(dim=-1, keepdim=True)
                soft_targets = F.softmax(text_sim, dim=-1)

            loss_i2t = self.soft_cross_entropy(logits_per_image, soft_targets)
            loss_t2i = self.soft_cross_entropy(logits_per_text, soft_targets.T)
            clip_loss = (loss_i2t + loss_t2i) / 2
            return seg_logits, clip_loss, aux_logits

        seg_samples = []
        for _ in range(num_samples):
            encoded = self.encode_text_image(tokenized_prompts, prompts, image)
            if self.output_hidden_states:
                image_features, hidden_states, text_features = encoded
            else:
                image_features, text_features = encoded
                hidden_states = None

            seg_text_features = self.adapt_text_features(text_features, modality=modality)
            seg_logits, _, _ = self.compute_seg_logits(
                image=image,
                image_features=image_features,
                text_features=seg_text_features,
                hidden_states=hidden_states,
                local_feats=local_feats,
                B=B,
                H=H,
                W=W,
            )
            seg_samples.append(seg_logits)

        seg_samples = torch.stack(seg_samples, dim=0)
        return seg_samples


def build_wpvlmedseg_unimedclip(cfg):
    print(f"Loading UniMedCLIP (backbone: {cfg.MODEL.BACKBONE})")
    clip_model = load_unimedclip_to_device(cfg)
    clip_model.float()

    print("Building custom UniMedCLIP")
    model = CustomCLIP(cfg, clip_model, output_hidden_states=True)
    print("Turning off gradients in both the image and the text encoder")

    for name, param in model.named_parameters():
        if "pvl_adapters" in name:
            param.requires_grad_(True)
        elif "mask_head" in name:
            param.requires_grad_(True)
        elif "clip_upscale" in name:
            param.requires_grad_(True)
        elif "hybrid_alpha" in name:
            param.requires_grad_(True)
        elif "local_encoder" in name:
            param.requires_grad_(True)
        elif "global_pyramid" in name:
            param.requires_grad_(True)
        elif "w_decoder" in name:
            param.requires_grad_(True)
        elif "text_query_adapter" in name:
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)

    return model
