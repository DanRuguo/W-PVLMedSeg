# Training And Evaluation

Run commands from the repository root.

## Data Efficiency

```bash
# All datasets and all percentages.
bash scripts/run_data_efficiency.sh

# One dataset.
bash scripts/run_data_efficiency.sh --dataset BUSI --data-percentages 10,25,50,100

# Evaluation only, using existing checkpoints.
bash scripts/run_data_efficiency.sh --dataset BUSI --data-percentage 100 --test-only
```

Default output root:

```text
outputs_wpvlmedseg_efficiency
```

## Domain Generalization

```bash
# All modality groups.
bash scripts/run_domain_generalization.sh

# One modality.
bash scripts/run_domain_generalization.sh --modality ultrasound

# One OOD target, evaluation only.
bash scripts/run_domain_generalization.sh --modality endo --target-dataset BKAI --test-only
```

Default output root:

```text
outputs_wpvlmedseg_ood
```

## Single Dataset Example

```bash
python train.py \
  --config-file configs/BTMRI.yaml \
  --output-dir outputs_wpvlmedseg_efficiency \
  --data_percentage 25 \
  --seed 1614

python test.py \
  --config-file configs/BTMRI.yaml \
  --output-dir outputs_wpvlmedseg_efficiency \
  --source_dataset BTMRI \
  --data_percentage 25 \
  --seed 1614

python utils/eval.py \
  --config-file configs/BTMRI.yaml \
  --output-dir outputs_wpvlmedseg_efficiency \
  --data_percentage 25 \
  --seed 1614
```

Expected output names:

```text
outputs_wpvlmedseg_efficiency/
  BTMRI_25/
    trained_models/
      seed1614/
        WPVLMedSeg_unimedclip_ViT-B-16_best_dice.pth
        WPVLMedSeg_unimedclip_ViT-B-16_latest.pth
        log.txt
    seg_results/
      seed1614/
        WPVLMedSeg_unimedclip_ViT-B-16_Prompt-original/
    unc_results/
      seed1614/
        WPVLMedSeg_unimedclip_ViT-B-16_Prompt-original/
```

## Prompt And CLIP Ablations

```bash
bash scripts/text_prompts.sh
bash scripts/clip_models.sh
```

Hosted W-PVLMedSeg checkpoints can be restored from `DanRuguo/W-PVLMedSeg`:

```bash
python utils/download_hf_checkpoints.py --repo-id DanRuguo/W-PVLMedSeg
```
