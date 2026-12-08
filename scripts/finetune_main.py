import argparse
import os
import random
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, DataLoader, ConcatDataset

from dataset.datasets import CustomDataset
from models.model_for_faced import Model
from finetune_trainer import Trainer


class ConfigArgs:
    def __init__(self, dictionary):
        for k, v in dictionary.items():
            setattr(self, k, v)


class ClippedCalibratedDataset(Dataset):
    def __init__(self, base_ds, clip_val=5.0, scale_factor=1.0):
        self.base_ds = base_ds
        self.clip_val = clip_val
        self.scale_factor = scale_factor

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        x, y = self.base_ds[idx]
        x = torch.as_tensor(x, dtype=torch.float32)
        if self.clip_val is not None and self.clip_val > 0:
            x = x.clamp(-self.clip_val, self.clip_val)
        if self.scale_factor != 1.0:
            x = x * self.scale_factor
            if self.clip_val is not None and self.clip_val > 0:
                x = x.clamp(-self.clip_val, self.clip_val)
        return x, y


def estimate_clipped_std(ds, clip_val=5.0, max_samples=2000):
    n = min(len(ds), max_samples)
    xs = []
    for i in range(n):
        x = torch.as_tensor(ds[i][0], dtype=torch.float32)
        if clip_val is not None and clip_val > 0:
            x = x.clamp(-clip_val, clip_val)
        xs.append(x)
    return float(torch.stack(xs).std().item())


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser(description="CBraMod FACED Fine-Tuning")
    parser.add_argument("--config", type=str, required=True, help="Path to the YAML config file")
    cmd_args = parser.parse_args()

    with open(cmd_args.config, "r") as file:
        config_dict = yaml.safe_load(file)

    params = ConfigArgs(config_dict)
    setup_seed(params.seed)

    if params.classifier != "all_patch_reps":
        raise ValueError(f"Expected classifier='all_patch_reps', got '{params.classifier}'")
    if params.mode not in ("real", "synth"):
        raise ValueError(f"Expected mode in ('real', 'synth'), got '{params.mode}'")
    if params.use_pretrained_weights and not os.path.exists(params.foundation_dir):
        raise FileNotFoundError(f"Pretrained weights not found at: {params.foundation_dir}")

    clip_val = float(params.clip_val)
    match_real_std = bool(params.match_real_std)

    print(f"--- INITIALIZING TRAINING IN {params.mode.upper()} MODE (clip_val={clip_val}) ---")
    raw_real_train = CustomDataset(params.datasets_dir, mode="train")
    real_std = estimate_clipped_std(raw_real_train, clip_val=clip_val)
    print(f"Clipped REAL train std: {real_std:.4f}")

    real_train_dataset = ClippedCalibratedDataset(raw_real_train, clip_val=clip_val, scale_factor=1.0)

    if params.mode == "synth":
        if not params.synthetic_data_dir or not os.path.exists(params.synthetic_data_dir):
            raise FileNotFoundError(f"Synthetic dataset not found at: {params.synthetic_data_dir}")

        raw_syn_train = CustomDataset(params.synthetic_data_dir, mode="train")
        syn_std = estimate_clipped_std(raw_syn_train, clip_val=clip_val)
        scale_factor = (real_std / max(syn_std, 1e-6)) if match_real_std else 1.0
        print(f"Clipped SYNTH train std: {syn_std:.4f} | Applying scale_factor: {scale_factor:.4f}")

        syn_train_dataset = ClippedCalibratedDataset(
            raw_syn_train, clip_val=clip_val, scale_factor=scale_factor
        )
        active_train_dataset = ConcatDataset([real_train_dataset, syn_train_dataset])
    else:
        print("Loading strictly clipped Real data...")
        active_train_dataset = real_train_dataset

    val_dataset = ClippedCalibratedDataset(
        CustomDataset(params.datasets_dir, mode="val"), clip_val=clip_val, scale_factor=1.0
    )
    test_dataset = ClippedCalibratedDataset(
        CustomDataset(params.datasets_dir, mode="test"), clip_val=clip_val, scale_factor=1.0
    )

    train_loader = DataLoader(active_train_dataset, batch_size=params.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=params.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=params.batch_size, shuffle=False)

    data_loaders = {"train": train_loader, "val": val_loader, "test": test_loader}

    model = Model(params)
    trainer = Trainer(params, data_loaders, model)
    trainer.train()


if __name__ == "__main__":
    main()
