import dataclasses
import json
import pathlib

import dataclasses_json
import torch



@dataclasses_json.dataclass_json
@dataclasses.dataclass
class Config:
    patch_dim: int = 4 # keep in mind we are in "weight space", not latent space
    num_layers: int = 4
    embed_dim : int = 128
    num_attn_heads: int = 4
    t_embed_dim: int = 128
    max_weight_size: int = 64
    mlp_ratio: float = 2
    drop_rate: float = 0.01
    min_rank: float = 0.05
    max_w_noise: float = 0.1
    use_rope: bool = True
    predict_b: bool = True

    # training params
    seed: int = 42
    batch_size: int = 64
    grad_acc_steps: int = 4
    max_lr: float = 1e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-6
    training_steps: int = 200000
    training_dtype: torch.dtype = torch.bfloat16
    max_grad_norm: float = 4.0
    num_workers: int = 8
    ckpt_freq: float = 10000
    min_ema: float = .9
    mse_loss_weight: float = 1
    triu_loss_weight: float = 1
    ortho_loss_weight: float = 1
    rank_loss_weight: float = 1
    facto_loss_weight: float = 1


def dump_config(config: Config, path: pathlib.Path):
    config_dict = config.to_dict()
    config_dict["training_dtype"] = str(
        config_dict["training_dtype"]).split(".")[-1]
    with open(path, 'w') as fp:
        json.dump(config_dict, fp, indent=4, sort_keys=True)


def load_config(path: pathlib.Path) -> Config:
    with open(path, 'r') as fp:
        config_dict = json.load(fp)
    if "training_type" in config_dict:
        config_dict["training_type"] = getattr(
            torch, config_dict["training_type"])
    return Config.from_dict(config_dict)
