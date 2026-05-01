
import torch
from torch import nn


class EMA:
    def __init__(self, model: nn.Module, min_ema: float):
        self.ema: dict[str, torch.Tensor] = {
            name: param.data.detach().clone() for name, param
            in model.named_parameters()
            if param.requires_grad
        }
        self.max_move_speed = min_ema

    def update(self, model: nn.Module, opt_step: int):
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            decay = min(self.max_move_speed,
                        (1 + opt_step) / (10 + opt_step))
            self.ema[name] = (param.data.detach().clone() * decay
                              + self.ema[name] * (1 - decay))

    def apply_ema(self, model: nn.Module):
        for name, param in model.named_parameters():
            if name in self.ema:
                param.data = self.ema[name].clone()

    def to(self, device: torch.device):
        self.ema = {name: param.to(device) for name, param in self.ema.items()}

    def save(self, path: str):
        torch.save(self.ema, path)

    def reload(self, path: str):
        self.ema = torch.load(path)
