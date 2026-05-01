import functools
import pathlib

from loguru import logger
import torch
from torch.nn import functional as F
from torch.utils import data
from torch.utils import tensorboard
import tqdm

from rank_denoiser import config as config_module
from rank_denoiser import ema as ema_module
from rank_denoiser import models
from rank_denoiser import datasets


def set_seed(worker_id, seed):
    torch.manual_seed(seed + worker_id)


def train(config: config_module.Config, output_dir: pathlib.Path):
    ckpt_dir = output_dir / "ckpt"
    ckpt_dir.mkdir(exist_ok=True)

    config_module.dump_config(config, output_dir / "config.json")

    set_seed(0, config.seed)

    logger.info("initializing dataset and loader")
    dataset = datasets.RankDataset(weight_size=config.max_weight_size,
                          min_rank=config.min_rank,
                          max_w_noise=config.max_w_noise,
                          num_items=(config.training_steps
                                     * config.grad_acc_steps
                                     * config.batch_size))

    # we init a single dataset and dataloader as all data is synthetic
    dataloader = data.DataLoader(dataset,
                                 batch_size=config.batch_size,
                                 shuffle=True,
                                 pin_memory=True,
                                 multiprocessing_context="spawn",
                                 num_workers=config.num_workers,
                                 prefetch_factor=config.batch_size,
                                 worker_init_fn=(
                                     functools.partial(set_seed,
                                                       seed=config.seed)))

    logger.info("initializing model")
    model = models.RankDenoiserDiT(patch_dim=config.patch_dim,
                                   num_layers=config.num_layers,
                                   embed_dim=config.embed_dim,
                                   num_attn_heads=config.num_attn_heads,
                                   t_embed_dim=config.t_embed_dim,
                                   max_rank=config.max_weight_size,
                                   use_rope=config.use_rope,
                                   mlp_ratio=config.mlp_ratio,
                                   drop_rate=config.drop_rate,
                                   predict_B=config.predict_b)


    param_count = sum([param.flatten().shape[0] for param in model.parameters()])
    logger.info(
        f"Model initialized with {param_count * 1e-6} million parameters")
    models.print_model_with_params(model)

    device = 'cuda:0'

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.max_lr, weight_decay=config.weight_decay)

    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, config.training_steps, config.min_lr)

    writer = tensorboard.SummaryWriter(output_dir / "logs")

    scaler = torch.amp.grad_scaler.GradScaler(device)
    model = model.to(device)

    # no need to move to device as model already is
    ema = ema_module.EMA(model, config.min_ema)

    opt_step: int = 0
    step = 0
    logger.info("Starting training")
    progress = tqdm.tqdm(total=config.training_steps)
    mean_mse_loss = torch.zeros((1,), device=device)
    mean_mse_b_loss = torch.zeros((1,), device=device)
    mean_ortho_loss = torch.zeros((1,), device=device)
    mean_triu_loss = torch.zeros((1,), device=device)
    mean_tot_loss = torch.zeros((1,), device=device)
    mean_rank_loss = torch.zeros((1,), device=device)
    mean_facto_loss = torch.zeros((1,), device=device)
    for minibatch in dataloader:
        with torch.autocast(device_type='cuda', dtype=config.training_dtype):
            A = minibatch["A"].to(device)
            B = minibatch["B"].to(device)
            W_hat = minibatch["W_hat"].to(device)
            W = minibatch["W"].to(device)
            t = minibatch["t"].to(device)
            r = minibatch["r"].to(device)

            noise = torch.randn_like(A)
            noisy_A = noise * (1 - t[:, :, None]) + A * t[:, :, None]
            v = A - noise

            noisy_B = None
            if config.predict_b:
                noise = torch.randn_like(B)
                noisy_B = noise * (1 - t[:, :, None]) + B * t[:, :, None]
                v_b = B - noise

            v_pred, v_b_pred, r_logits = model(noisy_A, W_hat, t, noisy_B)

            rank_loss = F.cross_entropy(r_logits, r.flatten().to(int))

            velocity_mse_loss = torch.zeros(
                (1,), device=device, dtype=v_pred.dtype)
            velocity_mse_b_loss = torch.zeros(
                (1,), device=device, dtype=v_pred.dtype)
            ortho_loss = torch.zeros((1,), device=device, dtype=v_pred.dtype)
            triu_loss = torch.zeros((1,), device=device, dtype=v_pred.dtype)
            facto_loss = torch.zeros((1,), device=device, dtype=v_pred.dtype)
            batch_size = A.shape[0]
            mean_scale = 1 / batch_size
            eye = torch.eye(config.max_weight_size, device=device,
                            dtype=config.training_dtype)

            for i in range(batch_size):
                v_nr = v_pred[i, :, :r[i]] # sub matrix of rank true r
                A_nr = noisy_A[i, :, :r[i]] + v_nr * (1 - t[i])
                A_plus = A_nr.transpose(-1, -2) # inverse is transpose

                if config.predict_b:
                    v_b_nr = v_b_pred[i, :r[i], :] # sub matrix of rank true r
                    B_nr = noisy_B[i, :r[i], :] + v_b_nr * (1 - t[i])

                eye_r = eye[:r[i], :r[i]]

                # we divide the loss by the effective rank as larger rank
                # matrices will
                # have more elements and thus higher loss
                velocity_mse_loss += torch.sqrt(
                    torch.sum((v_nr - v[i, :, :r[i]]) ** 2)) * mean_scale / r[i]
                ortho_loss += torch.sqrt(torch.sum(
                    (torch.matmul(A_plus, A_nr) - eye_r) ** 2
                )) * mean_scale / r[i] / r[i]
                if config.predict_b:
                    velocity_mse_b_loss += torch.sqrt(
                        torch.sum((v_b_nr - v_b[i, :r[i], :]) ** 2)
                    ) * mean_scale / r[i]
                    facto_loss += torch.sqrt(torch.sum(
                        (torch.matmul(A_nr, B_nr) - W_hat) ** 2)
                    ) * mean_scale / r[i] / r[i]
                else:
                    triu_loss += torch.sqrt(torch.sum(
                        (torch.matmul(A_plus, W) - B[i, :r[i], :]) ** 2)
                    ) * mean_scale / r[i]


            tot_loss = (config.mse_loss_weight * velocity_mse_loss
                        + config.ortho_loss_weight * ortho_loss
                        + config.triu_loss_weight * triu_loss
                        + config.rank_loss_weight * rank_loss
                        + config.mse_loss_weight * velocity_mse_b_loss
                        + config.facto_loss_weight * facto_loss)
            tot_loss /= config.grad_acc_steps

        mean_mse_loss += velocity_mse_loss.detach() / config.grad_acc_steps
        mean_mse_b_loss += velocity_mse_b_loss.detach() / config.grad_acc_steps
        mean_tot_loss += tot_loss.detach()
        mean_ortho_loss += ortho_loss.detach() / config.grad_acc_steps
        mean_triu_loss += triu_loss.detach() / config.grad_acc_steps
        mean_rank_loss += rank_loss.detach() / config.grad_acc_steps
        mean_facto_loss += facto_loss.detach() / config.grad_acc_steps

        scaler.scale(tot_loss).backward()

        if (step + 1) % config.grad_acc_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            optimizer.zero_grad()
            ema.update(model, opt_step + 1)

            writer.add_scalar("train/tot", mean_tot_loss, opt_step)
            writer.add_scalar("train/mse_loss/A", mean_mse_loss, opt_step)
            writer.add_scalar("train/mse_loss/B", mean_mse_b_loss, opt_step)
            writer.add_scalar("train/orthonormal_loss",
                              mean_ortho_loss, opt_step)
            writer.add_scalar("train/triangular_up_loss",
                              mean_triu_loss, opt_step)
            writer.add_scalar("train/rank_loss", mean_rank_loss, opt_step)
            writer.add_scalar("train/factorization_loss",
                              mean_facto_loss, opt_step)
            writer.add_scalar("train/lr", schedule.get_last_lr()[0], opt_step)
            writer.flush()

            if (opt_step + 1) % config.ckpt_freq == 0:
                torch.save(model.state_dict(),
                           ckpt_dir / f"model_{opt_step + 1}")
                torch.save(optimizer.state_dict(),
                           ckpt_dir / f"optim_{opt_step + 1}")
                torch.save(scaler.state_dict(),
                           ckpt_dir / f"grad_scaler_{opt_step + 1}")
                ema.save(ckpt_dir / f"ema_{opt_step + 1}")

            opt_step += 1
            progress.update(1)

            mean_mse_loss = torch.zeros((1,), device=device)
            mean_ortho_loss = torch.zeros((1,), device=device)
            mean_triu_loss = torch.zeros((1,), device=device)
            mean_tot_loss = torch.zeros((1,), device=device)
            mean_rank_loss = torch.zeros((1,), device=device)
            mean_mse_b_loss = torch.zeros((1,), device=device)
            mean_facto_loss = torch.zeros((1,), device=device)

        step += 1
