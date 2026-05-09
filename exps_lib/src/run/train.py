import os
import torch
import wandb
from tqdm import tqdm
import matplotlib.pyplot as plt


def _flatten_optimizer_params(optimizer):
    params = []
    for group in optimizer.param_groups:
        params.extend([p for p in group.get("params", []) if p is not None])
    return params


def train(config, model, optimizer, dataloader, tokenizer=None, compute_test_metric=None):
    model.train()
    losses = []
    logged_grads = []
    global_step = 0

    pbar = tqdm(total=config["steps"], desc="Training", leave=True)

    while global_step < config["steps"]:
        for step_in_epoch, batch in enumerate(dataloader):
            if global_step >= config["steps"]:
                break

            batch = {k: v.to("cuda") for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss
            loss = loss / config["grad_accum_steps"]
            loss.backward()

            if (step_in_epoch + 1) % config["grad_accum_steps"] == 0:
                if config.get("grad_clip_norm", None) and config["grad_clip_norm"] > 0:
                    torch.nn.utils.clip_grad_norm_(
                        _flatten_optimizer_params(optimizer),
                        config["grad_clip_norm"],
                    )
                optimizer.step()

                optimizer.zero_grad()
                global_step += 1
                pbar.update(1)

                loss_value = loss.item() * config["grad_accum_steps"]
                losses.append(loss_value)

                # --------------------------- logging ---------------------------

                if config["eval_every"] is not None and (global_step - 1) % config["eval_every"] == 0:
                    score = compute_test_metric(model, tokenizer, config["train_batch_size"] // 4)
                    if config["log_wandb"]:
                        wandb.log({"validation_score": score}, step=global_step)
                    else:
                        print("validation_score", score, "step:", global_step)
                    model.train()


                log_dict = {
                    "train/loss": loss_value,
                }

                if hasattr(optimizer, "last_logs") and optimizer.last_logs is not None:
                    layer_indices = [0, 15, 30, 45, 60, 75]

                    for idx in layer_indices:
                        if idx >= len(optimizer.last_logs):
                            continue

                        g = optimizer.last_logs[idx]
                        prefix = f"lora{idx}"

                        log_dict.update(
                            {
                                f"{prefix}/A_F_norm": g.get("A_F_norm", None),
                                f"{prefix}/B_F_norm": g.get("B_F_norm", None),
                                f"{prefix}/G_A_F_norm": g.get("G_A_F_norm", None),
                                f"{prefix}/G_B_F_norm": g.get("G_B_F_norm", None),
                                f"{prefix}/dA_F_norm": g.get("dA_F_norm", None),
                                f"{prefix}/dB_F_norm": g.get("dB_F_norm", None),
                                f"{prefix}/lr_A": g.get("lr_A", None),
                                f"{prefix}/lr_B": g.get("lr_B", None),
                                f"{prefix}/rho": g.get("rho", None),
                                f"{prefix}/f_start": g.get("f_start", None),
                                f"{prefix}/f_end": g.get("f_end", None),
                            }
                        )

                        s_spec = g.get("singular_values_spec_upd", None)
                        s_sgd = g.get("singular_values_sgd_upd", None)
                        s_muon = g.get("singular_values_muon_upd", None)

                        if s_spec is not None and s_sgd is not None and s_muon is not None:
                            for k in range(1, min(len(s_spec), len(s_sgd))):
                                log_dict[f"{prefix}/sv_ratio_{k}_over_0/spec"] = float(s_spec[k]) / float(s_spec[0])
                                log_dict[f"{prefix}/sv_ratio_{k}_over_0/sgd"]  = float(s_sgd[k])  / float(s_sgd[0])
                                log_dict[f"{prefix}/sv_ratio_{k}_over_0/muon"]  = float(s_muon[k])  / float(s_muon[0])

                        if g.get("f_losses", None) is not None:
                            fig, ax = plt.subplots()
                            ax.plot(g["f_losses"])
                            ax.set_xlabel("inner_step")
                            ax.set_ylabel("f")
                            ax.set_title(f"f_losses, step {global_step}, group {idx}")
                            ax.grid(True)

                            log_dict[f"{prefix}/f_losses_plot"] = wandb.Image(fig)
                            plt.close(fig)

                    ns_gap_fro_sum = None
                    if "ns_gap_fro" in g and g["ns_gap_fro"] is not None:
                        ns_gap_fro_sum = 0
                        for g in optimizer.last_logs:
                            if "ns_gap_fro" in g:
                                ns_gap_fro_sum += g["ns_gap_fro"] 

                if config["log_wandb"]:
                    wandb.log(log_dict, step=global_step)
                    if hasattr(optimizer, "last_logs") and optimizer.last_logs is not None and ns_gap_fro_sum:
                        wandb.log({"ns_gap_fro_sum": ns_gap_fro_sum}, step=global_step)
                else:
                    print(f"loss: {loss_value:.4f}, step: {global_step}")

                if config["log_grads"]:
                    logged_grads.append({"A": g["A"], "B": g["B"], "G_A": g["G_A"], "G_B": g["G_B"].detach().cpu()})

                # ---------------------------         ---------------------------

                pbar.set_postfix({"loss": f"{loss_value:.4f}", "step": global_step})

        if config["log_grads"]:
            torch.save(logged_grads, os.path.expanduser("~/LORA_LOGS/grads.pt"))

    return losses
