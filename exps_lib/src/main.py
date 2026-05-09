import sys
import time
import wandb
import torch
from datetime import date
from args_parser import parse_config
from peft import LoraConfig
from pathlib import Path

import run
import models
import optimizers
from data_pipelines import get_dataset_functions
from optimizers import schedulers


def save_torch_model(model, save_dir, filename) -> Path:
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    file_path = save_path / filename
    torch.save(model.state_dict(), file_path)
    return file_path


def main(config):
    _riemannian_opts = {"riemannian", "riemannian_adam", "riemannianadam",
                        "riemannian_sgd", "riemanniansgd"}
    _full_finetune_opts = {"muon_full", "sgd_full"}
    normalized_opt = config["optimizer"].strip().lower()

    print("Building model...\n")
    if normalized_opt in _full_finetune_opts:
        model, tokenizer = models.get_full_finetune_model(
            config["model"],
            config["lora_target_modules"],
        )
        param_groups = models.get_muon_full_param_groups(model, config["lora_target_modules"])
        print(f"Full fine-tuning ({normalized_opt}): {len(param_groups)} weight matrices unfrozen "
              f"({', '.join(sorted(set(config['lora_target_modules'])))})\n")
    else:
        lora_config = LoraConfig(
            r=config["lora_r"],
            lora_alpha=config["lora_alpha"],
            target_modules=config["lora_target_modules"],
            lora_dropout=config["lora_dropout"],
            init_lora_weights=config["lora_init"],
            bias=config["lora_bias"],
            task_type="CAUSAL_LM",
        )
        model, tokenizer = models.get_lora_model(
            config["model"], lora_config, to_float32=True, add_lora=config["steps"] > 0
        )

        if normalized_opt in _riemannian_opts:
            print("Applying Riemannian LoRA parametrization...\n")
            model = models.apply_riemannian_lora(
                model,
                r=config["lora_r"],
                lora_alpha=config["lora_alpha"],
                lora_dropout=config["lora_dropout"],
            )
            param_groups = models.get_riemannian_param_groups(model)
        else:
            param_groups = models.get_lora_param_groups(model, config["add_W"])

    print("Getting data...\n")
    get_train_dl, compute_test_metric = get_dataset_functions(config["dataset"])
    train_dataloader = get_train_dl(tokenizer, config)

    print("Creating scheduler...\n")
    if config["lr_scheduler"] == "linear":
        lrA_sched = schedulers.make_linear_warmup_decay(base_lr=config["lr_A"], total_steps=config["steps"], warmup_frac=0.1, min_lr=1e-5)
        lrB_sched = schedulers.make_linear_warmup_decay(base_lr=config["lr_B"], total_steps=config["steps"], warmup_frac=0.1, min_lr=1e-5)
        config["lr_A_scheduler"] = lrA_sched
        config["lr_B_scheduler"] = lrB_sched

    if config.get("rsvd_init", False) and normalized_opt not in _full_finetune_opts:
        if normalized_opt in _riemannian_opts:
            print("Running RSVD initialization...\n")
            models.rsvd_init(
                model,
                train_dataloader,
                q=config["rsvd_q"],
                device="cuda",
                scale=config["rsvd_scale"],
            )
        else:
            print("Running RSVD (LOI) initialization for standard LoRA...\n")
            models.rsvd_init_standard_lora(
                model,
                train_dataloader,
                q=config["rsvd_q"],
                device="cuda",
                scale=config["rsvd_scale"],
            )

    print("Creating optimizer...\n")
    optimizer = optimizers.OptimizersFabric.get_optimizer(param_groups, config)

    print("Training...\n")
    start = time.time()
    losses = run.train(
        config,
        model,
        optimizer, 
        train_dataloader, 
        tokenizer=tokenizer, 
        compute_test_metric=compute_test_metric
    )
    end = time.time()

    if config["steps"] > 0:
        if config["log_wandb"]:
            wandb.log({"avg_time_per_step": (end - start) / config["steps"]})
            wandb.log({"total_train_time": end - start})
        else:
            print({"avg_time_per_step": (end - start) / config["steps"]})
            print({"total_train_time": end - start})

    print("Computing Test metric...\n")
    test_metric = compute_test_metric(model, tokenizer, config["train_batch_size"] // 2)

    if config["log_wandb"]:
        wandb.log({"test_metric": test_metric})
    else:
        print(f"-------------- Results --------------")
        print(f"test_metric: {test_metric}")

        if len(losses) >= 100:
            avg_last_loss = sum(losses[-100:]) / 100
        else:
            avg_last_loss = sum(losses) / 100

        print(f"average last 100 steps loss: {avg_last_loss}")

    if config["save_to"] is not None:
        print("Saving...\n")
        res_path = save_torch_model(model, config["save_to"], config["run_name"])
        print(f"Model saved to {res_path}")


if __name__ == "__main__":
    print("Parsing arguments...\n")
    config = parse_config(sys.argv[1:])

    print(config)

    if config["log_wandb"]:
        wandb_run = wandb.init(
            entity="andrey",
            project="LoRA-Muon",
            name=f"{date.today().isoformat()}_{config['run_name']}",
            config=config,
        )

    main(config)

    if config["log_wandb"]:
        wandb_run.finish()
