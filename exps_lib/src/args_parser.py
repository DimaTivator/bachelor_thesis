import argparse


def _csv_or_space_list(values):
    out = []
    for v in values:
        out.extend([x.strip() for x in v.split(",") if x.strip()])
    return out


def float_or_str(x: str):
    try:
        return float(x)
    except ValueError:
        return x


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Parse training config from CLI args.")

    # Core
    p.add_argument("--run-name", dest="run_name", type=str, default="UNNAMED")

    p.add_argument("--optimizer", type=str, default="SpectralGD")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dataset", type=str, default="gsm8k")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-wandb", dest="log_wandb", action="store_true", default=False)
    p.add_argument("--block-size", dest="block_size", type=int, default=512)
    p.add_argument("--save-to", dest="save_to", type=str, default=None)

    p.add_argument("--add-W", dest="add_W", action="store_true", default=False)

    p.add_argument("--lr-a", dest="lr_A", type=float, default=1e-2)
    p.add_argument("--lr-b", dest="lr_B", type=float, default=5e-3)
    p.add_argument("--lr-inner", dest="lr_inner", type=float, default=1e-2)
    p.add_argument("--loss-alpha", dest="alpha", type=float, default=None)

    # Adam
    p.add_argument("--adam-beta1", dest="adam_beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", dest="adam_beta2", type=float, default=0.999)
    p.add_argument("--adam-eps", dest="adam_eps", type=float, default=1e-8)
    p.add_argument("--weight-decay", dest="weight_decay", type=float, default=0.0)

    # RSVD initialization
    p.add_argument("--rsvd-init", dest="rsvd_init", action="store_true", default=False,
                   help="Run RSVD gradient-subspace initialization before training "
                        "(only for riemannian_adam / riemannian_sgd optimizers).")
    p.add_argument("--rsvd-q", dest="rsvd_q", type=int, default=2,
                   help="Number of power-iteration rounds for RSVD init (default 2). "
                        "Total forward/backward passes = 2*q + 1.")
    p.add_argument("--rsvd-scale", dest="rsvd_scale", type=float, default=0.0,
                   help="Scale for B_eff after RSVD init. "
                        "0 (default) = zero B, safe warm-start; "
                        "1 = full gradient-aligned init.")

    # Riemannian LoRA
    p.add_argument("--riemannian-momentum", dest="riemannian_momentum", type=float, default=0.9,
                   help="Momentum coefficient for RiemannianSGD (beta1 for RiemannianAdam "
                        "is controlled by --adam-beta1)")

    # Muon
    p.add_argument("--muon-momentum", dest="muon_momentum", type=float, default=0.95)
    p.add_argument("--muon-nesterov", dest="muon_nesterov", action="store_true", default=True)
    p.add_argument("--muon-no-nesterov", dest="muon_nesterov", action="store_false")
    p.add_argument("--muon-ns-steps", dest="muon_ns_steps", type=int, default=6)

    p.add_argument(
        "--use-momentum", dest="use_momentum", action="store_true", default=False
    )
    p.add_argument("--momentum-cf", dest="momentum_cf", type=float, default=0.9)
    p.add_argument(
        "--use-svd", dest="use_svd", action="store_true", default=False
    )
    p.add_argument("--num-vectors", dest="num_vectors", type=int, default=1)

    # LoRA-Pro (arxiv:2407.18242)
    p.add_argument("--lora-pro-eps-inv", dest="lora_pro_eps_inv", type=float, default=1e-6,
                   help="Regularization ε for (B^T B + ε I)^{-1} and (A A^T + ε I)^{-1} "
                        "in the LoRA-Pro gradient reconstruction and projection steps.")

    # LoRA-Rite (arxiv:2410.20625)
    p.add_argument("--lora-rite-beta1", dest="lora_rite_beta1", type=float, default=0.9)
    p.add_argument("--lora-rite-beta2", dest="lora_rite_beta2", type=float, default=0.999)
    p.add_argument("--lora-rite-eps", dest="lora_rite_eps", type=float, default=1e-6)
    p.add_argument("--lora-rite-clip", dest="lora_rite_clip", type=float, default=1.0,
                   help="Clip threshold for unmagnified gradient norm (0 = disabled)")
    p.add_argument("--lora-rite-cap", dest="lora_rite_cap", type=float, default=0.0,
                   help="Update capping threshold (0 = disabled)")
    p.add_argument("--lora-rite-skip", dest="lora_rite_skip", type=float, default=1.0,
                   help="Update skipping threshold (0 = disabled)")
    p.add_argument("--lora-rite-escape", dest="lora_rite_escape", action="store_true", default=False,
                   help="Enable escape mass term in preconditioner")
    p.add_argument("--lora-rite-balance", dest="lora_rite_balance", action="store_true", default=False,
                   help="Enable parameter balancing between A and B")

    p.add_argument("--lr-scheduler", dest="lr_scheduler", type=str, default=None)

    p.add_argument("--rho", type=float_or_str, default=10.0)
    
    p.add_argument("--y-step-admm", dest="y_step_admm", type=str, default="power_iteration")
    p.add_argument("--y-svd-rank", type=int, default=8)
    p.add_argument("--y-svd-n-iter", type=int, default=2)
    p.add_argument("--y-svd-oversample", type=int, default=2)

    p.add_argument("--y-relax-p", type=int, default=2)
    p.add_argument("--y-relax-steps", type=int, default=3)
    p.add_argument("--y-relax-eta", type=float, default=0.5)

    p.add_argument("--lambda-l2-a", dest="lambda_l2_A", type=float, default=0.0)
    p.add_argument("--lambda-l2-b", dest="lambda_l2_B", type=float, default=0.0)

    p.add_argument("--power-iter-steps", type=int, default=2)
    p.add_argument("--inner-steps", type=int, default=3)
    p.add_argument("--max-delta-norm", type=float, default=0.5)

    # Logging flags (default False, enable with flag)
    p.add_argument(
        "--log-ns-gap", dest="log_ns_gap", action="store_true", default=False
    )
    p.add_argument(
        "--log-f-inner", dest="log_f_inner", action="store_true", default=False
    )
    p.add_argument(
        "--log-grads", dest="log_grads", action="store_true", default=False
    )

    # Training
    p.add_argument("--train-batch-size", type=int, default=32)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--grad-clip-norm", dest="grad_clip_norm", type=float, default=None)

    # LoRA
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=16)

    # Accept: --lora-target-modules k_proj q_proj v_proj
    # or:     --lora-target-modules k_proj,q_proj,v_proj
    p.add_argument(
        "--lora-target-modules",
        nargs="+",
        type=str,
        default=["k_proj", "q_proj", "v_proj"],
        help="List of module names (space-separated) or comma-separated.",
    )

    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-init", type=str, default=None)
    p.add_argument(
        "--lora-bias",
        type=str,
        choices=["none", "all", "lora_only"],
        default="none",
    )

    return p


def parse_config(argv):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    lora_target_modules = _csv_or_space_list(args.lora_target_modules)

    config = {
        "run_name": args.run_name,
        "seed": args.seed,
        "optimizer": args.optimizer,
        "model": args.model,
        "dataset": args.dataset,
        "steps": args.steps,
        "block_size": args.block_size,
        "save_to": args.save_to,
        "add_W": args.add_W,
        "lr_A": args.lr_A,
        "lr_B": args.lr_B,
        "lr_inner": args.lr_inner,
        "use_momentum": args.use_momentum,
        "momentum_cf": args.momentum_cf,
        "use_svd": args.use_svd,
        "num_vectors": args.num_vectors,
        "lr_scheduler": args.lr_scheduler,
        "alpha": args.alpha,
        "adam_beta1": args.adam_beta1,
        "adam_beta2": args.adam_beta2,
        "adam_eps": args.adam_eps,
        "weight_decay": args.weight_decay,
        "lora_pro_eps_inv": args.lora_pro_eps_inv,
        "lora_rite_beta1": args.lora_rite_beta1,
        "lora_rite_beta2": args.lora_rite_beta2,
        "lora_rite_eps": args.lora_rite_eps,
        "lora_rite_clip": args.lora_rite_clip,
        "lora_rite_cap": args.lora_rite_cap,
        "lora_rite_skip": args.lora_rite_skip,
        "lora_rite_escape": args.lora_rite_escape,
        "lora_rite_balance": args.lora_rite_balance,
        "muon_momentum": args.muon_momentum,
        "muon_nesterov": args.muon_nesterov,
        "muon_ns_steps": args.muon_ns_steps,
        "rsvd_init": args.rsvd_init,
        "rsvd_q": args.rsvd_q,
        "rsvd_scale": args.rsvd_scale,
        "riemannian_momentum": args.riemannian_momentum,
        "rho": args.rho,
        "y_step_admm": args.y_step_admm,
        "y_svd_rank": args.y_svd_rank,
        "y_svd_n_iter": args.y_svd_n_iter,
        "y_svd_oversample": args.y_svd_oversample,
        "y_relax_p": args.y_relax_p,
        "y_relax_steps": args.y_relax_steps,
        "y_relax_eta": args.y_relax_eta,
        "lambda_l2_A": args.lambda_l2_A,
        "lambda_l2_B": args.lambda_l2_B,
        "power_iter_steps": args.power_iter_steps,
        "inner_steps": args.inner_steps,
        "max_delta_norm": args.max_delta_norm,
        "log_wandb": args.log_wandb,
        "log_ns_gap": args.log_ns_gap,
        "log_f_inner": args.log_f_inner,
        "log_grads": args.log_grads,
        "train_batch_size": args.train_batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "eval_every": args.eval_every,
        "grad_clip_norm": args.grad_clip_norm,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_target_modules": lora_target_modules,
        "lora_init": args.lora_init,
        "lora_dropout": args.lora_dropout,
        "lora_bias": args.lora_bias,
    }
    return config
