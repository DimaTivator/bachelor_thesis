import torch

from .lora_pro import LoRAPro
from .spectral_gd import LoRANormGD as SpectralGD
from .spectral_admm import LoRANormADMM as SpectralADMM
from .spectral_alternating import LoRANormAlternating as SpectralAlternating
from .spectral_cyclic import LoRANormCyclic as SpectralCyclic
from .sgd import LoRASGD
from .lora_muon import LoRAMuon
from .lora_adam import LoRAAdam
from .riemannian_lora import RiemannianLora, RiemannianSGD
from .muon import Muon
from .lora_rite import LoRARite


class OptimizersFabric:
    @staticmethod
    def _flatten_param_groups(params):
        if not params:
            return []
        if isinstance(params, dict):
            return list(params.get("params", []))
        if isinstance(params, (list, tuple)) and isinstance(params[0], dict):
            flat = []
            for group in params:
                flat.extend(list(group.get("params", [])))
            return flat
        return list(params)

    @staticmethod
    def _build_spectral_gd(params, config):
        return SpectralGD(
            params,
            norm_ord=2,
            use_momentum=config["use_momentum"],
            momentum_cf=config["momentum_cf"],
            lr_inner=config["lr_inner"],
            lr_A=config["lr_A"],
            lr_B=config["lr_B"],
            alpha=config["alpha"],
            lr_A_scheduler=config["lr_A_scheduler"],
            lr_B_scheduler=config["lr_B_scheduler"],
            lambda_l2_A=config["lambda_l2_A"],
            lambda_l2_B=config["lambda_l2_B"],
            inner_steps=config["inner_steps"],
            power_iter_steps=config["power_iter_steps"],
            max_delta_norm=config["max_delta_norm"],
            log_ns_gap=config["log_ns_gap"],
            log_f_inner=config["log_f_inner"],
            log_grads=config["log_grads"],
            use_svd=config["use_svd"],
            num_vectors=config["num_vectors"],
        )

    @staticmethod
    def _build_spectral_admm(params, config):
        return SpectralADMM(
            params,
            norm_ord=2,
            use_momentum=config["use_momentum"],
            momentum_cf=config["momentum_cf"],
            lr_inner=config["lr_inner"],
            lr_A=config["lr_A"],
            lr_B=config["lr_B"],
            rho=config["rho"],
            lr_A_scheduler=config["lr_A_scheduler"],
            lr_B_scheduler=config["lr_B_scheduler"],
            lambda_l2_A=config["lambda_l2_A"],
            lambda_l2_B=config["lambda_l2_B"],
            inner_steps=config["inner_steps"],
            power_iter_steps=config["power_iter_steps"],
            max_delta_norm=config["max_delta_norm"],
            log_ns_gap=config["log_ns_gap"],
            log_f_inner=config["log_f_inner"],
            y_step=config["y_step_admm"],
            y_svd_rank=config["y_svd_rank"],
            y_svd_n_iter=config["y_svd_n_iter"],
            y_svd_oversample=config["y_svd_oversample"],
            y_relax_p=config["y_relax_p"],
            y_relax_steps=config["y_relax_steps"],
            y_relax_eta=config["y_relax_eta"],            
        )

    @staticmethod
    def _build_spectral_alternating(params, config):
        return SpectralAlternating(
            params,
            lr_A=config["lr_A"],
            lr_B=config["lr_B"],
            alpha=config["alpha"],
            lr_A_scheduler=config["lr_A_scheduler"],
            lr_B_scheduler=config["lr_B_scheduler"],
            use_momentum=config["use_momentum"],
            momentum_cf=config["momentum_cf"],
            max_delta_norm=config["max_delta_norm"],
            log_ns_gap=config["log_ns_gap"],
            log_f_inner=config["log_f_inner"],
            log_grads=config["log_grads"],
        )

    @staticmethod
    def _build_spectral_cyclic(params, config):
        return SpectralCyclic(
            params,
            lr_A=config["lr_A"],
            lr_B=config["lr_B"],
            alpha=config["alpha"],
            lr_A_scheduler=config["lr_A_scheduler"],
            lr_B_scheduler=config["lr_B_scheduler"],
            use_momentum=config["use_momentum"],
            momentum_cf=config["momentum_cf"],
            rho=config["rho"],
            inner_steps=config["inner_steps"],
            power_iter_steps=config["power_iter_steps"],
            y_step=config["y_step_admm"],
            y_svd_rank=config["y_svd_rank"],
            y_svd_n_iter=config["y_svd_n_iter"],
            y_svd_oversample=config["y_svd_oversample"],
            y_relax_p=config["y_relax_p"],
            y_relax_steps=config["y_relax_steps"],
            y_relax_eta=config["y_relax_eta"],
            max_delta_norm=config["max_delta_norm"],
            log_ns_gap=config["log_ns_gap"],
            log_f_inner=config["log_f_inner"],
            log_grads=config["log_grads"],
        )

    @staticmethod
    def _build_lora_sgd(params, config):
        return LoRASGD(
            params,
            lr_A=config["lr_A"],
            lr_B=config["lr_B"],
            max_delta_norm=config["max_delta_norm"],
            log_ns_gap=config["log_ns_gap"],
        )

    @staticmethod
    def _build_lora_muon(params, config):
        return LoRAMuon(
            params=params,
            lr_A=config["lr_A"],
            lr_B=config["lr_B"],
            momentum=config["muon_momentum"],
            nesterov=config["muon_nesterov"],
            ns_steps=config["muon_ns_steps"],
            max_delta_norm=config["max_delta_norm"],
            log_ns_gap=config["log_ns_gap"],
        )

    @staticmethod
    def _build_lora_adam(params, config):
        return LoRAAdam(
            params,
            lr_A=config["lr_A"],
            lr_B=config["lr_B"],
            betas=(config["adam_beta1"], config["adam_beta2"]),
            eps=config["adam_eps"],
            weight_decay=config["weight_decay"],
            max_delta_norm=config["max_delta_norm"],
            log_ns_gap=config["log_ns_gap"],
        )

    @staticmethod
    def _build_riemannian_adam(params, config):
        return RiemannianLora(
            params,
            lr=config["lr_A"],
            betas=(config["adam_beta1"], config["adam_beta2"]),
        )

    @staticmethod
    def _build_riemannian_sgd(params, config):
        return RiemannianSGD(
            params,
            lr=config["lr_A"],
            momentum=config["riemannian_momentum"],
        )

    @staticmethod
    def _build_muon_full(params, config):
        # params is a flat list of weight tensors (one per target module layer)
        return Muon(
            muon_params=params,
            lr=config["lr_A"],
            momentum=config["muon_momentum"],
            nesterov=config["muon_nesterov"],
            ns_steps=config["muon_ns_steps"],
            max_delta_norm=config["max_delta_norm"],
        )

    @staticmethod
    def _build_lora_rite(params, config):
        # LoRA-Rite expects each param group to have {"params": [A, B]},
        # which is exactly what get_lora_param_groups returns.
        # lora_l_dim=0: A.weight (r, in) → moves dim 0 to last → (in, r)
        # lora_r_dim=-1: B.weight (out, r) → dim -1 already last → (out, r)
        return LoRARite(
            params,
            betas=(config["lora_rite_beta1"], config["lora_rite_beta2"]),
            eps=config["lora_rite_eps"],
            lr=config["lr_A"],
            clip_unmagnified_grad=config["lora_rite_clip"],
            update_capping=config["lora_rite_cap"],
            update_skipping=config["lora_rite_skip"],
            apply_escape=config["lora_rite_escape"],
            balance_param=config["lora_rite_balance"],
            weight_decay=config["weight_decay"],
            lora_l_dim=0,
            lora_r_dim=-1,
        )

    @staticmethod
    def _build_lora_pro(params, config):
        return LoRAPro(
            params,
            lr=config["lr_A"],
            betas=(config["adam_beta1"], config["adam_beta2"]),
            eps_adam=config["adam_eps"],
            eps_inv=config["lora_pro_eps_inv"],
            weight_decay=config["weight_decay"],
            max_delta_norm=config["max_delta_norm"],
            log_ns_gap=config["log_ns_gap"],
        )

    @staticmethod
    def _build_sgd_full(params, config):
        # params is a flat list of weight tensors (one per target module layer)
        return torch.optim.SGD(
            params,
            lr=config["lr_A"],
            momentum=config["momentum_cf"],
            nesterov=config["use_momentum"],  # nesterov requires momentum > 0
        )

    @staticmethod
    def get_optimizer(params, config):
        normalized = config["optimizer"].strip().lower()

        if normalized in {"spectralgd", "spectral_gd"}:
            return OptimizersFabric._build_spectral_gd(params, config)

        if normalized in {"spectraladmm", "spectral_admm"}:
            return OptimizersFabric._build_spectral_admm(params, config)

        if normalized in {"spectralalternating", "spectral_alternating"}:
            return OptimizersFabric._build_spectral_alternating(params, config)

        if normalized in {"spectralcyclic", "spectral_cyclic"}:
            return OptimizersFabric._build_spectral_cyclic(params, config)

        if normalized in {"lorasgd", "lora_sgd"}:
            return OptimizersFabric._build_lora_sgd(params, config)

        if normalized in {"loramuon", "lora_muon", "muon"}:
            return OptimizersFabric._build_lora_muon(params, config)

        if normalized == "adam" or normalized == "adamw":
            return OptimizersFabric._build_lora_adam(params, config)

        if normalized in {"riemannian", "riemannian_adam", "riemannianadam"}:
            return OptimizersFabric._build_riemannian_adam(params, config)

        if normalized in {"riemannian_sgd", "riemanniansgd"}:
            return OptimizersFabric._build_riemannian_sgd(params, config)

        if normalized in {"lorarite", "lora_rite"}:
            return OptimizersFabric._build_lora_rite(params, config)

        if normalized in {"lorapro", "lora_pro"}:
            return OptimizersFabric._build_lora_pro(params, config)

        if normalized == "muon_full":
            return OptimizersFabric._build_muon_full(params, config)

        if normalized == "sgd_full":
            return OptimizersFabric._build_sgd_full(params, config)

        raise ValueError(f"Unsupported optimizer {config['optimizer']}")
