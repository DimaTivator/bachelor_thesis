import torch
from torch.optim import Optimizer

from .utils import *


@torch.no_grad()
def f(A, B, dA, dB, G_A, G_B, alpha, lambda_l2_A, lambda_l2_B, norm_ord, use_svd = False):
    # norm_term = torch.linalg.norm(dB @ A + B @ dA, ord=norm_ord)
    if norm_ord == 2:
        sigma, _, _ = top_singular_triplet_lora(A, B, dA, dB, iters=10, use_svd=use_svd)
        norm_term = sigma
    elif norm_ord == "fro":
        norm_term = torch.linalg.norm(dB @ A + B @ dA, ord=norm_ord)

    loss = (
        torch.trace(G_A.T @ dA)
        + torch.trace(G_B.T @ dB)
        + alpha * norm_term**2
        + lambda_l2_A * dA.pow(2).sum()
        + lambda_l2_B * dB.pow(2).sum()
    )

    return loss


@torch.no_grad()
def grad_dA_dB_2_norm_t(
    G_A: torch.Tensor,
    G_B: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    dA: torch.Tensor,
    dB: torch.Tensor,
    alpha: float,
    lambda_l2_A: float,
    lambda_l2_B: float,
    iters: int,
    use_svd: bool = False,
    num_vectors: int = 1,
):
    sigma, u, v = top_singular_triplet_lora(A, B, dA, dB, iters=iters, use_svd=use_svd, num_vectors=num_vectors)

    if use_svd:
        uvT = (u @ v.T) / float(num_vectors)
    else:
        uvT = torch.outer(u, v)  # u[:, None] @ v[None, :]
        
    grad_dA = G_A + 2.0 * alpha * sigma * (B.t() @ uvT) + 2.0 * lambda_l2_A * dA
    grad_dB = G_B + 2.0 * alpha * sigma * (uvT @ A.t()) + 2.0 * lambda_l2_B * dB
    return grad_dA, grad_dB


@torch.no_grad()
def grad_dA_dB_F_norm(
    G_A: torch.Tensor,
    G_B: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    dA: torch.Tensor,
    dB: torch.Tensor,
    alpha: float,
    lambda_l2_A: float,
    lambda_l2_B: float,
):
    X = dB @ A + B @ dA

    grad_dA = G_A + 2.0 * alpha * B.T @ X + 2.0 * lambda_l2_A * dA
    grad_dB = G_B + 2.0 * alpha * X @ A.T + 2.0 * lambda_l2_B * dB
    return grad_dA, grad_dB


class LoRANormGD(Optimizer):
    """
    Optimizer that, for each LoRA pair (A, B), performs gradient descent
    on

        f(ΔA, ΔB) = <G_A, ΔA> + <G_B, ΔB> + α ||ΔB A + B ΔA||_2^2

    using the custom gradient (power iteration + top singular vectors),
    then applies A <- A + ΔA, B <- B + ΔB.

    Each param group must contain exactly two tensors: [A, B].
    Shapes: A: (r, n), B: (m, r).
    """

    def __init__(
        self,
        params,
        norm_ord,
        use_momentum: bool = True,
        momentum_cf: float = 0.9,
        lr_inner: float = 1e-4,  # lr for LOCAL grad descent
        lr_A: float = 1e-3,  # lr for matrix A for GLOBAL grad descent
        lr_B: float = 1e-4,  # lr for matrix B for GLOBAL grad descent
        alpha = None,
        lr_A_scheduler=None,  # lr cheduler for lr_A
        lr_B_scheduler=None,  # lr cheduler for lr_B
        lambda_l2_A: float = 1e-3,  # L2 regularization coefficient for A
        lambda_l2_B: float = 1e-4,  # L2 regularization coefficient for B
        inner_steps: int = 1,  # the number of steps in inner GD
        power_iter_steps: int = 1,  # the number of steps in PI when computing spectral norm
        max_delta_norm: float = 1,  # max F-norm of steps dA, dB
        log_ns_gap: bool = False,  # log ||G_W - (dB * A + B * dA)||_F
        log_f_inner: bool = False,
        log_grads: bool = False,
        use_svd: bool = False,  # compute top singular value precisely via low rank SVD
        num_vectors: int = 1, 
    ):
        defaults = dict(
            norm_ord=norm_ord,
            lr_inner=lr_inner,
            lr_A=lr_A,
            lr_B=lr_B,
            alpha=(1 / lr_A + 1 / lr_B) / 2 if alpha is None else alpha,
            lambda_l2_A=lambda_l2_A,
            lambda_l2_B=lambda_l2_B,
            inner_steps=inner_steps,
            power_iter_steps=power_iter_steps,
            max_delta_norm=max_delta_norm,
            log_ns_gap=log_ns_gap,
            log_f_inner=log_f_inner,
            log_grads=log_grads,
        )
        self.last_logs = None

        self.use_momentum = use_momentum
        self.momentum_cf = momentum_cf

        self.use_svd = use_svd
        self.num_vectors = num_vectors

        self.lr_A_scheduler = lr_A_scheduler
        self.lr_B_scheduler = lr_B_scheduler
        self._sched_step = 0

        super().__init__(params, defaults)

        for g in self.param_groups:
            g.setdefault("base_lr_A", float(g["lr_A"]))
            g.setdefault("base_lr_B", float(g["lr_B"]))

    
    def _apply_scheduler_to_key(self, sched, key: str, step_idx: int, group_idx: int):
        if sched is None:
            return

        if callable(sched) and not hasattr(sched, "step"):
            base_key = "base_lr_A" if key == "lr_A" else "base_lr_B"
            base_lr = float(self.param_groups[group_idx].get(base_key, self.param_groups[group_idx][key]))

            try:
                new_lr = sched(step_idx, base_lr, group_idx)
            except TypeError:
                new_lr = sched(step_idx)

            self.param_groups[group_idx][key] = float(new_lr)
            return

        for g in self.param_groups:
            g["_saved_lr"] = g.get("lr", None)
            g["lr"] = float(g[key])

        sched.step()

        for g in self.param_groups:
            g[key] = float(g["lr"])
            saved = g.pop("_saved_lr")
            if saved is None:
                g.pop("lr", None)
            else:
                g["lr"] = saved


    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._sched_step += 1

        for gi in range(len(self.param_groups)):
            self._apply_scheduler_to_key(self.lr_A_scheduler, "lr_A", self._sched_step, gi)
            self._apply_scheduler_to_key(self.lr_B_scheduler, "lr_B", self._sched_step, gi)

        step_logs = []

        for group_idx, group in enumerate(self.param_groups):

            params = list(group["params"])
            if len(params) != 2:
                raise ValueError(
                    "Each param group for LoRANormGD must contain exactly "
                    "two tensors: [A, B]."
                )

            A, B = params  # A: (r, n), B: (m, r)

            if A.grad is None or B.grad is None:
                continue

            A32 = A.float()
            B32 = B.float()
            G_A32 = A.grad.float()
            G_B32 = B.grad.float()

            if self.use_momentum:
                stA = self.state[A]
                bufA = stA.get("momentum_buffer", None)
                if bufA is None:
                    bufA = torch.zeros_like(G_A32)
                bufA.mul_(self.momentum_cf).add_(G_A32, alpha=(1.0 - self.momentum_cf))
                stA["momentum_buffer"] = bufA
                G_A32 = bufA

                stB = self.state[B]
                bufB = stB.get("momentum_buffer", None)
                if bufB is None:
                    bufB = torch.zeros_like(G_B32)
                bufB.mul_(self.momentum_cf).add_(G_B32, alpha=(1.0 - self.momentum_cf))
                stB["momentum_buffer"] = bufB
                G_B32 = bufB

            W = group.get("W", None)
            G_W32 = None
            if W is not None:
                if getattr(W, "grad", None) is not None:
                    G_W32 = W.grad.float()
                else:
                    G_W32 = None

            # dA32 = -G_A32.clone()
            # dB32 = -G_B32.clone()

            dA32 = -group["lr_A"] * G_A32.clone()
            dB32 = -group["lr_B"] * G_B32.clone()

            if group["log_f_inner"]:
                f_losses = [
                    f(
                        A32,
                        B32,
                        dA32,
                        dB32,
                        G_A32,
                        G_B32,
                        group["alpha"],
                        group["lambda_l2_A"],
                        group["lambda_l2_B"],
                        group["norm_ord"],
                        use_svd=self.use_svd,
                    ).cpu()
                ]
            else:
                f_losses = None

            for _ in range(group["inner_steps"]):
                if group["norm_ord"] == 2:
                    grad_dA32, grad_dB32 = grad_dA_dB_2_norm_t(
                        G_A=G_A32,
                        G_B=G_B32,
                        A=A32,
                        B=B32,
                        dA=dA32,
                        dB=dB32,
                        alpha=group["alpha"],
                        lambda_l2_A=group["lambda_l2_A"],
                        lambda_l2_B=group["lambda_l2_B"],
                        iters=group["power_iter_steps"],
                        use_svd=self.use_svd,
                        num_vectors=self.num_vectors,
                    )

                elif group["norm_ord"] == "fro":
                    grad_dA32, grad_dB32 = grad_dA_dB_F_norm(
                        G_A=G_A32,
                        G_B=G_B32,
                        A=A32,
                        B=B32,
                        dA=dA32,
                        dB=dB32,
                        alpha=group["alpha"],
                        lambda_l2_A=group["lambda_l2_A"],
                        lambda_l2_B=group["lambda_l2_B"],
                    )
                else:
                    raise ValueError(f"Unsupported norm_ord: {group['norm_ord']}")

                dA32.add_(-group["lr_inner"] * grad_dA32)
                dB32.add_(-group["lr_inner"] * grad_dB32)

                if group["log_f_inner"]:
                    f_losses.append(
                        f(
                            A32,
                            B32,
                            dA32,
                            dB32,
                            G_A32,
                            G_B32,
                            group["alpha"],
                            group["lambda_l2_A"],
                            group["lambda_l2_B"],
                            group["norm_ord"],
                            use_svd=self.use_svd,
                        ).cpu()
                    )

            deltaW_lin32 = dB32 @ A32 + B32 @ dA32

            # ----------------------------
            # log ||NS(dL/dW) - (dB A + B dA)||_F
            # ----------------------------
            # ns_gap_fro = None
            # if group.get("log_ns_gap", False) and G_W32 is not None:
            #     ns_gw32 = zeropower_via_newtonschulz5(
            #         -G_W32,
            #         steps=group.get("ns_steps", 10),
            #         eps=group.get("ns_eps", 1e-7),
            #     ).float()

            #     Nn = ns_gw32 / (ns_gw32.norm("fro") + 1e-12)
            #     Dn = deltaW_lin32 / (deltaW_lin32.norm("fro") + 1e-12)
            #     ns_gap_fro = torch.linalg.norm(Nn - Dn, ord="fro").item()

            G_A32_ns = zeropower_via_newtonschulz5(
                -G_A32,
                steps=group.get("ns_steps", 10),
                eps=group.get("ns_eps", 1e-7),
            ).float()

            G_B32_ns = zeropower_via_newtonschulz5(
                -G_B32,
                steps=group.get("ns_steps", 10),
                eps=group.get("ns_eps", 1e-7),
            ).float()

            S_spec = None
            S_sgd = None
            S_muon = None
            if group.get("log_ns_gap", False) and G_W32 is not None:
                _, S_spec, _ = lowrank_update_top_svd(A32, B32, dA32, dB32, k=A.shape[0])
                _, S_sgd, _  = lowrank_update_top_svd(A32, B32, -group["lr_A"] * G_A32, -group["lr_B"] * G_B32, k=A.shape[0])
                _, S_muon, _ = lowrank_update_top_svd(A32, B32, -group["lr_A"] * G_A32_ns, -group["lr_B"] * G_B32_ns, k=A.shape[0])

            # clip updates by norm
            for D in (dA32, dB32):
                D_norm = D.norm()
                if D_norm > group["max_delta_norm"]:
                    D.mul_(group["max_delta_norm"] / D_norm)

            A.add_(dA32.to(A.dtype))
            B.add_(dB32.to(B.dtype))

            # A.add_(dA32.to(A.dtype), alpha=group["lr_A"])
            # B.add_(dB32.to(B.dtype), alpha=group["lr_B"])

            group_logs = {
                "group_idx": group_idx,
                "A_F_norm": A32.norm().item(),
                "B_F_norm": B32.norm().item(),
                "G_A_F_norm": G_A32.norm().item(),
                "G_B_F_norm": G_B32.norm().item(),
                "dA_F_norm": dA32.norm().item(),
                "dB_F_norm": dB32.norm().item(),
                "lr_A": group["lr_A"],
                "lr_B": group["lr_B"],
                "f_start": f_losses[0] if f_losses else None,
                "f_end": f_losses[-1] if f_losses else None,
                "f_losses": f_losses if f_losses else None,
                "A": A32.detach().cpu() if group.get("log_grads", None) else None,
                "B": B32.detach().cpu() if group.get("log_grads", None) else None,
                "G_A": G_A32.detach().cpu() if group.get("log_grads", None) else None,
                "G_B": G_B32.detach().cpu() if group.get("log_grads", None) else None,
                "singular_values_muon_upd": S_muon,
                "singular_values_spec_upd": S_spec,
                "singular_values_sgd_upd": S_sgd,
            }
            step_logs.append(group_logs)

        self.last_logs = step_logs
        return loss
