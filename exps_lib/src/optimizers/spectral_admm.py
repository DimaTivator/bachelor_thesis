import torch
from torch.optim import Optimizer
from typing import Union

from .utils import *


def randomized_svd(mat, rank, n_iter=2, oversample=5):
    m, n = mat.shape
    k = min(rank, m, n)

    l = k + oversample
    # Random Gaussian test matrix
    Omega = torch.randn((n, l), device=mat.device, dtype=mat.dtype)
    Y = mat @ Omega  # (m, l)

    # Subspace iterations (power method) to improve approximation
    for _ in range(n_iter):
        Y = mat @ (mat.t() @ Y)

    # Orthonormalize
    Q, _ = torch.linalg.qr(Y, mode="reduced")  # (m, l)

    # Project mat to the low-dim subspace
    B = Q.t() @ mat  # (l, n)

    # Small SVD on B
    Ub, S, Wt = torch.linalg.svd(B, full_matrices=False)  # Ub: (l,l), Wt: (l,n)

    U = Q @ Ub  # (m, l)

    return U[:, :k], S[:k], Wt[:k, :]


def _prox_spectral_sq(sigmas: torch.Tensor, tau: float) -> torch.Tensor:
    s = sigmas.clone()
    n = len(sigmas)

    for k in range(1, n + 1):
        # pool the top-k values: all equal to t_k
        t_k = sigmas[:k].sum() / (k + 2.0 * tau)
        t_k = max(t_k, 0.0)
        if k == n or t_k >= sigmas[k].item():
            s[:k] = t_k
            break

    return s


def _gram_pow_times_Y(Y: torch.Tensor, p_minus_1: int, use_left: bool):
    if use_left:
        G = Y @ Y.T
        Gpow = G
        for _ in range(p_minus_1 - 1):
            Gpow = Gpow @ G
        return Gpow @ Y
    else:
        H = Y.T @ Y
        Hpow = H
        for _ in range(p_minus_1 - 1):
            Hpow = Hpow @ H
        return Y @ Hpow


def _prox_schatten_relaxation(
    Z: torch.Tensor,
    tau: float,
    p: int = 2,
    steps: int = 3,
    eta: float = 0.5,
    mode: str = "explicit",
) -> torch.Tensor:
    if p == 1:
        return Z / (1.0 + 2.0 * tau)

    m, n = Z.shape
    use_left = m <= n

    if mode == "one_step":
        grad_term = _gram_pow_times_Y(Z, p - 1, use_left)
        Y = Z - (2.0 * p * tau) * grad_term
        z_norm = Z.norm()
        y_norm = Y.norm()
        if y_norm > z_norm and z_norm > 1e-12:
            Y = Y * (z_norm / y_norm)
        return Y

    c = Z.norm()
    if c < 1e-12:
        return Z

    Z_hat = Z / c
    tau_hat = tau * c.item() ** (2 * (p - 1))

    jacobian_bound = 2.0 * p * (2 * p - 1) * tau_hat
    eta_safe = min(eta, 1.8 / (jacobian_bound + 1e-8))
    eta_safe = max(eta_safe, 1e-3)

    Y = Z_hat.clone()
    for _ in range(steps):
        grad_term = _gram_pow_times_Y(Y, p - 1, use_left)
        target = Z_hat - (2.0 * p * tau_hat) * grad_term
        Y = (1.0 - eta_safe) * Y + eta_safe * target

    return Y * c


@torch.no_grad()
def f(A, B, dA, dB, G_A, G_B, alpha, lambda_l2_A, lambda_l2_B, norm_ord):
    # norm_term = torch.linalg.norm(dB @ A + B @ dA, ord=norm_ord)
    if norm_ord == 2:
        norm_term, _, _ = top_singular_triplet_lora(A, B, dA, dB, iters=10)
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
):
    sigma, u, v = top_singular_triplet_lora(A, B, dA, dB, iters=iters)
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


class LoRANormADMM(Optimizer):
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
        lr_A_scheduler=None,  # lr scheduler for lr_A
        lr_B_scheduler=None,  # lr scheduler for lr_B
        rho: Union[float, str] = 1,  # rho value in ADMM
        lambda_l2_A: float = 0,  # L2 regularization coefficient for A
        lambda_l2_B: float = 0,  # L2 regularization coefficient for B
        inner_steps: int = 1,  # the number of steps in inner GD
        power_iter_steps: int = 1,  # the number of steps in PI when computing spectral norm
        max_delta_norm: float = 1,  # max F-norm of steps dA, dB
        log_ns_gap: bool = False,  # log ||G_W - (dB * A + B * dA)||_F
        log_f_inner: bool = False,
        y_step: str = "power_iteration",  # proximal step for Y (power iteration (rank 1) / randomized SVD)
        y_svd_rank: int = 8,
        y_svd_n_iter: int = 2,
        y_svd_oversample: int = 2,
        y_relax_p: int = 2,
        y_relax_steps: int = 3,
        y_relax_eta: float = 0.5,
    ):
        defaults = dict(
            norm_ord=norm_ord,
            lr_inner=lr_inner,
            lr_A=lr_A,
            lr_B=lr_B,
            alpha=(1 / lr_A + 1 / lr_B) / 2 if not alpha else alpha,
            rho=rho,
            lambda_l2_A=lambda_l2_A,
            lambda_l2_B=lambda_l2_B,
            inner_steps=inner_steps,
            power_iter_steps=power_iter_steps,
            max_delta_norm=max_delta_norm,
            log_ns_gap=log_ns_gap,
            log_f_inner=log_f_inner,
            y_step=y_step,
            y_svd_rank=y_svd_rank,
            y_relax_p=y_relax_p,
            y_relax_steps=y_relax_steps,
            y_relax_eta=y_relax_eta,
            y_svd_n_iter=y_svd_n_iter,
            y_svd_oversample=y_svd_oversample,
        )
        self.last_logs = None

        self.use_momentum = use_momentum
        self.momentum_cf = momentum_cf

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
                    ).cpu()
                ]
            else:
                f_losses = None

            # initialize
            if group["rho"] == "auto":
                A_spec_norm = power_iteration_t(A32, 2)[0]
                B_spec_norm = power_iteration_t(B32, 2)[0]
                rho = 2 * group["alpha"] / (A_spec_norm ** 2 + B_spec_norm ** 2)
                # rho = group["alpha"]
            else:
                rho = float(group["rho"])

            lambda_k = torch.zeros((B.shape[0], A.shape[1]), device=A32.device)

            # sigma, u, v = power_iteration_t(dB32 @ A32 + B32 @ dA32, group["power_iter_steps"])
            # uvT = torch.outer(u, v)
            # shrink = rho / (rho + 2.0 * group["alpha"])
            # Y = (shrink * sigma) * uvT

            # Y = rho / (rho + 2.0 * group["alpha"]) * (dB32 @ A32 + B32 @ dA32)
            
            X0 = dB32 @ A32 + B32 @ dA32
            tau = group["alpha"] / rho

            if group["y_step"] == "power_iteration":
                sigma1, u1, v1 = power_iteration_t(X0, group["power_iter_steps"])
                s1 = sigma1 / (1.0 + 2.0 * tau)
                Y = X0 + (s1 - sigma1) * torch.outer(u1, v1)

            elif group["y_step"] == "randomized_svd":
                k = group.get("y_svd_rank", 8)
                U_k, S_k, Vt_k = randomized_svd(X0, k, n_iter=group["y_svd_n_iter"], oversample=group["y_svd_oversample"])
                S_new = _prox_spectral_sq(S_k, tau)
                Y = X0 + U_k @ torch.diag(S_new - S_k) @ Vt_k

            elif group["y_step"] == "relaxation":
                Y =  _prox_schatten_relaxation(
                    X0 - (1.0 / rho) * lambda_k,
                    tau=tau,
                    p=group.get("y_relax_p", 2),
                    steps=group.get("y_relax_steps", 3),
                    eta=group.get("y_relax_eta", 0.5),
                )
            
            else:
                raise ValueError(f"Unsupported y_step: {group['y_step']}")

            for _ in range(group["inner_steps"]):
                if group["norm_ord"] == 2:
                    C_k = Y + 1 / rho * lambda_k

                    eps = 1e-4 * (A32.pow(2).mean().sqrt() + 1e-12)
                    AAt = A32 @ A32.t() + eps * torch.eye(
                        A32.shape[0], device=A32.device, dtype=A32.dtype
                    )
                    BtB = B32.t() @ B32 + eps * torch.eye(
                        B32.shape[1], device=B32.device, dtype=B32.dtype
                    )

                    dA32 = torch.linalg.inv(BtB) @ (
                        B32.t() @ (C_k - dB32 @ A32) - 1 / rho * G_A32
                    )
                    dB32 = (
                        (C_k - B32 @ dA32) @ A32.t() - 1 / rho * G_B32
                    ) @ torch.linalg.inv(AAt)

                    X = dB32 @ A32 + B32 @ dA32
                    Z = X - (1.0 / rho) * lambda_k

                    tau = group["alpha"] / rho

                    if group["y_step"] == "power_iteration":
                        # --- Approach 1: power iteration for top-1 ---
                        sigma1, u1, v1 = power_iteration_t(Z, group["power_iter_steps"])
                        s1 = sigma1 / (1.0 + 2.0 * tau)
                        # Y = Z with only the top singular value shrunk
                        # Y = Z + (s1 - sigma1) * u1 @ v1^T
                        Y = Z + (s1 - sigma1) * torch.outer(u1, v1)

                    elif group["y_step"] == "randomized_svd":
                        # --- Approach 3: randomized SVD for top-k ---
                        U_k, S_k, Vt_k = randomized_svd(
                            Z, group["y_svd_rank"], n_iter=group["y_svd_n_iter"], oversample=group["y_svd_oversample"]
                        )
                        # S_k: top-k singular values of Z (descending)
                        # Apply proximal pooling to respect ordering constraint
                        S_new = _prox_spectral_sq(S_k, tau)
                        Y = Z + U_k @ torch.diag(S_new - S_k) @ Vt_k  # low-rank correction

                    elif group["y_step"] == "relaxation":
                        Y = _prox_schatten_relaxation(
                            Z,
                            tau=tau,
                            p=group.get("y_relax_p", 2),
                            steps=group.get("y_relax_steps", 3),
                            eta=group.get("y_relax_eta", 0.5),
                        )

                    else:
                        raise ValueError(f"Unsupported y_step: {group['y_step']}")

                    lambda_k = lambda_k + rho * (Y - X)

                else:
                    raise ValueError(f"Unsupported norm_ord: {group['norm_ord']}")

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
                        ).cpu()
                    )

            # ----------------------------
            # dW_lin = dB A + B dA and log its spectrum
            # ----------------------------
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
                steps=group.get("ns_steps", 5),
                eps=group.get("ns_eps", 1e-7),
            ).float()

            G_B32_ns = zeropower_via_newtonschulz5(
                -G_B32,
                steps=group.get("ns_steps", 5),
                eps=group.get("ns_eps", 1e-7),
            ).float()

            S_spec = None
            S_sgd = None
            S_muon = None
            if group.get("log_ns_gap", False) and G_W32 is not None:
                _, S_spec, _ = lowrank_update_top_svd(A32, B32, dA32, dB32, k=A.shape[0])
                _, S_sgd, _  = lowrank_update_top_svd(A32, B32, -group["lr_A"] * G_A32, -group["lr_B"] * G_B32, k=A.shape[0])
                _, S_muon, _ = lowrank_update_top_svd(A32, B32, -group["lr_A"] * G_A32_ns, -group["lr_B"] * G_B32_ns, k=A.shape[0])

            for D in (dA32, dB32):
                D_norm = D.norm()
                if D_norm > group["max_delta_norm"]:
                    D.mul_(group["max_delta_norm"] / D_norm)

            # A.add_(dA32.to(A.dtype), alpha=group["lr_A"])
            # B.add_(dB32.to(B.dtype), alpha=group["lr_B"])
            A.add_(dA32.to(A.dtype))
            B.add_(dB32.to(B.dtype))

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
                "rho": rho,
                "f_start": f_losses[0] if f_losses else None,
                "f_end": f_losses[-1] if f_losses else None,
                "f_losses": f_losses if f_losses else None,
                "singular_values_muon_upd": S_muon,
                "singular_values_spec_upd": S_spec,
                "singular_values_sgd_upd": S_sgd,
            }
            step_logs.append(group_logs)

        self.last_logs = step_logs
        return loss
