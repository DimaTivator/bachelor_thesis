import torch
from torch.optim import Optimizer

from .utils import zeropower_via_newtonschulz5, power_iteration_t


class LoRAMuon(Optimizer):
    def __init__(
        self,
        params,
        lr_A: float = 1e-3,  # lr for matrix A for GLOBAL grad descent
        lr_B: float = 1e-4,  # lr for matrix B for GLOBAL grad descent
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 8,
        max_delta_norm: float = 1,  # max F-norm of steps dA, dB
        log_ns_gap: bool = False,  # log ||G_W - (dB * A + B * dA)||_F
    ):
        defaults = dict(
            lr_A=lr_A,
            lr_B=lr_B,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            max_delta_norm=max_delta_norm,
            log_ns_gap=log_ns_gap,
        )
        self.last_logs = None

        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        step_logs = []

        for group_idx, group in enumerate(self.param_groups):

            params = list(group["params"])
            if len(params) != 2:
                raise ValueError(
                    "Each param group for LoRASGD must contain exactly "
                    "two tensors: [A, B]."
                )

            A, B = params  # A: (r, n), B: (m, r)

            if A.grad is None or B.grad is None:
                continue

            A32 = A.float()
            B32 = B.float()
            G_A32 = A.grad.float()
            G_B32 = B.grad.float()

            stA = self.state[A]
            bufA = stA.get("momentum_buffer", None)
            if bufA is None:
                bufA = torch.zeros_like(G_A32)
            bufA.mul_(group["momentum"]).add_(G_A32)
            stA["momentum_buffer"] = bufA
            if group["nesterov"]:
                G_A32 = G_A32.add(bufA, alpha=group["momentum"])
            else:
                G_A32 = bufA

            stB = self.state[B]
            bufB = stB.get("momentum_buffer", None)
            if bufB is None:
                bufB = torch.zeros_like(G_B32)
            bufB.mul_(group["momentum"]).add_(G_B32)
            stB["momentum_buffer"] = bufB
            if group["nesterov"]:
                G_B32 = G_B32.add(bufB, alpha=group["momentum"])
            else:
                G_B32 = bufB

            W = group.get("W", None)
            G_W32 = None
            if W is not None:
                if getattr(W, "grad", None) is not None:
                    G_W32 = W.grad.float()
                else:
                    G_W32 = None

            dA32 = -group["lr_A"] * G_A32.clone()
            dB32 = -group["lr_B"] * G_B32.clone()

            dA32 = zeropower_via_newtonschulz5(dA32, group["ns_steps"]).float()
            dB32 = zeropower_via_newtonschulz5(dB32, group["ns_steps"]).float()

            deltaW_lin32 = dB32 @ A32 + B32 @ dA32

            # ----------------------------
            # log ||NS(dL/dW) - (dB A + B dA)||_F
            # ----------------------------
            ns_gap_fro = None
            if group.get("log_ns_gap", False) and G_W32 is not None:
                ns_gw32 = zeropower_via_newtonschulz5(
                    -G_W32,
                    steps=group.get("ns_steps", 10),
                    eps=group.get("ns_eps", 1e-7),
                ).float()

                Nn = ns_gw32 / (ns_gw32.norm("fro") + 1e-12)
                Dn = deltaW_lin32 / (deltaW_lin32.norm("fro") + 1e-12)
                ns_gap_fro = torch.linalg.norm(Nn - Dn, ord="fro").item()

            # clip updates by norm
            for D in (dA32, dB32):
                D_norm = D.norm()
                if D_norm > group["max_delta_norm"]:
                    D.mul_(group["max_delta_norm"] / D_norm)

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
                "ns_gap_fro": ns_gap_fro,
            }
            step_logs.append(group_logs)

        self.last_logs = step_logs
        return loss
