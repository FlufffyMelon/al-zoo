from typing import Iterable

import torch
from torch.optim import Optimizer


class FIRE2(Optimizer):
    """PyTorch implementation of FIRE2.0 / ABC-FIRE.

    This optimizer mirrors the ASE FIRE2 update rules and is designed to work
    with externally-provided gradients (as done in the conformation optimizer
    flow where forces are predicted in a batched actor forward pass).
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        dt: float = 0.1,
        maxstep: float = 0.2,
        dtmax: float = 1.0,
        dtmin: float = 2e-3,
        Nmin: int = 20,
        finc: float = 1.1,
        fdec: float = 0.5,
        astart: float = 0.25,
        fa: float = 0.99,
        use_abc: bool = False,
    ):
        if dt <= 0.0:
            raise ValueError(f"Invalid dt: {dt}")
        if maxstep <= 0.0:
            raise ValueError(f"Invalid maxstep: {maxstep}")
        if dtmax <= 0.0 or dtmin <= 0.0:
            raise ValueError(f"Invalid dt bounds: dtmin={dtmin}, dtmax={dtmax}")
        if dtmin > dtmax:
            raise ValueError(f"dtmin must be <= dtmax, got {dtmin} > {dtmax}")
        if Nmin < 0:
            raise ValueError(f"Invalid Nmin: {Nmin}")
        if finc <= 0.0 or fdec <= 0.0:
            raise ValueError(f"Invalid time-step factors: finc={finc}, fdec={fdec}")
        if not 0.0 <= astart <= 1.0:
            raise ValueError(f"Invalid astart: {astart}")
        if not 0.0 <= fa <= 1.0:
            raise ValueError(f"Invalid fa: {fa}")

        defaults = dict(
            dt=dt,
            maxstep=maxstep,
            dtmax=dtmax,
            dtmin=dtmin,
            Nmin=Nmin,
            finc=finc,
            fdec=fdec,
            astart=astart,
            fa=fa,
            use_abc=use_abc,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _dot(xs, ys):
        return sum(torch.sum(x * y) for x, y in zip(xs, ys))

    @staticmethod
    def _norm(xs):
        return torch.sqrt(sum(torch.sum(x * x) for x in xs))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue

            state0 = self.state[params[0]]
            if len(state0) == 0:
                state0["dt"] = float(group["dt"])
                state0["a"] = float(group["astart"])
                state0["Nsteps"] = 0

            dt = state0["dt"]
            a = state0["a"]
            nsteps = state0["Nsteps"]

            forces = []
            velocities = []
            for p in params:
                st = self.state[p]
                if "velocity" not in st:
                    st["velocity"] = torch.zeros_like(p)
                velocities.append(st["velocity"])
                # PyTorch grads are dE/dx; FIRE2 operates on force = -dE/dx.
                forces.append(-p.grad)

            vf = self._dot(forces, velocities)
            if vf > 0.0:
                nsteps += 1
                if nsteps > group["Nmin"]:
                    dt = min(dt * group["finc"], group["dtmax"])
                    a *= group["fa"]
            else:
                nsteps = 0
                dt = max(dt * group["fdec"], group["dtmin"])
                a = group["astart"]

                for p, v in zip(params, velocities):
                    p.add_(v, alpha=-0.5 * dt)
                    v.zero_()

            for v, f in zip(velocities, forces):
                v.add_(f, alpha=dt)

            norm_f = self._norm(forces)
            norm_v = self._norm(velocities)
            if norm_f > 0.0 and norm_v > 0.0:
                if group["use_abc"]:
                    a = max(a, 1e-10)
                    abc_multiplier = 1.0 / (1.0 - (1.0 - a) ** (nsteps + 1))
                    force_scale = norm_v / norm_f
                    for v, f in zip(velocities, forces):
                        v.mul_(1.0 - a).add_(f, alpha=a * force_scale).mul_(
                            abc_multiplier
                        )

                    max_velocity = group["maxstep"] / dt
                    for v in velocities:
                        v.clamp_(-max_velocity, max_velocity)
                else:
                    force_scale = norm_v / norm_f
                    for v, f in zip(velocities, forces):
                        v.mul_(1.0 - a).add_(f, alpha=a * force_scale)

            dr = [dt * v for v in velocities]

            if not group["use_abc"]:
                norm_dr = self._norm(dr)
                if norm_dr > group["maxstep"]:
                    scale = group["maxstep"] / norm_dr
                    dr = [d * scale for d in dr]

            for p, d in zip(params, dr):
                p.add_(d)

            state0["dt"] = dt
            state0["a"] = a
            state0["Nsteps"] = nsteps

        return loss
