from functools import reduce
import time

import torch
from torch.optim import Optimizer

from .internal_coordinates import (
    build_internal_topology,
    internal_coordinates_from_topology,
    jacobian_b_matrix,
)


class LBFGSInternal(Optimizer):
    """L-BFGS in frozen redundant internal coordinates.

    The optimizer consumes Cartesian gradients (from forces) and transforms
    them into internal coordinates through the Wilson B-matrix pseudoinverse.
    """

    def __init__(
        self,
        params,
        lr=1.0,
        history_size=50,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        lambda_scale=1.25,
        fallback_radius=0.77,
        pinv_rcond=1e-8,
        jacobian_vectorize=False,
        debug_timing=False,
        debug_every=1,
        max_internal_iter=10,
        internal_dx_tol=1e-6,
        max_cart_step=0.2,
        internal_device="auto",
    ):
        defaults = dict(
            lr=lr,
            history_size=history_size,
            tolerance_grad=tolerance_grad,
            tolerance_change=tolerance_change,
            lambda_scale=lambda_scale,
            fallback_radius=fallback_radius,
            pinv_rcond=pinv_rcond,
            jacobian_vectorize=jacobian_vectorize,
            debug_timing=debug_timing,
            debug_every=debug_every,
            max_internal_iter=max_internal_iter,
            internal_dx_tol=internal_dx_tol,
            max_cart_step=max_cart_step,
            internal_device=internal_device,
        )
        super().__init__(params, defaults)

        if len(self.param_groups) != 1:
            raise ValueError("LBFGSInternal only supports one parameter group.")
        self._params = self.param_groups[0]["params"]
        self._numel_cache = None

    def _numel(self):
        if self._numel_cache is None:
            self._numel_cache = reduce(
                lambda total, p: total + p.numel(), self._params, 0
            )
        return self._numel_cache

    def _gather_flat_grad(self):
        views = []
        for p in self._params:
            if p.grad is None:
                view = p.new(p.numel()).zero_()
            else:
                view = p.grad.view(-1)
            views.append(view)
        return torch.cat(views, 0)

    def _gather_flat_param(self):
        return torch.cat([p.view(-1) for p in self._params], 0)

    def _set_flat_param(self, flat):
        offset = 0
        for p in self._params:
            n = p.numel()
            p.copy_(flat[offset : offset + n].view_as(p))
            offset += n

    @staticmethod
    def _two_loop_recursion(g_q, old_dirs, old_stps, ro, h_diag):
        q = g_q.neg()
        al = [None] * len(old_dirs)
        for i in range(len(old_dirs) - 1, -1, -1):
            al[i] = old_stps[i].dot(q) * ro[i]
            q.add_(old_dirs[i], alpha=-al[i])

        r = q * h_diag
        for i in range(len(old_dirs)):
            be_i = old_dirs[i].dot(r) * ro[i]
            r.add_(old_stps[i], alpha=al[i] - be_i)
        return r

    def _ensure_topology(self, x_flat, group):
        state = self.state[self._params[0]]
        if "topology" in state:
            return state["topology"]
        p0 = self._params[0]
        z = getattr(p0, "_atomic_numbers", None)
        topology = build_internal_topology(
            x=x_flat.view(-1, 3),
            atomic_numbers=z,
            lambda_scale=group["lambda_scale"],
            fallback_radius=group["fallback_radius"],
        )
        state["topology"] = topology
        return topology

    @staticmethod
    def _resolve_internal_device(group, param_device):
        internal_device = group.get("internal_device", "auto")
        if internal_device == "auto":
            if torch.cuda.is_available():
                return torch.device(f"cuda:{torch.cuda.current_device()}")
            return param_device
        return torch.device(internal_device)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise NotImplementedError("LBFGSInternal in this project is closure-free.")

        group = self.param_groups[0]
        tolerance_grad = group["tolerance_grad"]
        tolerance_change = group["tolerance_change"]
        lr = group["lr"]
        history_size = group["history_size"]
        debug_timing = bool(group.get("debug_timing", False))
        debug_every = int(group.get("debug_every", 1))
        state = self.state[self._params[0]]
        step_id = int(state.get("debug_step_id", 0)) + 1
        state["debug_step_id"] = step_id

        def _sync():
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass

        def _timer_start():
            _sync()
            return time.perf_counter()

        def _timer_end(t0):
            _sync()
            return time.perf_counter() - t0

        do_debug = debug_timing and (step_id % max(debug_every, 1) == 0)

        gx = self._gather_flat_grad()
        if gx.abs().max() <= tolerance_grad:
            if do_debug:
                print(
                    f"[LBFGSInternal] step={step_id} early-exit: |g_x|_inf={gx.abs().max().item():.3e}"
                )
            return None

        x0 = self._gather_flat_param()
        param_device = self._params[0].device
        internal_device = self._resolve_internal_device(group, param_device)
        if x0.device != internal_device:
            x0 = x0.to(internal_device)
            gx = gx.to(internal_device)

        if do_debug:
            print(
                f"[LBFGSInternal] step={step_id} device={internal_device} "
                f"n_dof={x0.numel()} jacobian_vectorize={group['jacobian_vectorize']}"
            )

        t_topo = _timer_start() if do_debug else None
        topology = self._ensure_topology(x0, group)
        if do_debug:
            dt = _timer_end(t_topo)
            print(
                f"[LBFGSInternal] step={step_id} topology "
                f"bonds={len(topology.bonds)} angles={len(topology.angles)} "
                f"dihedrals={len(topology.dihedrals)} dt={dt:.3f}s"
            )

        t_b0 = _timer_start() if do_debug else None
        b0 = jacobian_b_matrix(
            x0, topology, vectorize=group["jacobian_vectorize"]
        )
        if do_debug:
            dt = _timer_end(t_b0)
            print(f"[LBFGSInternal] step={step_id} jacobian B0 shape={tuple(b0.shape)} dt={dt:.3f}s")
        if b0.shape[0] == 0:
            # Fallback: no internals, do steepest-descent in Cartesian space.
            step_cart = -lr * gx
            step_norm = torch.linalg.norm(step_cart)
            if step_norm > group["max_cart_step"]:
                step_cart = step_cart * (group["max_cart_step"] / step_norm)
            x_new = x0 + step_cart
            if x_new.device != param_device:
                x_new = x_new.to(param_device)
            self._set_flat_param(x_new)
            return None

        # B = dq/dx has shape (M, 3N). For gradients (covectors), map via
        # g_q = (dx/dq)^T g_x = pinv(B^T) g_x, yielding shape (M,).
        t_gq = _timer_start() if do_debug else None
        g_q = torch.linalg.pinv(b0.T, rcond=group["pinv_rcond"]) @ gx
        if do_debug:
            dt = _timer_end(t_gq)
            print(
                f"[LBFGSInternal] step={step_id} g_q shape={tuple(g_q.shape)} "
                f"|g_q|_inf={g_q.abs().max().item():.3e} dt={dt:.3f}s"
            )

        old_dirs = state.get("old_dirs", [])
        old_stps = state.get("old_stps", [])
        ro = state.get("ro", [])
        h_diag = state.get("H_diag", 1.0)
        prev_g_q = state.get("prev_g_q", None)
        prev_s_q = state.get("prev_s_q", None)

        if prev_g_q is not None and prev_s_q is not None:
            y = g_q - prev_g_q
            s = prev_s_q
            ys = y.dot(s)
            if ys > 1e-10:
                if len(old_dirs) == history_size:
                    old_dirs.pop(0)
                    old_stps.pop(0)
                    ro.pop(0)
                old_dirs.append(y)
                old_stps.append(s)
                ro.append(1.0 / ys)
                yy = y.dot(y)
                if yy > 0:
                    h_diag = ys / yy

        if len(old_dirs) == 0:
            d_q = -g_q
        else:
            d_q = self._two_loop_recursion(g_q, old_dirs, old_stps, ro, h_diag)

        dq_target = lr * d_q
        if d_q.dot(g_q) > -tolerance_change:
            return None

        q0 = internal_coordinates_from_topology(x0, topology)
        xk = x0.clone()
        bt_total = 0.0
        bt_iters = 0
        for _ in range(group["max_internal_iter"]):
            bt_iters += 1
            t_bt = _timer_start() if do_debug else None
            qk = internal_coordinates_from_topology(xk, topology)
            bk = jacobian_b_matrix(
                xk, topology, vectorize=group["jacobian_vectorize"]
            )
            if bk.shape[0] == 0:
                break
            bk_pinv = torch.linalg.pinv(bk, rcond=group["pinv_rcond"])
            dqk = dq_target - (qk - q0)
            dx = bk_pinv @ dqk
            rms_dx = torch.sqrt(torch.mean(dx * dx))
            if do_debug:
                bt_total += _timer_end(t_bt)
            if rms_dx <= group["internal_dx_tol"]:
                break
            dx_norm = torch.linalg.norm(dx)
            if dx_norm > group["max_cart_step"]:
                dx = dx * (group["max_cart_step"] / dx_norm)
            xk = xk + dx

        if do_debug:
            print(
                f"[LBFGSInternal] step={step_id} backtransform_iters={bt_iters} "
                f"total_dt={bt_total:.3f}s"
            )

        x_set = xk if xk.device == param_device else xk.to(param_device)
        self._set_flat_param(x_set)

        q_new = internal_coordinates_from_topology(xk, topology)
        s_q = q_new - q0

        state["old_dirs"] = old_dirs
        state["old_stps"] = old_stps
        state["ro"] = ro
        state["H_diag"] = h_diag
        state["prev_g_q"] = g_q.detach().clone()
        state["prev_s_q"] = s_q.detach().clone()
        return None

