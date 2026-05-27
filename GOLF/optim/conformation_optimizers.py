import asyncio
import collections
import logging
import multiprocessing as mp
import os
import time
from typing import List, Optional

import torch
import torch.nn as nn
from torch.optim import SGD, AdamW
from torch_geometric.data import Batch, Data
from tabulate import tabulate

from GOLF.optim import FIRE2, LBFGS, LBFGSInternal, Lion
from .geometric_tric import (
    activate_geometric_profiler,
    build_geometric_optimizer,
    forces_to_geometric_gradient_bohr,
    get_geometric_profiler_ms,
    reset_geometric_profiler,
)

try:  # Optional dependency
    import geometric.optimize as gt
    from geometric.nifty import bohr2ang
except Exception:  # pragma: no cover
    gt = None
    bohr2ang = None

OPTIMIZER_CLASSES = {
    "AdamW": AdamW,
    "SGD": SGD,
    "Lion": Lion,
    "FIRE2": FIRE2,
    "LBFGSInternal": LBFGSInternal,
}


class ConformationOptimizer(nn.Module):
    def __init__(
        self,
        n_parallel: int,
        optimizer: torch.optim.Optimizer,
    ):
        super().__init__()
        self.local_rank = int(os.environ["LOCAL_RANK"])
        self.n_parallel = n_parallel
        self.optimizer = optimizer

        self.optimizers: List[torch.optim.Optimizer] = []
        self.states: List[Data] = []

    def reset(self, initial_batch: Batch, indices: Optional[torch.Tensor] = None):
        if indices is None:
            indices = torch.arange(self.n_parallel)
        unpad_initial_states = initial_batch.to_data_list()
        for i, idx in enumerate(indices):
            self.states[idx] = unpad_initial_states[i].clone()
            self.states[idx].pos.requires_grad_(True)
            # Internal-coordinate optimizers may need atom types for topology.
            self.states[idx].pos._atomic_numbers = self.states[idx].z.detach().clone()
            self.optimizers[idx] = self.optimizer([self.states[idx].pos])

    def act(self, actor: nn.Module):
        # Save current positions
        prev_positions = [state.pos.detach().clone() for state in self.states]

        # Zero gradients
        for optimizer in self.optimizers:
            optimizer.zero_grad()

        # Compute forces and energies
        batch = Batch.from_data_list(self.states).to(self.local_rank)
        n_atoms = torch.tensor(
            [len(state.pos) for state in self.states], device=self.local_rank
        )
        output = actor(batch, train=True)
        # Detach all the nnp results
        for key in output.keys():
            output[key] = output[key].detach()

        # Split forces among states
        gradients = torch.split(-output['forces'], n_atoms.tolist())

        # Update states
        for idx, optimizer in enumerate(self.optimizers):
            state = self.states[idx]
            state.pos.grad = gradients[idx].to(self.local_rank)
            optimizer.step()

        # Calculate actions
        actions = [
            state.pos.detach() - prev_pos
            for state, prev_pos in zip(self.states, prev_positions)
        ]
        is_finite_action = [
            torch.isfinite(action).all().unsqueeze(0) for action in actions
        ]
        done = torch.zeros(
            len(self.optimizers), dtype=torch.bool, device=self.local_rank
        )

        return {
            "action": torch.cat(actions, dim=0),
            "done": done,
            "n_iter": torch.ones(len(actions)),
            "is_finite_action": torch.cat(is_finite_action),
            **output
        }

    def select_action(self, t):
        output = self.act(t)
        return {key: value.cpu().numpy() for key, value in output.items()}


class AsyncLBFGS:
    def __init__(
        self,
        state: Data,
        policy2optimizer_queue: asyncio.Queue,
        optimizer2policy_queue: asyncio.Queue,
        optimizer: LBFGS,
        grad_threshold: float,
    ):
        self.state = state
        self.state.pos.requires_grad_(True)
        self.policy2optimizer_queue = policy2optimizer_queue
        self.optimizer2policy_queue = optimizer2policy_queue
        self.optimizer = optimizer([self.state.pos])
        self.grad_threshold = grad_threshold
        self.energy = None
        self.forces = None
        self.n_iter = 0

    async def closure(self):
        self.optimizer.zero_grad()
        # Send current state to policy
        await self.optimizer2policy_queue.put(self.state)
        # Receive forces and energy from policy
        forces, energy = await self.policy2optimizer_queue.get()
        self.state.pos.grad = -forces

        # Record initial forces and energy
        if self.n_iter == 0:
            self.forces = forces.clone()
            self.energy = energy.clone()
        self.n_iter += 1

        return energy

    async def step(self):
        self.n_iter = 0
        previous_position = self.state.pos.detach().clone()
        # Perform optimization step
        await self.optimizer.step(self.closure)
        # Signal completion to policy
        await self.optimizer2policy_queue.put(None)

        # Check convergence
        max_grad_norm = self.optimizer._gather_flat_grad().abs().max()
        done = (max_grad_norm <= self.grad_threshold).unsqueeze(0)
        action = self.state.pos.detach() - previous_position
        is_finite_action = torch.isfinite(action).all().unsqueeze(0)

        return {
            "action": action,
            "energy": self.energy,
            "done": done,
            "is_finite_action": is_finite_action,
            "n_iter": torch.tensor([self.n_iter]),
            "forces": self.forces,
        }


class LBFGSConformationOptimizer(nn.Module):
    def __init__(
        self,
        n_parallel: int,
        optimizer: LBFGS,
        grad_threshold: float = 1e-5,
        lbfgs_device: str = "cuda",
    ):
        super().__init__()
        self.n_parallel = n_parallel
        self.grad_threshold = grad_threshold
        self.optimizer = optimizer
        self.lbfgs_device = torch.device(lbfgs_device)

        self.local_rank = int(os.environ["LOCAL_RANK"])

        # Initialize event loop
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

        # Create communication queues
        self.policy2optimizer_queues: List[asyncio.Queue] = [
            asyncio.Queue(maxsize=1) for _ in range(n_parallel)
        ]
        self.optimizer2policy_queues: List[asyncio.Queue] = [
            asyncio.Queue(maxsize=1) for _ in range(n_parallel)
        ]
        self.conformation_optimizers = [None] * self.n_parallel

    async def set_queues(self):
        self.policy2optimizer_queues = [
            asyncio.Queue(maxsize=1) for _ in range(self.n_parallel)
        ]
        self.optimizer2policy_queues = [
            asyncio.Queue(maxsize=1) for _ in range(self.n_parallel)
        ]

    def reset(self, initial_states, indices=None):
        if indices is None:
            indices = torch.arange(self.n_parallel)
        assert initial_states.num_graphs == len(indices)
        states_list = initial_states.to_data_list()

        for i, idx in enumerate(indices):
            state = states_list[i].clone().to(self.lbfgs_device)
            self.conformation_optimizers[idx] = AsyncLBFGS(
                state,
                self.policy2optimizer_queues[idx],
                self.optimizer2policy_queues[idx],
                self.optimizer,
                self.grad_threshold,
            )

    async def _act_task(self, actor: nn.Module):
        actor.eval()
        active_ids = set(range(len(self.conformation_optimizers)))
        while active_ids:
            # Collect states from optimizers
            individual_states = {}
            finished_ids = set()
            for idx in active_ids:
                state = await self.optimizer2policy_queues[idx].get()
                if state is None:
                    finished_ids.add(idx)
                else:
                    individual_states[idx] = state

            active_ids -= finished_ids
            if not individual_states:
                break

            # Batch states and compute forces and energies.
            # torch.no_grad() prevents gradient-graph allocation during inference,
            # which significantly reduces GPU memory pressure and avoids the
            # "CUDA error: unspecified launch failure" that stems from OOM in the
            # activations graph when the buffer holds thousands of conformations.
            batch = Batch.from_data_list(list(individual_states.values())).to(
                self.local_rank
            )
            with torch.no_grad():
                output = actor(batch)
            forces = (
                output["forces"]
                .detach()
                .split([state.num_nodes for state in individual_states.values()])
            )
            energies = output["energy"].detach().split(1)

            # Send forces and energies back to optimizers
            for idx, optimizer_idx in enumerate(individual_states.keys()):
                forces_i = forces[idx].to(self.lbfgs_device)
                energy_i = energies[idx].to(self.lbfgs_device)
                await self.policy2optimizer_queues[optimizer_idx].put(
                    (forces_i, energy_i)
                )

    async def _act_async(self, actor: nn.Module):
        optimizer_tasks = [
            optimizer.step() for optimizer in self.conformation_optimizers
        ]
        tasks = optimizer_tasks + [self._act_task(actor)]
        results = await asyncio.gather(*tasks)
        optimizer_results = results[:-1]  # Exclude _act_task result

        # Aggregate results
        aggregated = collections.defaultdict(list)
        for res in optimizer_results:
            for key, value in res.items():
                aggregated[key].append(value)

        return {key: torch.cat(values, dim=0) for key, values in aggregated.items()}

    def act(self, actor: nn.Module):
        return self.loop.run_until_complete(self._act_async(actor))

    def select_action(self, actor: nn.Module):
        output = self.act(actor)
        return {key: value.cpu() for key, value in output.items()}


def _geo_worker_main(cmd_queue, result_queue):
    """Persistent worker process that owns one geomeTRIC optimizer.

    Receives commands via *cmd_queue*, sends results via *result_queue*.
    All messages are tuples ``(tag, ...)``.  Responses always include
    ``(tag, X_bohr_copy, iteration, opt_state_int)``.

    If a command raises an exception the worker sends back
    ``("error", tag, traceback_str)`` so the main process can handle
    it instead of hanging on an empty queue.
    """
    opt = None
    engine = None

    while True:
        msg = cmd_queue.get()
        if msg is None:  # shutdown sentinel
            break

        tag = msg[0]

        try:
            if tag == "reset":
                _, xyz_np, z_np, params, coordsys = msg
                geo = build_geometric_optimizer(
                    xyz_angstrom=xyz_np,
                    atomic_numbers=z_np,
                    params=params,
                    coordsys=coordsys,
                )
                opt = geo.opt
                engine = geo.engine
                result_queue.put(
                    ("reset", opt.X.copy(), opt.Iteration, int(opt.state))
                )

            elif tag == "init":
                # calcEnergyForce + prepareFirstStep
                _, energy_f, grad_np = msg
                engine.set_spcalc(energy=energy_f, gradient=grad_np)
                opt.calcEnergyForce()
                opt.prepareFirstStep()
                result_queue.put(
                    ("init", opt.X.copy(), opt.Iteration, int(opt.state))
                )

            elif tag == "step":
                opt.step()
                result_queue.put(
                    ("step", opt.X.copy(), opt.Iteration, int(opt.state))
                )

            elif tag == "eval":
                # calcEnergyForce + evaluateStep
                _, energy_f, grad_np = msg
                engine.set_spcalc(energy=energy_f, gradient=grad_np)
                opt.calcEnergyForce()
                opt.evaluateStep()
                result_queue.put(
                    ("eval", opt.X.copy(), opt.Iteration, int(opt.state))
                )

        except Exception:
            import traceback
            tb = traceback.format_exc()
            result_queue.put(("error", tag, tb))


class GeomeTRICConformationOptimizer(nn.Module):
    """Batch-wise geomeTRIC optimizer with multiprocessing parallelism.

    Each conformation is optimized by a persistent **worker process** that
    owns its own geomeTRIC ``Optimizer`` instance.  CPU-heavy calls (``step``,
    ``evaluateStep``, ``prepareFirstStep``) run truly in parallel across
    processes, bypassing Python's GIL.

    NN evaluations are batched in the main process (single GPU forward pass)
    using a barrier pattern: all workers complete a phase, then the main
    process runs one batched NN call, then results are distributed back.
    """

    def __init__(
        self,
        n_parallel: int,
        coordsys: str = "tric",
        max_internal_iters_per_act: int = 1,
        grad_threshold: float = 1e-5,
        geometric_log_level: str = "WARNING",
        use_geometric_convergence: bool = True,
        trust: float = 0.1,
        tmax: float = 0.3,
        tmin: float = 1.0e-4,
        maxiter: int = 300,
        convergence_energy: float = 1e-6,
        convergence_grms: Optional[float] = None,
        convergence_gmax: Optional[float] = None,
        convergence_drms: float = 1.2e-3,
        convergence_dmax: float = 1.8e-3,
        hessian_epsilon: float = 1e-5,
        profile_geometric: bool = False,
        profile_every: int = 1,
    ):
        super().__init__()
        if gt is None:
            raise ImportError(
                "geomeTRIC is required for GeomeTRICConformationOptimizer. "
                "Install with `pip install geometric` (package name: geometric)."
            )
        if max_internal_iters_per_act < 1:
            raise ValueError(
                f"max_internal_iters_per_act must be >= 1, got {max_internal_iters_per_act}"
            )

        self.local_rank = int(os.environ["LOCAL_RANK"])
        self.n_parallel = n_parallel
        self.coordsys = coordsys
        self.max_internal_iters_per_act = int(max_internal_iters_per_act)
        self.grad_threshold = float(grad_threshold)
        self.use_geometric_convergence = bool(use_geometric_convergence)

        # geomeTRIC is quite chatty by default.
        level = getattr(logging, str(geometric_log_level).upper(), logging.WARNING)
        logging.getLogger("geometric").setLevel(level)
        logging.getLogger("geometric.nifty").setLevel(level)

        # geomeTRIC convergence thresholds tied to grad_threshold (epsilon).
        conv = float(grad_threshold) * float(bohr2ang)
        conv_grms = conv if convergence_grms is None else float(convergence_grms)
        conv_gmax = conv if convergence_gmax is None else float(convergence_gmax)

        self.params = gt.OptParams(
            coordsys=coordsys,
            trust=trust,
            tmax=tmax,
            tmin=tmin,
            maxiter=maxiter,
            convergence_energy=float(convergence_energy),
            convergence_grms=conv_grms,
            convergence_gmax=conv_gmax,
            convergence_drms=float(convergence_drms),
            convergence_dmax=float(convergence_dmax),
            epsilon=float(hessian_epsilon),
            verbose=0,
        )

        # Spawn persistent worker processes.
        ctx = mp.get_context("fork")
        self._cmd_qs: list = []
        self._res_qs: list = []
        self._procs: list = []
        for _ in range(n_parallel):
            cq = ctx.Queue()
            rq = ctx.Queue()
            p = ctx.Process(target=_geo_worker_main, args=(cq, rq), daemon=True)
            p.start()
            self._cmd_qs.append(cq)
            self._res_qs.append(rq)
            self._procs.append(p)

        # Main-process state tracking.
        self.states: List[Data] = [None] * n_parallel  # type: ignore[list-item]
        self._initialized: List[bool] = [False] * n_parallel
        self._worker_X: list = [None] * n_parallel       # numpy, Bohr
        self._worker_iter: List[int] = [0] * n_parallel
        self._worker_state: List[int] = [0] * n_parallel  # OPT_STATE ints
        self._last_energy: List[Optional[torch.Tensor]] = [None] * n_parallel
        self._last_forces: List[Optional[torch.Tensor]] = [None] * n_parallel
        self._user_converged: List[bool] = [False] * n_parallel

        self.profile_geometric = bool(profile_geometric)
        self.profile_every = max(1, int(profile_every))
        self._profile_act_index = 0

    def _shutdown_workers(self):
        for cq in self._cmd_qs:
            try:
                cq.put(None)
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()

    def __del__(self):
        self._shutdown_workers()

    # --------------------------------------------------------------------- #
    # Helpers
    # --------------------------------------------------------------------- #
    def _send(self, idx, cmd):
        self._cmd_qs[idx].put(cmd)

    def _recv(self, idx):
        """Receive a response from worker *idx* and update tracked state.

        If the worker reported an error, log a warning and mark the
        conformation as FAILED so the main loop skips it gracefully.
        """
        resp = self._res_qs[idx].get()
        if resp[0] == "error":
            _, failed_tag, tb_str = resp
            logging.getLogger("geometric").warning(
                "Worker %d failed during '%s':\n%s", idx, failed_tag, tb_str
            )
            # Mark as FAILED so act() will skip this conformation.
            self._worker_state[idx] = int(gt.OPT_STATE.FAILED)
            return
        _, X, iteration, state_int = resp
        self._worker_X[idx] = X
        self._worker_iter[idx] = iteration
        self._worker_state[idx] = state_int

    def _batch_nn_eval(self, actor, idxs):
        """Run batched NN inference for *idxs*.  Returns ``{idx: (energy_float, grad_np)}``."""
        data_list: List[Data] = []
        n_atoms: List[int] = []
        for idx in idxs:
            pos_ang = torch.tensor(
                self._worker_X[idx].reshape(-1, 3) * bohr2ang,
                dtype=self.states[idx].pos.dtype,
                device=self.states[idx].pos.device,
            ).detach()
            st = self.states[idx].clone()
            st.pos = pos_ang
            data_list.append(st)
            n_atoms.append(st.num_nodes)
            self.states[idx].pos = pos_ang

        batch = Batch.from_data_list(data_list).to(self.local_rank)
        with torch.no_grad():
            output = actor(batch)

        forces = output["forces"].detach()
        energies = output["energy"].detach()
        split_f = forces.split(n_atoms, dim=0)
        split_e = energies.split(1, dim=0)

        results = {}
        for j, idx in enumerate(idxs):
            f = split_f[j]
            e = split_e[j]
            self._last_forces[idx] = f
            self._last_energy[idx] = e
            grad_bohr = forces_to_geometric_gradient_bohr(f.cpu().numpy())
            results[idx] = (float(e.squeeze().item()), grad_bohr)
        return results

    # --------------------------------------------------------------------- #
    # Reset
    # --------------------------------------------------------------------- #
    def reset(self, initial_batch: Batch, indices: Optional[torch.Tensor] = None):
        if indices is None:
            indices = torch.arange(self.n_parallel)
        states_list = initial_batch.to_data_list()

        # Send reset commands to workers (all start building optimizers in parallel).
        for i, idx in enumerate(indices):
            idx = int(idx)
            state = states_list[i].clone()
            state.pos._atomic_numbers = state.z.detach().clone()
            self.states[idx] = state

            self._send(idx, (
                "reset",
                state.pos.detach().cpu().numpy(),
                state.z.detach().cpu().numpy(),
                self.params,
                self.coordsys,
            ))
            self._initialized[idx] = False
            self._last_energy[idx] = None
            self._last_forces[idx] = None
            self._user_converged[idx] = False

        # Collect responses (workers build optimizers in parallel).
        for i, idx in enumerate(indices):
            self._recv(int(idx))

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def act(self, actor: nn.Module):
        prev_positions = [state.pos.detach().clone() for state in self.states]
        start_iters = list(self._worker_iter)

        profile = self.profile_geometric
        timings = {}

        # --- Initialization phase (first call after reset) ---
        init_idxs = [i for i in range(self.n_parallel) if not self._initialized[i]]
        if init_idxs:
            if profile:
                t0 = time.perf_counter()
            nn_res = self._batch_nn_eval(actor, init_idxs)
            if profile:
                timings["nn_init"] = (time.perf_counter() - t0) * 1000.0
                t0 = time.perf_counter()
            # Send init commands (workers run prepareFirstStep in parallel).
            for idx in init_idxs:
                energy, grad = nn_res[idx]
                self._send(idx, ("init", energy, grad))
            for idx in init_idxs:
                self._recv(idx)
                self._initialized[idx] = True
            if profile:
                timings["prepareFirstStep"] = (time.perf_counter() - t0) * 1000.0

        # --- Internal iterations ---
        step_ms = 0.0
        nn_eval_ms = 0.0
        eval_step_ms = 0.0

        for _ in range(self.max_internal_iters_per_act):
            active = [
                i for i in range(self.n_parallel)
                if not self._user_converged[i]
                and self._worker_state[i] not in (
                    int(gt.OPT_STATE.CONVERGED), int(gt.OPT_STATE.FAILED),
                )
            ]
            if not active:
                break

            # Step phase — all workers run step() in parallel.
            if profile:
                t0 = time.perf_counter()
            for idx in active:
                self._send(idx, ("step",))
            for idx in active:
                self._recv(idx)
            if profile:
                step_ms += (time.perf_counter() - t0) * 1000.0

            # Eval phase — batch NN, then workers run evaluateStep in parallel.
            need_eval = [
                idx for idx in active
                if self._worker_state[idx] == int(gt.OPT_STATE.NEEDS_EVALUATION)
            ]
            if need_eval:
                if profile:
                    t0 = time.perf_counter()
                nn_res = self._batch_nn_eval(actor, need_eval)
                if profile:
                    nn_eval_ms += (time.perf_counter() - t0) * 1000.0
                    t0 = time.perf_counter()
                for idx in need_eval:
                    energy, grad = nn_res[idx]
                    self._send(idx, ("eval", energy, grad))
                for idx in need_eval:
                    self._recv(idx)
                if profile:
                    eval_step_ms += (time.perf_counter() - t0) * 1000.0

            # Convergence check.
            for idx in active:
                f = self._last_forces[idx]
                if f is not None and f.abs().max().item() <= self.grad_threshold:
                    self._user_converged[idx] = True

        if profile:
            timings["step_parallel"] = step_ms
            timings["nn_eval"] = nn_eval_ms
            timings["evaluateStep_parallel"] = eval_step_ms

        # --- Profiling output ---
        if profile:
            self._profile_act_index += 1
            if self._profile_act_index % self.profile_every == 0:
                rows = [
                    ["step (parallel)", timings.get("step_parallel", 0.0)],
                    ["nn_eval (batched)", timings.get("nn_eval", 0.0)],
                    ["evaluateStep (parallel)", timings.get("evaluateStep_parallel", 0.0)],
                    ["nn_init (batched)", timings.get("nn_init", 0.0)],
                    ["prepareFirstStep (parallel)", timings.get("prepareFirstStep", 0.0)],
                ]
                table = tabulate(
                    rows,
                    headers=["phase", "wall ms"],
                    tablefmt="github",
                    floatfmt=".2f",
                )
                print(
                    f"[GeomeTRIC parallel profile] act={self._profile_act_index}\n"
                    f"{table}"
                )

        # --- Sync final positions ---
        for idx in range(self.n_parallel):
            if self._worker_X[idx] is not None:
                pos_ang = torch.tensor(
                    self._worker_X[idx].reshape(-1, 3) * bohr2ang,
                    dtype=self.states[idx].pos.dtype,
                    device=self.states[idx].pos.device,
                ).detach()
                self.states[idx].pos = pos_ang

        # --- Assemble output ---
        actions = [
            state.pos.detach() - prev_pos
            for state, prev_pos in zip(self.states, prev_positions)
        ]
        is_finite_action = [
            torch.isfinite(a).all().unsqueeze(0) for a in actions
        ]

        done_list = []
        for idx in range(self.n_parallel):
            if self._user_converged[idx]:
                done_list.append(True)
            elif self._worker_state[idx] in (
                int(gt.OPT_STATE.CONVERGED), int(gt.OPT_STATE.FAILED),
            ):
                done_list.append(True)
            elif self.use_geometric_convergence:
                done_list.append(False)
            else:
                f = self._last_forces[idx]
                done_list.append(
                    False if f is None
                    else bool(f.abs().max().item() <= self.grad_threshold)
                )

        done = torch.tensor(done_list, dtype=torch.bool, device=self.local_rank)
        n_iter = torch.tensor(
            [self._worker_iter[i] - start_iters[i] for i in range(self.n_parallel)],
            dtype=torch.float32,
            device=self.local_rank,
        )
        energies = torch.cat([
            e if e is not None else torch.zeros((1, 1), device=self.local_rank)
            for e in self._last_energy
        ], dim=0)
        forces_out = torch.cat([
            f if f is not None
            else torch.zeros((s.num_nodes, 3), device=self.local_rank)
            for s, f in zip(self.states, self._last_forces)
        ], dim=0)

        return {
            "action": torch.cat(actions, dim=0),
            "done": done,
            "n_iter": n_iter,
            "is_finite_action": torch.cat(is_finite_action),
            "energy": energies,
            "forces": forces_out,
        }

    def select_action(self, actor: nn.Module):
        output = self.act(actor)
        return {key: value.cpu() for key, value in output.items()}


class GeomeTRICConformationOptimizerSequential(nn.Module):
    """Sequential (non-async) geomeTRIC optimizer — kept for benchmarking.

    Identical logic to the original implementation before async parallelism was
    added.  Use this to measure the baseline wall-clock time and compare it
    against :class:`GeomeTRICConformationOptimizer`.
    """

    def __init__(
        self,
        n_parallel: int,
        coordsys: str = "tric",
        max_internal_iters_per_act: int = 1,
        grad_threshold: float = 1e-5,
        geometric_log_level: str = "WARNING",
        use_geometric_convergence: bool = True,
        trust: float = 0.1,
        tmax: float = 0.3,
        tmin: float = 1.0e-4,
        maxiter: int = 300,
        convergence_energy: float = 1e-6,
        convergence_grms: Optional[float] = None,
        convergence_gmax: Optional[float] = None,
        convergence_drms: float = 1.2e-3,
        convergence_dmax: float = 1.8e-3,
        hessian_epsilon: float = 1e-5,
        profile_geometric: bool = False,
        profile_every: int = 1,
    ):
        super().__init__()
        if gt is None:
            raise ImportError(
                "geomeTRIC is required for GeomeTRICConformationOptimizerSequential. "
                "Install with `pip install geometric` (package name: geometric)."
            )
        if max_internal_iters_per_act < 1:
            raise ValueError(
                f"max_internal_iters_per_act must be >= 1, got {max_internal_iters_per_act}"
            )

        self.local_rank = int(os.environ["LOCAL_RANK"])
        self.n_parallel = n_parallel
        self.coordsys = coordsys
        self.max_internal_iters_per_act = int(max_internal_iters_per_act)
        self.grad_threshold = float(grad_threshold)
        self.use_geometric_convergence = bool(use_geometric_convergence)

        level = getattr(logging, str(geometric_log_level).upper(), logging.WARNING)
        logging.getLogger("geometric").setLevel(level)
        logging.getLogger("geometric.nifty").setLevel(level)

        conv = float(grad_threshold) * float(bohr2ang)
        conv_grms = conv if convergence_grms is None else float(convergence_grms)
        conv_gmax = conv if convergence_gmax is None else float(convergence_gmax)

        self.params = gt.OptParams(
            coordsys=coordsys,
            trust=trust,
            tmax=tmax,
            tmin=tmin,
            maxiter=maxiter,
            convergence_energy=float(convergence_energy),
            convergence_grms=conv_grms,
            convergence_gmax=conv_gmax,
            convergence_drms=float(convergence_drms),
            convergence_dmax=float(convergence_dmax),
            epsilon=float(hessian_epsilon),
            verbose=0,
        )

        self.states: List[Data] = [None] * self.n_parallel
        self._opts: List["gt.Optimizer"] = [None] * self.n_parallel
        self._engines = [None] * self.n_parallel
        self._initialized: List[bool] = [False] * self.n_parallel
        self._last_energy: List[Optional[torch.Tensor]] = [None] * self.n_parallel
        self._last_forces: List[Optional[torch.Tensor]] = [None] * self.n_parallel
        self._user_converged: List[bool] = [False] * self.n_parallel

        self.profile_geometric = bool(profile_geometric)
        self.profile_every = max(1, int(profile_every))
        self._profile_act_index = 0
        if self.profile_geometric:
            activate_geometric_profiler()

    def reset(self, initial_batch: Batch, indices: Optional[torch.Tensor] = None):
        if indices is None:
            indices = torch.arange(self.n_parallel)
        states_list = initial_batch.to_data_list()
        for i, idx in enumerate(indices):
            idx = int(idx)
            state = states_list[i].clone()
            state.pos._atomic_numbers = state.z.detach().clone()
            self.states[idx] = state

            geo = build_geometric_optimizer(
                xyz_angstrom=state.pos.detach().cpu().numpy(),
                atomic_numbers=state.z.detach().cpu().numpy(),
                params=self.params,
                coordsys=self.coordsys,
            )
            self._opts[idx] = geo.opt
            self._engines[idx] = geo.engine
            self._initialized[idx] = False
            self._last_energy[idx] = None
            self._last_forces[idx] = None
            self._user_converged[idx] = False

    def _prefill_and_calc_energy_force(self, actor: nn.Module, idxs: List[int]):
        if not idxs:
            return

        data_list: List[Data] = []
        n_atoms: List[int] = []
        for idx in idxs:
            opt = self._opts[idx]
            pos_ang = torch.tensor(
                opt.X.reshape(-1, 3) * bohr2ang,
                dtype=self.states[idx].pos.dtype,
                device=self.states[idx].pos.device,
            ).detach()
            st = self.states[idx].clone()
            st.pos = pos_ang
            data_list.append(st)
            n_atoms.append(st.num_nodes)
            self.states[idx].pos = pos_ang

        batch = Batch.from_data_list(data_list).to(self.local_rank)
        actor_ms = 0.0
        calc_ms = 0.0
        if self.profile_geometric:
            t0 = time.perf_counter()
        with torch.no_grad():
            output = actor(batch)
        if self.profile_geometric:
            actor_ms = (time.perf_counter() - t0) * 1000.0

        forces = output["forces"].detach()
        energies = output["energy"].detach()
        split_forces = forces.split(n_atoms, dim=0)
        split_energies = energies.split(1, dim=0)

        for j, idx in enumerate(idxs):
            f_j = split_forces[j]
            e_j = split_energies[j]
            self._last_forces[idx] = f_j
            self._last_energy[idx] = e_j
            grad_bohr = forces_to_geometric_gradient_bohr(f_j.detach().cpu().numpy())
            self._engines[idx].set_spcalc(
                energy=float(e_j.squeeze().item()),
                gradient=grad_bohr,
            )
            if self.profile_geometric:
                t0 = time.perf_counter()
            self._opts[idx].calcEnergyForce()
            if self.profile_geometric:
                calc_ms += (time.perf_counter() - t0) * 1000.0

        if self.profile_geometric:
            self._profile_acc_nn_actor += actor_ms
            self._profile_acc_nn_calc += calc_ms

    def act(self, actor: nn.Module):
        prev_positions = [state.pos.detach().clone() for state in self.states]
        start_iters = [opt.Iteration for opt in self._opts]

        if self.profile_geometric:
            self._profile_acc_nn_actor = 0.0
            self._profile_acc_nn_calc = 0.0
            reset_geometric_profiler()

        init_idxs = [i for i, ok in enumerate(self._initialized) if not ok]
        prepare_ms = 0.0
        if init_idxs:
            self._prefill_and_calc_energy_force(actor, init_idxs)
            for idx in init_idxs:
                if self.profile_geometric:
                    t0 = time.perf_counter()
                self._opts[idx].prepareFirstStep()
                if self.profile_geometric:
                    prepare_ms += (time.perf_counter() - t0) * 1000.0
                self._initialized[idx] = True

        for _ in range(self.max_internal_iters_per_act):
            active = [
                i
                for i, opt in enumerate(self._opts)
                if (not self._user_converged[i])
                and opt.state not in [gt.OPT_STATE.CONVERGED, gt.OPT_STATE.FAILED]
            ]
            if not active:
                break

            for idx in active:
                self._opts[idx].step()

            need_eval = [
                idx for idx in active
                if self._opts[idx].state == gt.OPT_STATE.NEEDS_EVALUATION
            ]
            if need_eval:
                self._prefill_and_calc_energy_force(actor, need_eval)
                for idx in need_eval:
                    self._opts[idx].evaluateStep()

            for idx in active:
                f = self._last_forces[idx]
                if f is not None and f.abs().max().item() <= self.grad_threshold:
                    self._user_converged[idx] = True

        if self.profile_geometric:
            self._profile_act_index += 1
            if self._profile_act_index % self.profile_every == 0:
                geo = get_geometric_profiler_ms()
                rows = [
                    ["nn_actor", self._profile_acc_nn_actor],
                    ["nn_calcEnergyForce", self._profile_acc_nn_calc],
                    ["prepareFirstStep", prepare_ms],
                    ["optimize_step", geo.get("optimize_step", 0.0)],
                    ["newCartesian", geo.get("newCartesian", 0.0)],
                    ["evaluateStep", geo.get("evaluateStep", 0.0)],
                    ["calcEnergyForce_total", geo.get("calcEnergyForce", 0.0)],
                    ["UpdateHessian", geo.get("UpdateHessian", 0.0)],
                    ["SortedEigenvalues", geo.get("SortedEigenvalues", 0.0)],
                    ["refreshCoordinates", geo.get("refreshCoordinates", 0.0)],
                    ["checkCoordinateSystem", geo.get("checkCoordinateSystem", 0.0)],
                ]
                table = tabulate(
                    rows, headers=["metric", "ms"], tablefmt="github", floatfmt=".2f",
                )
                print(
                    f"[GeomeTRIC sequential profile] act={self._profile_act_index} "
                    "(geo sub-calls overlap; sums > parent is normal)\n"
                    f"{table}"
                )

        for idx, opt in enumerate(self._opts):
            pos_ang = torch.tensor(
                opt.X.reshape(-1, 3) * bohr2ang,
                dtype=self.states[idx].pos.dtype,
                device=self.states[idx].pos.device,
            ).detach()
            self.states[idx].pos = pos_ang

        actions = [
            state.pos.detach() - prev_pos
            for state, prev_pos in zip(self.states, prev_positions)
        ]
        is_finite_action = [
            torch.isfinite(action).all().unsqueeze(0) for action in actions
        ]

        done_list = []
        for idx, opt in enumerate(self._opts):
            if self._user_converged[idx]:
                done_list.append(True)
                continue
            if opt.state in [gt.OPT_STATE.CONVERGED, gt.OPT_STATE.FAILED]:
                done_list.append(True)
                continue
            if self.use_geometric_convergence:
                done_list.append(False)
                continue
            f = self._last_forces[idx]
            done_list.append(
                False if f is None else bool(f.abs().max().item() <= self.grad_threshold)
            )

        done = torch.tensor(done_list, dtype=torch.bool, device=self.local_rank)
        n_iter = torch.tensor(
            [int(opt.Iteration - start_iters[i]) for i, opt in enumerate(self._opts)],
            dtype=torch.float32,
            device=self.local_rank,
        )
        energies = torch.cat(
            [e if e is not None else torch.zeros((1, 1), device=self.local_rank)
             for e in self._last_energy],
            dim=0,
        )
        forces = torch.cat(
            [f if f is not None else torch.zeros((s.num_nodes, 3), device=self.local_rank)
             for s, f in zip(self.states, self._last_forces)],
            dim=0,
        )

        return {
            "action": torch.cat(actions, dim=0),
            "done": done,
            "n_iter": n_iter,
            "is_finite_action": torch.cat(is_finite_action),
            "energy": energies,
            "forces": forces,
        }

    def select_action(self, actor: nn.Module):
        output = self.act(actor)
        return {key: value.cpu() for key, value in output.items()}
