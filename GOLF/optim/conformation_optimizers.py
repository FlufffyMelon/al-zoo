import asyncio
import collections
import os
from typing import List, Optional

import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data

from GOLF.optim import LBFGS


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


class AsyncFIRE:
    """FIRE (Bitzek et al., PRL 97, 170201 (2006)) over the same queue protocol.

    Why this exists alongside AsyncLBFGS: L-BFGS builds an inverse-Hessian from
    the history of position/gradient pairs, which assumes the forces are the
    gradient of the reported energy. A direct-prediction head does not provide
    that -- no scalar potential has those forces as its gradient -- so the
    curvature model is fitted to inconsistent data, and with ``line_search_fn``
    unset there is nothing to reject the resulting step. Measured on MPTrj:
    87.8% of eval optimisations ended higher in energy than they started, while
    the surrogate believed it had gained 255 eV.

    FIRE assumes no potential energy surface. It is damped MD whose only
    safeguard is to zero the velocity and cut the timestep when F . v < 0, which
    is exactly the check that survives forces that are not a gradient field. It
    is what `matbench_discovery/discovery.sh` relaxes with, where this same
    checkpoint reaches F1 0.78 and 0.043 eV/atom MAE.

    One force evaluation per outer step, and the velocity persists across steps
    -- that history *is* the algorithm, unlike L-BFGS's inner iterations.
    """

    def __init__(
        self,
        state: Data,
        policy2optimizer_queue: asyncio.Queue,
        optimizer2policy_queue: asyncio.Queue,
        fmax: float = 0.05,
        dt: float = 0.1,
        dt_max: float = 1.0,
        max_step: float = 0.2,
        n_min: int = 5,
        f_inc: float = 1.1,
        f_dec: float = 0.5,
        a_start: float = 0.1,
        f_a: float = 0.99,
    ):
        self.state = state
        self.policy2optimizer_queue = policy2optimizer_queue
        self.optimizer2policy_queue = optimizer2policy_queue

        self.fmax = fmax
        self.dt = dt
        self.dt_max = dt_max
        self.max_step = max_step
        self.n_min = n_min
        self.f_inc = f_inc
        self.f_dec = f_dec
        self.a_start = a_start
        self.f_a = f_a

        self.a = a_start
        self.steps_since_negative = 0
        self.velocity = torch.zeros_like(self.state.pos)
        self.energy = None
        self.forces = None

    async def step(self):
        previous_position = self.state.pos.detach().clone()

        await self.optimizer2policy_queue.put(self.state)
        forces, energy = await self.policy2optimizer_queue.get()
        # One evaluation per step, so the round is over as soon as it arrives.
        await self.optimizer2policy_queue.put(None)

        self.forces = forces.clone()
        self.energy = energy.clone()

        power = torch.sum(forces * self.velocity)
        if power > 0:
            f_norm = torch.linalg.norm(forces)
            v_norm = torch.linalg.norm(self.velocity)
            if f_norm > 0:
                self.velocity = (
                    1.0 - self.a
                ) * self.velocity + self.a * v_norm * forces / f_norm
            if self.steps_since_negative > self.n_min:
                self.dt = min(self.dt * self.f_inc, self.dt_max)
                self.a *= self.f_a
            self.steps_since_negative += 1
        else:
            # Uphill: throw away the velocity and take a smaller timestep. This
            # is the whole reason FIRE tolerates non-conservative forces.
            self.velocity = torch.zeros_like(self.velocity)
            self.dt *= self.f_dec
            self.a = self.a_start
            self.steps_since_negative = 0

        self.velocity = self.velocity + self.dt * forces
        displacement = self.dt * self.velocity

        # Trust radius, per atom, as ASE's FIRE does it: one runaway atom must
        # not be able to tear the cell apart in a single step.
        step_norms = torch.linalg.norm(displacement, dim=-1, keepdim=True)
        scale = torch.clamp(self.max_step / step_norms.clamp(min=1e-12), max=1.0)
        displacement = displacement * scale

        with torch.no_grad():
            self.state.pos += displacement

        # Converged on the same criterion ASE uses: the largest force on any
        # atom. The L-BFGS path instead tests the flat gradient against 1e-5,
        # which is ~2000x tighter than the 0.02-0.05 eV/A a relaxation is
        # normally run to, so it effectively never reported convergence.
        max_force = torch.linalg.norm(forces, dim=-1).max()
        done = (max_force <= self.fmax).unsqueeze(0)
        action = self.state.pos.detach() - previous_position
        is_finite_action = torch.isfinite(action).all().unsqueeze(0)

        return {
            "action": action,
            "energy": self.energy,
            "done": done,
            "is_finite_action": is_finite_action,
            "n_iter": torch.tensor([1]),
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


class FIREConformationOptimizer(LBFGSConformationOptimizer):
    """LBFGSConformationOptimizer's batching, driving FIRE instead of L-BFGS.

    Everything about how states are gathered, batched through the actor and
    handed back is identical -- only the integrator differs -- so this subclasses
    rather than duplicating the async plumbing.
    """

    def __init__(
        self,
        n_parallel: int,
        fmax: float = 0.05,
        dt: float = 0.1,
        dt_max: float = 1.0,
        max_step: float = 0.2,
        lbfgs_device: str = "cpu",
        **fire_kwargs,
    ):
        # The parent needs an `optimizer` and a `grad_threshold`; neither is used
        # here, since FIRE carries its own state and converges on fmax.
        super().__init__(
            n_parallel=n_parallel,
            optimizer=None,
            grad_threshold=fmax,
            lbfgs_device=lbfgs_device,
        )
        self.fmax = fmax
        self.dt = dt
        self.dt_max = dt_max
        self.max_step = max_step
        self.fire_kwargs = fire_kwargs

    def reset(self, initial_states, indices=None):
        if indices is None:
            indices = torch.arange(self.n_parallel)
        assert initial_states.num_graphs == len(indices)
        states_list = initial_states.to_data_list()

        for i, idx in enumerate(indices):
            state = states_list[i].clone().to(self.lbfgs_device)
            self.conformation_optimizers[idx] = AsyncFIRE(
                state,
                self.policy2optimizer_queues[idx],
                self.optimizer2policy_queues[idx],
                fmax=self.fmax,
                dt=self.dt,
                dt_max=self.dt_max,
                max_step=self.max_step,
                **self.fire_kwargs,
            )
