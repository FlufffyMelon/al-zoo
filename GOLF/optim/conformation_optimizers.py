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
