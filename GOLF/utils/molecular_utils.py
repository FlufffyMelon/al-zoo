import torch
from torch_geometric.data import Batch
from torch_geometric.nn import radius_graph
from torch_geometric.utils import scatter


def recollate_batch(batch, indices, new_batch):
    # Transform state_batch and new_state_batch to lists.
    individual_states = batch.to_data_list()
    new_individual_states = new_batch.to_data_list()

    # Replace states at the specified indices with new ones.
    for new_idx, idx in enumerate(indices):
        individual_states[idx] = new_individual_states[new_idx]

    return Batch.from_data_list(individual_states)


def calculate_atoms_in_cutoff(batch, idx_i):
    atoms_indices_range = get_atoms_indices_range(batch)
    # TODO: Verify dimensions for edge indices.
    unique_indices, counts = torch.unique(idx_i, sorted=False, return_counts=True)
    # Initialize a tensor that will hold the maximum atom index per molecule for each unique index.
    atoms_per_molecule = torch.ones_like(unique_indices)
    for molecule_id in range(batch.batch_size):
        molecule_mask = (unique_indices >= atoms_indices_range[molecule_id]) & (
            unique_indices < atoms_indices_range[molecule_id + 1]
        )
        atoms_per_molecule[molecule_mask] = atoms_indices_range[molecule_id + 1]
    # Ensure float division.
    return (counts.float() / atoms_per_molecule.float()).sum() / batch.batch_size


def calculate_molecule_metrics(batch, next_batch, cutoff=5.0, max_num_neighbors=32):
    atoms_indices_range = get_atoms_indices_range(batch)

    # Build radius graphs for the current and next state.
    idx_i, idx_j = radius_graph(
        batch.pos, r=cutoff, batch=batch.batch, max_num_neighbors=max_num_neighbors
    )
    next_idx_i, _ = radius_graph(
        next_batch.pos,
        r=cutoff,
        batch=next_batch.batch,
        max_num_neighbors=max_num_neighbors,
    )

    # Verify that the atoms_indices_range covers all atoms.
    assert batch.batch.size(0) == atoms_indices_range[-1].item(), (
        "Expected all atoms to be included in atoms_indices_range!"
    )

    # Calculate interatomic distances.
    rij = (batch.pos[idx_i] - batch.pos[idx_j]).pow(2).sum(dim=-1).sqrt()

    # Accumulators for metrics.
    total_min, total_avg, total_max = 0.0, 0.0, 0.0

    # Loop over each molecule in the batch.
    for molecule_id in range(batch.batch_size):
        molecule_mask = (idx_i >= atoms_indices_range[molecule_id]) & (
            idx_j < atoms_indices_range[molecule_id + 1]
        )
        if molecule_mask.any():
            molecule_rij = rij[molecule_mask]
            total_min += molecule_rij.min().item()
            total_avg += molecule_rij.mean().item()
            total_max += molecule_rij.max().item()
        else:
            # If no interatomic distances are found, contribute zero.
            total_min += 0.0
            total_avg += 0.0
            total_max += 0.0

    avg_min = total_min / batch.batch_size
    avg_avg = total_avg / batch.batch_size
    avg_max = total_max / batch.batch_size

    avg_atoms_in_cutoff_before = calculate_atoms_in_cutoff(batch, idx_i)
    avg_atoms_in_cutoff_after = calculate_atoms_in_cutoff(next_batch, next_idx_i)

    metrics = {
        "Molecule/min_interatomic_dist": avg_min,
        "Molecule/avg_interatomic_dist": avg_avg,
        "Molecule/max_interatomic_dist": avg_max,
        "Molecule/avg_atoms_inside_cutoff_state": avg_atoms_in_cutoff_before.item()
        if torch.is_tensor(avg_atoms_in_cutoff_before)
        else avg_atoms_in_cutoff_before,
        "Molecule/avg_atoms_inside_cutoff_next_state": avg_atoms_in_cutoff_after.item()
        if torch.is_tensor(avg_atoms_in_cutoff_after)
        else avg_atoms_in_cutoff_after,
    }
    return metrics


def calculate_gradient_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            param_norm = p.grad.detach().data.norm(2).item()
            total_norm += param_norm**2
    return total_norm**0.5


def get_atoms_indices_range(batch):
    n_atoms = scatter(
        torch.ones_like(batch.batch), batch.batch, dim_size=batch.batch_size
    )
    return torch.nn.functional.pad(torch.cumsum(n_atoms, dim=0), pad=(1, 0))
