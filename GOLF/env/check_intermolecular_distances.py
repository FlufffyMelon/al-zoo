import numpy as np
from typing import Tuple
from ase.db.row import AtomsRow

DISTANCE_THRESH: float = 0.7


def get_distance_threshold(atom_type_i: int, atom_type_j: int) -> float:
    # Example threshold values; should be based on actual atom types and realistic bond lengths
    threshold_matrix = {
        (1, 1): 0.74,  # Hydrogen-Hydrogen
        (1, 6): 1.09,  # Hydrogen-Carbon
        (6, 6): 1.54,  # Carbon-Carbon
        # Add more atom type pairs as needed
    }
    pair = tuple(sorted((atom_type_i, atom_type_j)))
    return threshold_matrix.get(
        pair, DISTANCE_THRESH
    )  # Default to DISTANCE_THRESH if pair not found


def get_bad_pairs_indices_dynamic(
    self, positions: np.ndarray, get_threshold: callable
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify pairs of atoms that are too close to each other based on dynamic thresholds.

    Args:
        positions (np.ndarray): Positions of atoms.
        get_threshold (callable): Function to get the distance threshold between two atom types.

    Returns:
        Tuple containing indices of bad pairs, direction vectors, and distances.
    """
    num_atoms = positions.shape[0]
    bad_pairs = []
    dir_ij = np.zeros((num_atoms, num_atoms, 3))
    r_ij = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)

    for i in range(num_atoms):
        for j in range(i + 1, num_atoms):
            atom_type_i = self.atoms[i].get_atomic_number()
            atom_type_j = self.atoms[j].get_atomic_number()
            threshold = get_threshold(atom_type_i, atom_type_j)
            if r_ij[i, j] < threshold:
                bad_pairs.append((i, j))
                dir_vector = positions[i] - positions[j]
                norm = np.linalg.norm(dir_vector)
                if norm != 0:
                    dir_ij[i, j] = dir_vector / norm
                else:
                    dir_ij[i, j] = np.random.randn(3)
                    dir_ij[i, j] /= np.linalg.norm(dir_ij[i, j])

    return np.array(bad_pairs), dir_ij, r_ij


def process_molecule(
    self, atoms: AtomsRow, max_iterations: int = 10
) -> Tuple[AtomsRow, int, int]:
    """Process a molecule by iteratively adjusting positions to resolve bad pairs with dynamic thresholds.

    Args:
        atoms (AtomsRow): The molecule to process.
        max_iterations (int, optional): Maximum number of iterations to resolve bad pairs. Defaults to 10.

    Returns:
        Tuple containing the processed molecule, number of bad pairs before, and after.
    """
    new_atoms = atoms.copy()
    positions = new_atoms.get_positions()
    total_bad_before = 0
    total_bad_after = 0

    for iteration in range(max_iterations):
        bad_pairs, dir_ij, r_ij = self.get_bad_pairs_indices_dynamic(
            positions, get_distance_threshold
        )
        num_bad_pairs = len(bad_pairs)
        if num_bad_pairs == 0:
            break  # No bad pairs left; exit early

        if iteration == 0:
            total_bad_before = num_bad_pairs

        # Accumulate displacement vectors for each atom
        displacement_vectors = np.zeros_like(positions)

        for i, j in bad_pairs:
            # Calculate the required displacement to resolve the overlap
            threshold = get_distance_threshold(
                self.atoms[i].get_atomic_number(), self.atoms[j].get_atomic_number()
            )
            # Adding a small buffer to ensure separation
            coef = threshold + 0.05 - r_ij[i, j]
            if coef > 0:
                displacement = 0.5 * coef * dir_ij[i, j]
                displacement_vectors[i] -= displacement
                displacement_vectors[j] += displacement

        # Apply the accumulated displacements
        positions += displacement_vectors

        total_bad_after = num_bad_pairs  # Update the count after this iteration

    # Update the molecule with the new positions
    new_atoms.set_positions(positions)

    return new_atoms, total_bad_before, total_bad_after
