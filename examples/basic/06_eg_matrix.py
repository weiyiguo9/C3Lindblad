"""Synthetic two-orbital e_g bath: matrix fit and a small CCSD/S13 solve."""

import numpy as np
from scipy.linalg import block_diag

from c3l import FermionicLindbladModel
from c3l.matsubara import matsubara_grid, solve_matsubara
from realtimebath import fit_fermionic_matrix


def main():
    grid = matsubara_grid(beta=8.0, indices=np.arange(8))
    z = grid.iw[:, None, None]
    # Noncommuting residues: no single orbital rotation diagonalizes both.
    poles = np.array([[-0.6 - 0.3j], [0.8 - 0.4j]])
    lesser = np.array([[0.10, 0.03], [0.03, 0.07]]) / (z - poles[0, 0])
    greater = np.array([[0.06, -0.02], [-0.02, 0.12]]) / (z - poles[1, 0])
    fit = fit_fermionic_matrix(
        grid.iw, lesser, greater, poles=poles, domain="frequency", solver="CLARABEL"
    )

    filled, empty = fit.lesser, fit.greater
    h = np.array([[-0.2, 0.05], [0.05, -0.1]])
    g = np.vstack((filled.coupling, empty.coupling))
    bath = block_diag(filled.hamiltonian, empty.hamiltonian)
    zero = np.zeros_like(h)
    model = FermionicLindbladModel(
        E=np.block([[h, g.conj().T], [g, bath]]),
        gamma_gain=block_diag(zero, filled.damping, zero),
        gamma_loss=block_diag(zero, zero, empty.damping),
        U=0.3, interaction_sites=(0, 1),
    )
    result = solve_matsubara(model, grid, sites=(0, 1), rank="S13")
    print("Maximum bath error:", np.max(np.abs(result.hybridization - (lesser + greater))))
    print("Sigma(iw0):\n", result.self_energy[0])


if __name__ == "__main__":
    main()
