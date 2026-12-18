/**
 * @class PressureCSRMatrix
 *
 * @brief The CSR formatted pressure matrix to be passed to Trilinos
 */

#ifndef PressureCSRMatrix_H
#define PressureCSRMatrix_H

#include "Array3D.h"
#include "Array3DWithGhosts.h"
#include "DirectionalArray.h"
#include "PhysicsBasedPreconditioner.h"

class PressureCSRMatrix
{
  public:
    /**
     * @brief Constructor
     *
     * @param[in] pbp - The preconditioner problem to be solved.
     */
    PressureCSRMatrix(PhysicsBasedPreconditioner& pbp) :
        m_pbp(std::make_unique<PhysicsBasedPreconditioner>(pbp))
    {
    }

    /**
     * @brief Assembles the pressure matrix ready for preconditioning
     *
     * @details This matrix is in CSR form (rows of this rank, global column indices).
     *
     * @param[in] laplacian_coefficients - The laplacian coefficients.
     */
    void assembleMatrix(const Array3D<DirectionalArray<double>>& laplacian_coefficients);

    /**
     * @brief Get the weights associated with links to neighbouring cells.
     *
     * @details 0 for reflective global boundaries, 1 otherwise.
     *
     * @param[in] i - The cell index in the first dimension.
     * @param[in] j - The cell index in the second dimension.
     * @param[in] k - The cell index in the third dimension.
     * @param[in] local_domain - The local domain defining the cells for the current rank.
     * @param[in] local_bcs - The local boundary conditions used to define if we are at an inner boundary.
     *
     * @returns The weights in each direction
     */
    DirectionalArray<double> neighbourLinkWeights(const int i,
                                                  const int j,
                                                  const int k,
                                                  const Slab& local_domain,
                                                  const DirectionalArray<GhostBoundaryConditions> local_bcs) const;

    /**
     * @brief Get a read-only version of the pressure matrix to be sent to the solver.
     */
    const std::vector<double>& pressureMatrix() const
    { return m_pressure_matrix; }

    /**
     * @brief Get a read-only version of the pressure column indices to be sent to the solver.
     */
    const std::vector<long long>& globalPressureColumnIndices() const
    { return m_global_pressure_column_indices; }

    /**
     * @brief Get a read-only version of the pressure row indices to be sent to the solver.
     */
    const std::vector<long long>& globalPressureRowIndices() const
    { return m_global_pressure_row_indices; }

    /**
     * @brief Get a read-only version of the pressure row offsets to be sent to the solver.
     */
    const std::vector<long long>& globalPressureRowOffsets() const
    { return m_global_pressure_row_offsets; }

  private:
    /// @brief The current preconditioner for this problem
    std::unique_ptr<PhysicsBasedPreconditioner> m_pbp;
    /// @brief Pressure matrix to be sent to solver
    std::vector<double> m_pressure_matrix;
    /// @brief Map of global column indices for m_pressure_matrix_for_solver
    std::vector<long long> m_global_pressure_column_indices;
    /// @brief Map of global row indices for m_pressure_matrix_for_solver
    std::vector<long long> m_global_pressure_row_indices;
    /// @brief Map of global row offsets for m_pressure_matrix_for_solver
    std::vector<long long> m_global_pressure_row_offsets;

    /**
     * @brief Get the pressure coefficients for a given cell.
     *
     * @param i - The index in the first dimension.
     * @param j - The index in the second dimension.
     * @param k - The index in the third dimension.
     * @param[in] laplacian_coefficients - The laplacian coefficients.
     * @param[in] weights - The weights associated with links to neighbouring cells.
     */
    DirectionalArray<double> pressureCoefficients(const int& i,
                                                  const int& j,
                                                  const int& k,
                                                  const DirectionalArray<double>& laplacian_coefficients,
                                                  const DirectionalArray<double>& weights);

    /**
     * @brief Get the index of a variable value at a a specific cell centre.
     *
     * @param[in] i - The global cell index in the first dimension.
     * @param[in] j - The global cell index in the second dimension.
     * @param[in] k - The global cell index in the third dimension.
     * @param[in] var_index - The index of the variable to be accessed.
     * @param[in] global_slab - Slab representing the global domain.
     *
     * @returns The global element index within the packed 1D solution if the requested cell exists, else -1.
     */
    long long globalVarIndex(const int& i, const int& j, const int& k, const unsigned int& var_index, const Slab& global_slab);

    /**
     * @brief Adds a new column index and pressure matrix value to the respective arrays.
     *
     * @details The values are only stored if the global_idx is valid.
     *
     * @param[in] column - The index of the column to add.
     * @param[in] pressure - The pressure value to add.
     */
    void addPressureMatrixElement(long long column, double pressure);
};

#endif  // PressureCSRMatrix_H
