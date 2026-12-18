#include "TrilinosInterface.h"

void TrilinosInterface::assembleCSRPressureMatrix(const Array3D<DirectionalArray<double>>& laplacian_coefficients)
{
    Array3DWithGhosts<double> solution_rho    = m_pbp->solution().singleVariableView(PhysicsBasedPreconditioner::n_rho());
    const Array3D<double> squared_sound_speed = m_pbp->squaredSoundSpeed();

    const GhostExchangePlan& plan = solution_rho.plan();
    solution_rho.beginGhostExchange();

    m_global_pressure_column_indices.clear();
    m_global_pressure_row_indices.clear();
    m_global_pressure_row_offsets.clear();
    m_pressure_matrix.clear();

    m_global_pressure_row_offsets.push_back(0);

    const unsigned int n_pressure = PhysicsBasedPreconditioner::n_pressure();
    const double dt               = m_pbp->dt();
    const unsigned int ndim       = m_pbp->ndim();
    Slab global_slab              = plan.globalDomain();
    Slab cell_slab                = solution_rho.cellSlab();

    solution_rho.finaliseGhostExchange();

    // Fill pressure
    for (int k = cell_slab.start(2); k < cell_slab.end(2); ++k)
    {
        for (int j = cell_slab.start(1); j < cell_slab.end(1); ++j)
        {
            for (int i = cell_slab.start(0); i < cell_slab.end(0); ++i)
            {

                const DirectionalArray<double> pressure_coefficients =
                    pressureCoefficients(i,
                                         j,
                                         k,
                                         laplacian_coefficients(i, j, k),
                                         neighbourLinkWeights(i, j, k, cell_slab, plan.localBoundaryConditions()));
                const double J_PP = -dt * squared_sound_speed(i, j, k);

                double pressure_coefficient_sum = 0.0;
                for (int axis = 0; axis < 3; axis++)
                    pressure_coefficient_sum += pressure_coefficients.get(axis, Direction::NEGATIVE) +
                                                pressure_coefficients.get(axis, Direction::POSITIVE);
                if (pressure_coefficient_sum == 0.0) throw std::runtime_error("pressure_coefficient_sum is zero");

                // Add the current cell's value to the pressure matrix
                const long long global_index = globalVarIndex(i + plan.localDomain().start(0),
                                                              j + plan.localDomain().start(1),
                                                              k + plan.localDomain().start(2),
                                                              n_pressure,
                                                              global_slab);
                m_global_pressure_row_indices.push_back(global_index);
                // Add the cell centre value
                addPressureMatrixElement(global_index, 1.0 / dt - J_PP * pressure_coefficient_sum);

                // Add cell face values to the pressure matrix
                for (int axis = 0; axis < ndim; ++axis)
                {
                    // Determine the neighbour cell positions
                    std::array<int, 3> negative_neighbour_position =
                        plan.neighbourCellPosition(i, j, k, axis, Direction::NEGATIVE);
                    std::array<int, 3> positive_neighbour_position =
                        plan.neighbourCellPosition(i, j, k, axis, Direction::POSITIVE);

                    // Get the global var indices for each neighbour
                    const long long global_negative_neighbour_var_index = globalVarIndex(negative_neighbour_position[0],
                                                                                         negative_neighbour_position[1],
                                                                                         negative_neighbour_position[2],
                                                                                         n_pressure,
                                                                                         global_slab);
                    const long long global_positive_neighbour_var_index = globalVarIndex(positive_neighbour_position[0],
                                                                                         positive_neighbour_position[1],
                                                                                         positive_neighbour_position[2],
                                                                                         n_pressure,
                                                                                         global_slab);

                    addPressureMatrixElement(global_negative_neighbour_var_index,
                                             J_PP * pressure_coefficients.get(axis, Direction::NEGATIVE));
                    addPressureMatrixElement(global_positive_neighbour_var_index,
                                             J_PP * pressure_coefficients.get(axis, Direction::POSITIVE));
                }
                m_global_pressure_row_offsets.push_back(m_pressure_matrix.size());
            }
        }
    }
}

DirectionalArray<double> TrilinosInterface::pressureCoefficients(const int& i,
                                                                 const int& j,
                                                                 const int& k,
                                                                 const DirectionalArray<double>& laplacian_coefficients,
                                                                 const DirectionalArray<double>& weights)
{
    // Coefficients for usual Laplacian operator
    const Array3DWithGhosts<double>& solution_rho = m_pbp->solution().singleVariableView(PhysicsBasedPreconditioner::n_rho());
    DirectionalArray<double> coefficients         = laplacian_coefficients;
    double rho                                    = solution_rho(i, j, k);
    DirectionalArray<double> rho_face;
    rho_face.fill(rho);

    rho_face.get(0, Direction::NEGATIVE) = (rho + solution_rho(i - 1, j, k)) * 0.5;
    rho_face.get(0, Direction::POSITIVE) = (rho + solution_rho(i + 1, j, k)) * 0.5;
    rho_face.get(1, Direction::NEGATIVE) = (rho + solution_rho(i, j - 1, k)) * 0.5;
    rho_face.get(1, Direction::POSITIVE) = (rho + solution_rho(i, j + 1, k)) * 0.5;
    if (m_pbp->ndim() == 3)
    {
        rho_face.get(2, Direction::NEGATIVE) = (rho + solution_rho(i, j, k - 1)) * 0.5;
        rho_face.get(2, Direction::POSITIVE) = (rho + solution_rho(i, j, k + 1)) * 0.5;
    }

    for (int signed_axis = 0; signed_axis < 6; ++signed_axis)
        coefficients[signed_axis] *= (rho / rho_face[signed_axis]) * weights[signed_axis];

    return coefficients;
}

long long TrilinosInterface::globalVarIndex(const int& i,
                                            const int& j,
                                            const int& k,
                                            const unsigned int& var_index,
                                            const Slab& global_slab)
{
    if (i < global_slab.start(0) || i >= global_slab.end(0) || j < global_slab.start(1) || j >= global_slab.end(1) ||
        k < global_slab.start(2) || k >= global_slab.end(2) || var_index > PhysicsBasedPreconditioner::num_sol_vars())
        return -1;
    return i + global_slab.extent(0) * (j + global_slab.extent(1) * (k + global_slab.extent(2) * var_index));
}

void TrilinosInterface::addPressureMatrixElement(long long column, double pressure)
{
    if (column < 0 || column >= m_pbp->solution().totalDataSize()) return;
    m_global_pressure_column_indices.push_back(column);
    m_pressure_matrix.push_back(pressure);
}

DirectionalArray<double> TrilinosInterface::neighbourLinkWeights(const int i,
                                                                 const int j,
                                                                 const int k,
                                                                 const Slab& local_domain,
                                                                 const DirectionalArray<GhostBoundaryConditions> local_bcs) const
{
    DirectionalArray<double> weights;
    weights.fill(0.0);
    std::array<int, 3> indices                    = {i, j, k};
    const DirectionalArray<bool> bc_is_reflective = m_pbp->bc_is_reflective();
    for (int axis = 0; axis < m_pbp->ndim(); axis++)
    {
        weights.get(axis, Direction::NEGATIVE) =
            // Is on the -ve boundary of the cell
            (indices[axis] == local_domain.start(axis) &&
             // Is a -ve boundary is reflective
             bc_is_reflective.get(axis, Direction::NEGATIVE) &&
             // Is on the -ve edge of the global domain
             local_bcs.get(axis, Direction::NEGATIVE) != GhostBoundaryConditions::INNER) ?
                0.0 :
                1.0;
        weights.get(axis, Direction::POSITIVE) =
            // Is on the +ve boundary of the cell
            (indices[axis] == local_domain.end(axis) - 1 &&
             // Is a +ve boundary is reflective
             bc_is_reflective.get(axis, Direction::POSITIVE) &&
             // Is on the +ve edge of the global domain
             local_bcs.get(axis, Direction::POSITIVE) != GhostBoundaryConditions::INNER) ?
                0.0 :
                1.0;
    }
    return weights;
}
