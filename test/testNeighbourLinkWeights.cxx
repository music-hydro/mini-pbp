#include "Array3D.h"
#include "DirectionalArray.h"
#include "fixtures/MpiTest.cxx"
#include "GhostExchangePlan.h"
#include "PackedVariables.h"
#include "Slab.h"
#include "TrilinosInterface.h"
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <vector>

TEST_CASE_METHOD(MpiTest, "TrilinosInterface::neighbourLinkWeights returns the correct weights for 2D and 3D")
{
    // Define the problem
    int global_n = 10;
    Slab global_slab({0, 0, 0}, {global_n, global_n, global_n});

    // The neighbouring ranks shouldn't matter
    DirectionalArray<int> neighbours({0, 0, 0, 0, 0, 0});
    DirectionalArray<GhostBoundaryConditions> bcs({GhostBoundaryConditions::ODD_PARITY,
                                                   GhostBoundaryConditions::ODD_PARITY,
                                                   GhostBoundaryConditions::ODD_PARITY,
                                                   GhostBoundaryConditions::ODD_PARITY,
                                                   GhostBoundaryConditions::ODD_PARITY,
                                                   GhostBoundaryConditions::ODD_PARITY});

    GhostExchangePlan my_plan(global_slab, bcs, neighbours, m_dimensions, m_cartesian_communicator);

    // Allocate a 1D array equal to the size of a 3D array
    const DirectionalArray<GhostBoundaryConditions> local_bcs = my_plan.localBoundaryConditions();
    const Slab local_domain                                   = my_plan.localDomain();
    const size_t size                                         = local_domain.volume();
    const unsigned int ni                                     = local_domain.extent(0);
    const unsigned int nj                                     = local_domain.extent(1);
    const unsigned int nk                                     = local_domain.extent(2);
    std::vector<double> input_1d                              = std::vector<double>(size);
    Array3D<double> my_array(ni, nj, nk, input_1d);
    Array3DWithGhosts<double> my_array_with_ghosts(my_array, my_plan);

    std::vector<double> solution_raw(size * PhysicsBasedPreconditioner::num_sol_vars());
    std::vector<double> solution_dPd_raw(size * PhysicsBasedPreconditioner::num_sol_dPd_vars());
    std::vector<double> squared_sound_speed_raw(size);
    PackedVariablesWithGhosts solution(solution_raw, ni, nj, nk, my_plan);
    PackedVariables solution_dPd(solution_dPd_raw, ni, nj, nk);
    Array3D<double> squared_sound_speed(ni, nj, nk, squared_sound_speed_raw);

    unsigned int ndim;
    DirectionalArray<double> expected_lower_bound_weights;
    DirectionalArray<double> expected_upper_bound_weights;
    DirectionalArray<bool> bc_is_reflective;  //({false, false, true, true, true, true});
    bc_is_reflective.fill(true);
    bc_is_reflective[0] = false;
    bc_is_reflective[1] = false;
    SECTION("3D")
    {
        ndim                         = 3;
        expected_lower_bound_weights = {1.0, 1.0, 0.0, 1.0, 0.0, 1.0};
        expected_upper_bound_weights = {1.0, 1.0, 1.0, 0.0, 1.0, 0.0};
    }
    SECTION("2D")
    {
        ndim = 2;
        // Set third dimension values to something easy to spot as these shouldn't be updated
        expected_lower_bound_weights = {1.0, 1.0, 0.0, 1.0, -42.0, -42.0};
        expected_upper_bound_weights = {1.0, 1.0, 1.0, 0.0, -42.0, -42.0};
    }

    // Everything but the reflective boundaries shouldn't matter here
    PhysicsBasedPreconditioner pbp(
        0.1, ndim, 3, true, {1.0, 1.0, 1.0}, solution, solution_dPd, squared_sound_speed, bc_is_reflective);
    TrilinosInterface interface(pbp);

    // Correct expected weights to account for ranks having different INNER boundaries
    for (unsigned int idx = 0; idx < ndim * 2; idx++)
    {
        if (my_plan.localBoundaryConditions()[idx] == GhostBoundaryConditions::INNER)
        {
            expected_lower_bound_weights[idx] = 1.0;
            expected_upper_bound_weights[idx] = 1.0;
        }
    }

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (rank != 0) return;

    DirectionalArray<double> inner_cell_weights = interface.neighbourLinkWeights(1, 1, 1, local_domain, local_bcs);
    for (int idx = 0; idx < ndim * 2; idx++)
        REQUIRE(inner_cell_weights[idx] == 1.0);

    for (int axis = 0; axis < ndim; axis++)
    {
        std::array<int, 3> coords = {1, 1, 1};
        // verify weights at -ve boundary cells
        coords[axis] = 0;
        DirectionalArray<double> negative_boundary_cell_weights =
            interface.neighbourLinkWeights(coords[0], coords[1], coords[2], local_domain, local_bcs);
        CAPTURE(axis);
        CAPTURE(coords);
        CAPTURE(local_domain.start(axis));
        CAPTURE(local_domain.end(axis));
        CAPTURE(bc_is_reflective.get(axis, Direction::POSITIVE));
        REQUIRE(negative_boundary_cell_weights.get(axis, Direction::NEGATIVE) ==
                expected_lower_bound_weights.get(axis, Direction::NEGATIVE));
        REQUIRE(negative_boundary_cell_weights.get(axis, Direction::POSITIVE) ==
                expected_lower_bound_weights.get(axis, Direction::POSITIVE));

        // verify weights at +ve boundary cells
        coords[axis] = local_domain.end(axis) - 1;
        CAPTURE(axis);
        CAPTURE(coords);
        CAPTURE(local_domain.start(axis));
        CAPTURE(local_domain.end(axis));
        CAPTURE(bc_is_reflective.get(axis, Direction::POSITIVE));
        DirectionalArray<double> positive_boundary_cell_weights =
            interface.neighbourLinkWeights(coords[0], coords[1], coords[2], local_domain, local_bcs);
        REQUIRE(positive_boundary_cell_weights.get(axis, Direction::NEGATIVE) ==
                expected_upper_bound_weights.get(axis, Direction::NEGATIVE));
        REQUIRE(positive_boundary_cell_weights.get(axis, Direction::POSITIVE) ==
                expected_upper_bound_weights.get(axis, Direction::POSITIVE));
    }
}
