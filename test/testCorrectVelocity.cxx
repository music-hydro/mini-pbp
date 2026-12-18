#include "Array3D.h"
#include "Array3DWithGhosts.h"
#include "fixtures/GhostExchangePlanTest.cxx"
#include "fixtures/MpiTest.cxx"
#include "fixtures/PhysicsBasedPreconditionerTest.cxx"
#include "PackedVariables.h"
#include "PhysicsBasedPreconditioner.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

struct CorrectVelocityTestSetup
{
    int ndim, nmom;
    std::array<int, 3> nc;
    size_t size;
    std::shared_ptr<const GhostExchangePlan> plan;
    std::vector<double> solution_raw;
    std::vector<double> solution_dPd_raw;
    std::vector<double> squared_sound_speed_raw;
    std::vector<double> no_variables_raw;
    PackedVariablesWithGhosts solution;
    PackedVariables solution_dPd;
    Array3D<double> squared_sound_speed;
    PackedVariables no_variables;
    PhysicsBasedPreconditioner pbp;

    /**
     * @brief Allocate shared test variables using a periodic ghost-exchange plan.
     *
     * @param cell_counts Number of cells in the i, j, and k directions.
     * @param primitive_initial_value Initial value for all primitive-variable storage.
     */
    explicit CorrectVelocityTestSetup(const int ndim,
                                      const int nmom,
                                      const bool mhd_enabled,
                                      const std::array<int, 3>& cell_counts) :
        CorrectVelocityTestSetup(ndim,
                                 nmom,
                                 mhd_enabled,
                                 cell_counts,
                                 GhostExchangePlanTest::periodicPlan(Slab({0, 0, 0}, cell_counts)))
    {
    }

    /**
     * @brief Allocate shared test variables using the supplied ghost-exchange plan.
     *
     * @param cell_counts Number of cells in the i, j, and k directions.
     * @param exchange_plan Ghost-exchange plan used by the solution variables.
     * @param primitive_initial_value Initial value for all primitive-variable storage.
     * @param conserved_initial_value Initial value for all conserved-variable storage.
     */
    CorrectVelocityTestSetup(const int ndim,
                             const int nmom,
                             const bool mhd_enabled,
                             const std::array<int, 3>& cell_counts,
                             std::shared_ptr<const GhostExchangePlan> exchange_plan) :
        ndim(ndim),
        nmom(nmom),
        nc(cell_counts),
        size(static_cast<size_t>(nc[0]) * nc[1] * nc[2]),
        plan(exchange_plan),
        solution_raw(PhysicsBasedPreconditioner::num_sol_vars() * size),
        solution_dPd_raw(PhysicsBasedPreconditioner::num_sol_dPd_vars() * size),
        squared_sound_speed_raw(size),
        solution(solution_raw, nc[0], nc[1], nc[2], plan),
        solution_dPd(solution_dPd_raw, nc[0], nc[1], nc[2]),
        squared_sound_speed(nc[0], nc[1], nc[2], squared_sound_speed_raw),
        no_variables(no_variables_raw, nc[0], nc[1], nc[2]),
        pbp(4.5228571428571410E-004,
            ndim,
            nmom,
            mhd_enabled,
            {0.0625, 0.0625, 0.0625},
            solution,
            solution_dPd,
            squared_sound_speed)
    {
    }
};

TEST_CASE(
    "PhysicsBasedPreconditioner::correctVelocity sets the velocity delta to 0 on a solved negative domain boundary face only")
{
    int num_ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
    if (num_ranks != 4) { SKIP("Test requires exactly 4 ranks"); };

    const std::array<int, 3> cell_counts = {8, 8, 16};
    Slab global_domain({0, 0, 0}, cell_counts);
    const DirectionalArray<GhostBoundaryConditions> global_bcs = {GhostBoundaryConditions::EVEN_PARITY,
                                                                  GhostBoundaryConditions::EVEN_PARITY,
                                                                  GhostBoundaryConditions::PERIODIC,
                                                                  GhostBoundaryConditions::PERIODIC,
                                                                  GhostBoundaryConditions::EVEN_PARITY,
                                                                  GhostBoundaryConditions::EVEN_PARITY};

    std::array<int, 3> dims = MpiTest::createCartesianDimensions();
    MPI_Comm communicator   = MpiTest::createCartesianTopology(dims, global_bcs);
    std::shared_ptr<GhostExchangePlan> plan =
        std::make_shared<GhostExchangePlan>(global_domain, global_bcs, MpiTest::neighbours(communicator), dims, communicator);

    int my_rank = plan->myRank();
    CorrectVelocityTestSetup setup(3, 3, true, cell_counts, plan);

    // Initialise problem
    Array3DWithGhosts<double> sol_rho = setup.pbp.solution().singleVariableView(PhysicsBasedPreconditioner::n_rho());
    sol_rho.fill(2.0);
    std::vector<double> delta_pressure_raw(setup.size);
    Array3D<double> delta_pressure(setup.nc[0], setup.nc[1], setup.nc[2], delta_pressure_raw);
    delta_pressure.fill(3.0);
    Array3DWithGhosts<double> delta_pressure_g(delta_pressure, plan);
    delta_pressure_g.exchangeGhostsSynchronously();
    std::vector<double> actual_delta_velocities_raw(setup.nmom * setup.size);
    PackedVariables actual_delta_velocities(actual_delta_velocities_raw, setup.nc[0], setup.nc[1], setup.nc[2]);
    const double initial_vel_value = 1.0;
    for (int vel_idx = 0; vel_idx < setup.nmom; vel_idx++)
        actual_delta_velocities.singleVariableView(vel_idx).fill(initial_vel_value);

    REQUIRE(actual_delta_velocities.numVariables() == setup.nmom);
    setup.pbp.correctVelocity(delta_pressure_g, actual_delta_velocities);

    for (unsigned int axis = 0; axis < setup.ndim; axis++)
    {
        for (int k = 0; k < setup.nc[2]; k++)
        {
            for (int j = 0; j < setup.nc[1]; j++)
            {
                for (int i = 0; i < setup.nc[0]; i++)
                {
                    // -ve x face
                    if (axis == 0 && i == 0 && (my_rank == 0 || my_rank == 1))
                    {
                        CAPTURE(my_rank, i, j, k, axis);
                        REQUIRE_THAT(actual_delta_velocities.singleVariableView(axis)(i, j, k),
                                     Catch::Matchers::WithinRel(0.0, 1e-12));
                    }
                    // -ve k face
                    else if (axis == 2 && k == 0)
                    {
                        CAPTURE(my_rank, i, j, k, axis);
                        REQUIRE_THAT(actual_delta_velocities.singleVariableView(axis)(i, j, k),
                                     Catch::Matchers::WithinRel(0.0, 1e-12));
                    }
                    else
                    {
                        // Constant pressure, therefore, no gradient and no velocity change
                        REQUIRE_THAT(actual_delta_velocities.singleVariableView(axis)(i, j, k),
                                     Catch::Matchers::WithinRel(initial_vel_value, 1e-12));
                    }
                }
            }
        }
    }
}

TEST_CASE("PhysicsBasedPreconditioner::correctVelocity")
{
    int num_ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
    if (num_ranks != 1 && num_ranks != 4) { SKIP("Test requires exactly 1 or 4 ranks"); }

    const int ni                   = 3;
    const int nj                   = 4;
    const int nk                   = 5;
    const size_t size              = ni * nj * nk;
    std::array<int, 3> cell_counts = {ni, nj, nk};
    Slab global_domain({0, 0, 0}, cell_counts);

    // MUSIC splits the periodic 16^3 domain 2 x 2 x 1 with rank = 2 * (x block) + (y block), which is the order of a
    // cartesian communicator of dims {2, 2, 1} without reordering
    std::array<int, 3> dims    = MpiTest::createCartesianDimensions();
    std::array<int, 3> periods = {1, 1, 1};
    MPI_Comm cartesian_communicator;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims.data(), periods.data(), false, &cartesian_communicator);
    int rank;
    MPI_Comm_rank(cartesian_communicator, &rank);

    DirectionalArray<int> neighbours;
    for (int axis = 0; axis < 3; axis++)
    {
        MPI_Cart_shift(cartesian_communicator,
                       axis,
                       1,
                       &neighbours.get(axis, Direction::NEGATIVE),
                       &neighbours.get(axis, Direction::POSITIVE));
    }
    DirectionalArray<GhostBoundaryConditions> global_bcs;
    global_bcs.fill(GhostBoundaryConditions::PERIODIC);

    std::shared_ptr<GhostExchangePlan> plan =
        std::make_shared<GhostExchangePlan>(global_domain, global_bcs, neighbours, dims, cartesian_communicator);

    CorrectVelocityTestSetup setup(3, 3, true, cell_counts, plan);

    std::vector<double> delta_pressure_raw(size);
    Array3D<double> delta_pressure(ni, nj, nk, delta_pressure_raw);
    Array3DWithGhosts<double> delta_pressure_g(delta_pressure, plan);

    std::vector<double> delta_velocities_raw(size * 3);
    PackedVariables delta_velocities(delta_velocities_raw, ni, nj, nk);

    Array3DWithGhosts<double> solution_rho = setup.solution.singleVariableView(PhysicsBasedPreconditioner::n_rho());

    // start with flat velocities
    std::array<double, 3> starting_delta_velocities;
    starting_delta_velocities[0] = 4.0;
    starting_delta_velocities[1] = 5.0;
    starting_delta_velocities[2] = 6.0;
    delta_velocities.singleVariableView(0).fill(starting_delta_velocities[0]);
    delta_velocities.singleVariableView(1).fill(starting_delta_velocities[1]);
    delta_velocities.singleVariableView(2).fill(starting_delta_velocities[2]);

    // Constant pressure and density everywhere but one cell on a boundary to require halo exchange
    delta_pressure.fill(2.0);
    solution_rho.fill(3.0);
    delta_pressure(0, 0, 0) = 10.0;
    solution_rho(0, 0, 0)   = 20.0;

    // Populate halos
    solution_rho.exchangeGhostsSynchronously();

    REQUIRE_NOTHROW(setup.pbp.correctVelocity(delta_pressure_g, delta_velocities));

    double dt         = 4.5228571428571410E-004;
    double cell_width = 0.0625;
    for (int k = 0; k < nk; k++)
    {
        for (int j = 0; j < nj; j++)
        {
            for (int i = 0; i < ni; i++)
            {
                std::array<int, 3> indices = {i, j, k};
                for (unsigned int axis = 0; axis < 3; axis++)
                {
                    CAPTURE(i, j, k, axis);
                    // There should be a change in the cell with a different value
                    if (i == 0 && j == 0 && k == 0)
                    {
                        double change = -dt * ((10.0 - 2.0) / cell_width) / (0.5 * (20.0 + 3.0));
                        REQUIRE_THAT(delta_velocities.singleVariableView(axis)(i, j, k),
                                     Catch::Matchers::WithinAbs(starting_delta_velocities[axis] + change, 1e-12));
                    }
                    // There should be a change in the cells which are +ve neighbours of the cell with a different value
                    else if (i + j + k == 1)
                    {
                        double change = -dt * ((2.0 - 10.0) / cell_width) / (0.5 * (3.0 + 20.0));
                        if (indices[axis] == 1)
                            REQUIRE_THAT(delta_velocities.singleVariableView(axis)(i, j, k),
                                         Catch::Matchers::WithinAbs(starting_delta_velocities[axis] + change, 1e-12));
                        else
                            REQUIRE_THAT(delta_velocities.singleVariableView(axis)(i, j, k),
                                         Catch::Matchers::WithinAbs(starting_delta_velocities[axis], 1e-12));
                    }
                    // All other cells should be unchanged as there zero gradients at their faces
                    else
                    {
                        REQUIRE_THAT(delta_velocities.singleVariableView(axis)(i, j, k),
                                     Catch::Matchers::WithinAbs(starting_delta_velocities[axis], 1e-12));
                    }
                }
            }
        }
    }
}
