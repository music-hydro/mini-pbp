#include "Array3D.h"
#include "Array3DWithGhosts.h"
#include "fixtures/GhostExchangePlanTest.cxx"
#include "fixtures/MpiTest.cxx"
#include "PackedVariables.h"
#include "PhysicsBasedPreconditioner.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

struct CorrectVelocityTestSetup
{
    int ndim, nmom;
    std::array<int, 3> nc;
    size_t size;
    std::shared_ptr<GhostExchangePlan<double>> plan;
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
                             std::shared_ptr<GhostExchangePlan<double>> exchange_plan) :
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

/**
 * @brief Run PhysicsBasedPreconditioner::correctVelocity on the Roberts Dynamo data of one rank and compare to expected results
 *
 * @details Inputs and expected outputs are read from `.dat` files with prefix `file_prefix`.
 *
 * @param[in] file_prefix - The prefix of the files containing inputs and expected outputs.
 * @param[in] plan - The ghost exchange plan required for the chosen number opf ranks (should be periodic in all directions).
 */
void checkAgainstRobertsDynamo(const std::string& file_prefix, std::shared_ptr<GhostExchangePlan<double>> plan)
{
    FILE* inputs_file = fopen((file_prefix + "_inputs.dat").c_str(), "r");
    REQUIRE(inputs_file != nullptr);

    // Static definition of the Roberts Dynamo problem
    unsigned int ndim = 3;
    unsigned int nmom = 3;
    bool use_mhd      = false;
    // The local dimensions change per rank and thus must be read from the file
    std::array<int, 3> extent;
    REQUIRE(fscanf(inputs_file, " local cells %d %d %d", &extent[0], &extent[1], &extent[2]) == 3);
    int ni      = extent[0];
    int nj      = extent[1];
    int nk      = extent[2];
    size_t size = ni * nj * nk;
    CorrectVelocityTestSetup setup(ndim, nmom, use_mhd, extent, plan);

    // Read in solution density
    Array3DWithGhosts<double> sol_rho = setup.pbp.solution().singleVariableView(PhysicsBasedPreconditioner::n_rho());
    for (int k = -1; k <= nk; k++)
    {
        for (int j = -1; j <= nj; j++)
        {
            for (int i = -1; i <= ni; i++)
            {
                // Skip edges and corners
                if ((i == -1 && (j == -1 || k == -1 || j == nj || k == nk)) ||
                    (i == ni && (j == -1 || k == -1 || j == nj || k == nk)) || (j == -1 && (k == -1 || k == nk)) ||
                    (j == nj && (k == -1 || k == nk)))
                    continue;
                REQUIRE(fscanf(inputs_file, " %lf", &sol_rho(i, j, k)));
            }
        }
    }

    // Read in delta pressure
    REQUIRE(fscanf(inputs_file, " Pressure delta") == 0);
    std::vector<double> delta_pressure_raw(size);
    Array3D<double> delta_pressure(ni, nj, nk, delta_pressure_raw);
    for (int k = 0; k < nk; k++)
        for (int j = 0; j < nj; j++)
            for (int i = 0; i < ni; i++)
                REQUIRE(fscanf(inputs_file, " %lf", &delta_pressure(i, j, k)) == 1);

    Array3DWithGhosts<double> delta_pressure_g(delta_pressure, plan);
    delta_pressure_g.exchangeGhostsSynchronously();

    // Read in velocity starting state
    std::vector<double> actual_delta_velocities_raw(ndim * size);
    PackedVariables actual_delta_velocities(actual_delta_velocities_raw, ni, nj, nk);
    for (unsigned int axis = 0; axis < ndim; axis++)
    {
        int ax;
        REQUIRE(fscanf(inputs_file, " Velocity %i", &ax) == 1);
        REQUIRE(ax == axis);
        for (int k = 0; k < nk; k++)
            for (int j = 0; j < nj; j++)
                for (int i = 0; i < ni; i++)
                    REQUIRE(fscanf(inputs_file, " %lf", &actual_delta_velocities.singleVariableView(axis)(i, j, k)));
    }

    // Run correctVelocity
    setup.pbp.correctVelocity(delta_pressure_g, actual_delta_velocities);

    FILE* expected_outputs_file = fopen((file_prefix + "_expected_outputs.dat").c_str(), "r");
    REQUIRE(expected_outputs_file != nullptr);

    // Read in expected output velocities
    for (unsigned int axis = 0; axis < ndim; axis++)
    {
        for (int k = 0; k < nk; k++)
        {
            for (int j = 0; j < nj; j++)
            {
                for (int i = 0; i < ni; i++)
                {
                    double expected_value;
                    REQUIRE(fscanf(expected_outputs_file, " %lf", &expected_value) == 1);
                    REQUIRE_THAT(actual_delta_velocities.singleVariableView(axis)(i, j, k),
                                 Catch::Matchers::WithinRel(expected_value, 1e-12));
                }
            }
        }
    }

    // Validate results
}

TEST_CASE("PhysicsBasedPreconditioner::correctVelocity roberts dynamo problem 1 rank")
{
    int num_ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
    if (num_ranks != 1 && num_ranks != 4) { SKIP("Test requires exactly 1 or 4 ranks"); }

    // MUSIC splits the periodic 16^3 domain 2 x 2 x 1 with rank = 2 * (x block) + (y block), which is the order of a
    // cartesian communicator of dims {2, 2, 1} without reordering
    Slab global_domain({0, 0, 0}, {16, 16, 16});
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

    checkAgainstRobertsDynamo(
        std::string(TEST_DATA_DIR) + "/velocity_correction_roberts_dynamo_" + std::to_string(num_ranks) + "rank_rank" +
            std::to_string(rank),
        std::make_shared<GhostExchangePlan<double>>(global_domain, global_bcs, neighbours, dims, cartesian_communicator));
}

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

    std::array<int, 3> dims                         = MpiTest::createCartesianDimensions();
    MPI_Comm communicator                           = MpiTest::createCartesianTopology(dims, global_bcs);
    std::shared_ptr<GhostExchangePlan<double>> plan =
        std::make_shared<GhostExchangePlan<double>>(global_domain, global_bcs, MpiTest::neighbours(communicator), dims, communicator);
    Slab local_domain                    = plan->localDomain();
    std::array<int, 3> local_cell_counts = {static_cast<int>(local_domain.extent(0)),
                                            static_cast<int>(local_domain.extent(1)),
                                            static_cast<int>(local_domain.extent(2))};

    int my_rank = plan->myRank();
    CorrectVelocityTestSetup setup(3, 3, true, local_cell_counts, plan);

    // Initialise problem
    Array3DWithGhosts<double> sol_rho = setup.pbp.solution().singleVariableView(PhysicsBasedPreconditioner::n_rho());
    sol_rho.fill(2.0);
    std::vector<double> delta_pressure_raw(setup.size);
    // std::vector<double> delta_pressure_raw(local_domain.volume());
    Array3D<double> delta_pressure(setup.nc[0], setup.nc[1], setup.nc[2], delta_pressure_raw);
    // Array3D<double> delta_pressure(local_domain.extent(0), local_domain.extent(1), local_domain.extent(2), delta_pressure_raw);
    delta_pressure.fill(3.0);
    Array3DWithGhosts<double> delta_pressure_g(delta_pressure, plan);
    delta_pressure_g.exchangeGhostsSynchronously();
    std::vector<double> actual_delta_velocities_raw(setup.nmom * setup.size);
    // std::vector<double> actual_delta_velocities_raw(setup.nmom * local_domain.volume());
    PackedVariables actual_delta_velocities(actual_delta_velocities_raw, setup.nc[0], setup.nc[1], setup.nc[2]);
    // PackedVariables actual_delta_velocities(actual_delta_velocities_raw, local_domain.extent(0), local_domain.extent(1), local_domain.extent(2));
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
