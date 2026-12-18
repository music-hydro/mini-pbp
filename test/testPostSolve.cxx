/**
 * @brief Integration tests of the post Trilinos solve section of the preconditioner.
 */

#include "Array3D.h"
#include "fixtures/GhostExchangePlanTest.cxx"
#include "PackedVariables.h"
#include "PhysicsBasedPreconditioner.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <vector>

TEST_CASE("Post-solve section of preconditioner works as expected for roberts dynamo test case")
{
    // Define test scenario
    const double dt              = 4.5228571428571410E-004;
    const unsigned int global_ni = 16, global_nj = 16, global_nk = 16;
    const unsigned int ndim                 = 3;
    const unsigned int nmom                 = 3;
    const bool mhd_enabled                  = true;
    const std::array<double, 3> cell_widths = {0.0625, 0.0625, 0.0625};
    const Slab global_domain({0, 0, 0}, {global_ni, global_nj, global_nk});
    std::shared_ptr<GhostExchangePlan> plan = GhostExchangePlanTest::periodicPlan(global_domain);
    const Slab local_domain                 = plan->localDomain();
    const unsigned int ni                   = local_domain.extent(0);
    const unsigned int nj                   = local_domain.extent(1);
    const unsigned int nk                   = local_domain.extent(2);
    const size_t num_cells                  = local_domain.volume();

    std::vector<double> solution_raw(num_cells * PhysicsBasedPreconditioner::num_sol_vars());
    std::vector<double> solution_dPd_raw(num_cells * PhysicsBasedPreconditioner::num_sol_dPd_vars());
    std::vector<double> squared_sound_speed_raw(num_cells);
    PackedVariablesWithGhosts solution_g(solution_raw, ni, nj, nk, plan);
    PackedVariables solution_dPd(solution_dPd_raw, ni, nj, nk);
    Array3D<double> squared_sound_speed(ni, nj, nk, &squared_sound_speed_raw[0]);
    PhysicsBasedPreconditioner pbp(dt, ndim, nmom, mhd_enabled, cell_widths, solution_g, solution_dPd, squared_sound_speed);

    std::vector<double> dp_rhs_press_raw(num_cells);
    Array3D<double> dp_rhs_press(ni, nj, nk, dp_rhs_press_raw);

    std::vector<double> preconditioned_delta_pressure_raw(num_cells);
    Array3D<double> preconditioned_delta_pressure(ni, nj, nk, preconditioned_delta_pressure_raw);
    Array3DWithGhosts<double> preconditioned_delta_pressure_g(preconditioned_delta_pressure, plan);

    std::vector<double> delta_vars_raw(num_cells * PhysicsBasedPreconditioner::num_sol_vars());
    PackedVariables delta_vars(delta_vars_raw, ni, nj, nk);
    PackedVariables velocity_vars(delta_vars, PhysicsBasedPreconditioner::n_vel_i(), 3);

    Array3DWithGhosts<double> solution_pressure_g = solution_g.singleVariableView(PhysicsBasedPreconditioner::n_pressure());
    Array3DWithGhosts<double> solution_rho_g      = solution_g.singleVariableView(PhysicsBasedPreconditioner::n_rho());
    Array3D<double> delta_energy                  = delta_vars.singleVariableView(PhysicsBasedPreconditioner::n_energy());
    Array3D<double> delta_rho                     = delta_vars.singleVariableView(PhysicsBasedPreconditioner::n_rho());
    Array3D<double> delta_vel_i                   = velocity_vars.singleVariableView(0);
    Array3D<double> delta_vel_j                   = velocity_vars.singleVariableView(1);
    Array3D<double> delta_vel_k                   = velocity_vars.singleVariableView(2);
    Array3D<double> solution_dPdrho               = solution_dPd.singleVariableView(PhysicsBasedPreconditioner::n_dPdrho());
    Array3D<double> solution_energy               = solution_dPd.singleVariableView(PhysicsBasedPreconditioner::n_dPdenergy());

    // Determine MPI setup
    int num_ranks;
    int rank;
    MPI_Comm_size(plan->communicator(), &num_ranks);
    MPI_Comm_rank(plan->communicator(), &rank);
    if (num_ranks != 1 && num_ranks != 4) { SKIP("Test requires exactly 1 or 4 ranks"); }

    // Read input data from file
    std::string file_prefix = std::string(TEST_DATA_DIR) + "/post_solve_roberts_dynamo_" + std::to_string(num_ranks) +
                              "rank_rank" + std::to_string(rank);
    FILE* inputs_file       = fopen((file_prefix + "_inputs.dat").c_str(), "r");
    REQUIRE(inputs_file != nullptr);
    // Read the first line
    REQUIRE(fscanf(inputs_file,
                   " delta_press sol_pressure sol_rho dp_rhs_press delta_energy delta_rho delta_vel_i, delta_vel_j delta_vel_k "
                   "sol_dPdrho sol_dPdenergy squared_sound_speed") == 0);
    for (int k = 0; k < nk; k++)
    {
        for (int j = 0; j < nj; j++)
        {
            for (int i = 0; i < ni; i++)
            {
                // Reads each row of the input file ensuring there are 4 columns in each
                REQUIRE(fscanf(inputs_file,
                               "%lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf",
                               &preconditioned_delta_pressure(i, j, k),
                               &solution_pressure_g(i, j, k),
                               &solution_rho_g(i, j, k),
                               &dp_rhs_press(i, j, k),
                               &delta_energy(i, j, k),
                               &delta_rho(i, j, k),
                               &delta_vel_i(i, j, k),
                               &delta_vel_j(i, j, k),
                               &delta_vel_k(i, j, k),
                               &solution_dPdrho(i, j, k),
                               &solution_energy(i, j, k),
                               &squared_sound_speed(i, j, k)) == 12);
            }
        }
    }
    fclose(inputs_file);

    // Populate halos
    solution_pressure_g.exchangeGhostsSynchronously();
    solution_rho_g.exchangeGhostsSynchronously();
    preconditioned_delta_pressure_g.exchangeGhostsSynchronously();

    // Energy delta
    pbp.reconstructEnergyDelta(preconditioned_delta_pressure, dp_rhs_press, delta_energy);
    // velocity correction
    pbp.correctVelocity(preconditioned_delta_pressure_g, velocity_vars);
    // density delta
    pbp.reconstructDensityDelta(preconditioned_delta_pressure, delta_energy, delta_rho);

    // Compare with expected outputs
    FILE* expected_outputs_file = fopen((file_prefix + "_expected_outputs.dat").c_str(), "r");
    REQUIRE(fscanf(expected_outputs_file, " delta_energy delta_rho delta_vel_i, delta_vel_j delta_vel_k") == 0);
    for (int k = 0; k < nk; k++)
    {
        for (int j = 0; j < nj; j++)
        {
            for (int i = 0; i < ni; i++)
            {
                CAPTURE(i, j, k);
                double expected_delta_energy, expected_delta_rho, expected_delta_vel_i, expected_delta_vel_j,
                    expected_delta_vel_k;
                REQUIRE(fscanf(expected_outputs_file,
                               "%lf %lf %lf %lf %lf",
                               &expected_delta_energy,
                               &expected_delta_rho,
                               &expected_delta_vel_i,
                               &expected_delta_vel_j,
                               &expected_delta_vel_k) == 5);
                REQUIRE_THAT(delta_energy(i, j, k), Catch::Matchers::WithinRel(expected_delta_energy, 1e-11));
                REQUIRE_THAT(delta_rho(i, j, k), Catch::Matchers::WithinRel(expected_delta_rho, 1e-12));
                REQUIRE_THAT(delta_vel_i(i, j, k), Catch::Matchers::WithinRel(expected_delta_vel_i, 1e-12));
                REQUIRE_THAT(delta_vel_j(i, j, k), Catch::Matchers::WithinRel(expected_delta_vel_j, 1e-12));
                REQUIRE_THAT(delta_vel_k(i, j, k), Catch::Matchers::WithinRel(expected_delta_vel_k, 1e-12));
            }
        }
    }
    fclose(expected_outputs_file);
}
