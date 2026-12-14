#include "fixtures/PhysicsBasedPreconditionerTest.cxx"
#include "PhysicsBasedPreconditioner.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

TEST_CASE_METHOD(PhysicsBasedPreconditionerTest,
                 "PhysicsBasedPreconditioner::reconstructEnergyDelta trivial ones to check pointers remain unchanged")
{
    // Define the problem
    int n    = 3;
    int size = n * n * n;

    // Allocate a 1D array equal to the size of a 3D array
    std::vector<double> preconditioned_delta_pressure_raw(size);
    std::vector<double> dp_rhs_press_raw(size);
    std::vector<double> delta_energy_raw(size);
    std::vector<double> expected_energy(size);

    alloc_solution(n, n, n);

    // Initialise arrays
    for (int i = 0; i < size; i++)
    {
        preconditioned_delta_pressure_raw[i] = 1;
        dp_rhs_press_raw[i]                  = 1;
        delta_energy_raw[i]                  = 1;
        expected_energy[i]                   = 1;
        // Ensure solutions are not zero to prevent divide by zero
        for (int var = 0; var < 3; var++)
        {
            (*solution_raw)[i + var * size] = 1;
        }
        for (int var = 0; var < 2; var++)
        {
            (*solution_dPd_raw)[i + var * size] = 1;
        }
    }

    Array3D<double> preconditioned_delta_pressure(n, n, n, preconditioned_delta_pressure_raw);
    Array3D<double> dp_rhs_press(n, n, n, dp_rhs_press_raw);
    Array3D<double> delta_energy(n, n, n, delta_energy_raw);

    PhysicsBasedPreconditioner pbp(dt, ndim, nmom, use_mhd, cell_widths, *solution, *solution_dPd, *squared_sound_speed);

    REQUIRE_NOTHROW(pbp.reconstructEnergyDelta(preconditioned_delta_pressure, dp_rhs_press, delta_energy));

    PackedVariablesWithGhosts new_solution = pbp.solution();

    int n_rho      = pbp.n_rho();
    int n_pressure = pbp.n_pressure();

    Array3D<double> solution_press     = (*solution).singleVariableView(n_pressure);
    Array3D<double> solution_rho       = (*solution).singleVariableView(n_rho);
    Array3D<double> new_solution_press = new_solution.singleVariableView(n_pressure);
    Array3D<double> new_solution_rho   = new_solution.singleVariableView(n_rho);

    // Verify that looping through row-major i,j,k remains contiguous.
    int counter = 0;
    for (int k = 0; k < n; k++)
    {
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < n; i++)
            {
                // delta_prec
                REQUIRE(preconditioned_delta_pressure(i, j, k) == preconditioned_delta_pressure_raw[counter]);
                REQUIRE(&preconditioned_delta_pressure(i, j, k) == &preconditioned_delta_pressure_raw[counter]);

                // solution
                REQUIRE(solution_press(i, j, k) == (*solution_raw)[counter + size * n_pressure]);
                REQUIRE(&solution_press(i, j, k) == &(*solution_raw)[counter + size * n_pressure]);
                REQUIRE(solution_rho(i, j, k) == (*solution_raw)[counter + size * n_rho]);
                REQUIRE(&solution_rho(i, j, k) == &(*solution_raw)[counter + size * n_rho]);
                REQUIRE(new_solution_press(i, j, k) == (*solution_raw)[counter + size * n_pressure]);
                REQUIRE(&new_solution_press(i, j, k) == &(*solution_raw)[counter + size * n_pressure]);
                REQUIRE(new_solution_rho(i, j, k) == (*solution_raw)[counter + size * n_rho]);
                REQUIRE(&new_solution_rho(i, j, k) == &(*solution_raw)[counter + size * n_rho]);

                // dp_rhs
                REQUIRE(dp_rhs_press(i, j, k) == dp_rhs_press_raw[counter]);
                REQUIRE(&dp_rhs_press(i, j, k) == &dp_rhs_press_raw[counter]);

                // delta_vars
                REQUIRE(delta_energy(i, j, k) == delta_energy_raw[counter]);
                REQUIRE(&delta_energy(i, j, k) == &delta_energy_raw[counter]);

                counter++;
            }
        }
    }
}

TEST_CASE_METHOD(PhysicsBasedPreconditionerTest, "PhysicsBasedPreconditioner::reconstructEnergyDelta")
{
    const int ni      = 3;
    const int nj      = 4;
    const int nk      = 5;
    const size_t size = ni * nj * nk;

    std::vector<double> delta_pressure_raw(size);
    std::vector<double> dp_rhs_press_raw(size);
    std::vector<double> delta_energy_raw(size);

    Array3D<double> delta_pressure(ni, nj, nk, delta_pressure_raw);
    Array3D<double> dp_rhs_press(ni, nj, nk, dp_rhs_press_raw);
    Array3D<double> delta_energy(ni, nj, nk, delta_energy_raw);

    alloc_solution(ni, nj, nk);

    delta_pressure.fill(2.0E3);
    dp_rhs_press.fill(3.0E3);
    solution->singleVariableView(PhysicsBasedPreconditioner::n_rho()).fill(4.0E3);
    solution->singleVariableView(PhysicsBasedPreconditioner::n_pressure()).fill(5.0E3);
    delta_energy.fill(100.0E3);

    PhysicsBasedPreconditioner pbp(0.1, ndim, nmom, use_mhd, cell_widths, *solution, *solution_dPd, *squared_sound_speed);

    REQUIRE_NOTHROW(pbp.reconstructEnergyDelta(delta_pressure, dp_rhs_press, delta_energy));

    // Calculated with pen, paper and calculator. Not this depends on the value of the squared sound speed which is currently hardcoded.
    double expected_delta_energy = 100.0E3 + 2.10275175E-08;
    for (int k = 0; k < nk; k++)
        for (int j = 0; j < nj; j++)
            for (int i = 0; i < ni; i++)
                REQUIRE_THAT(delta_energy(i, j, k), Catch::Matchers::WithinRel(expected_delta_energy, 1e-12));
}
