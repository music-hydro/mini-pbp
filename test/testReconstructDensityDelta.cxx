#include "fixtures/PhysicsBasedPreconditionerTest.cxx"
#include "PhysicsBasedPreconditioner.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <iostream>
#include <string>

TEST_CASE_METHOD(PhysicsBasedPreconditionerTest,
                 "PhysicsBasedPreconditioner::reconstructDensityDelta trivial ones to check pointers remain unchanged")
{
    const int n    = 3;
    const int size = n * n * n;

    std::vector<double> delta_pressure_raw(size);
    std::vector<double> delta_energy_raw(size);
    std::vector<double> delta_rho_raw(size);

    alloc_solution(n, n, n);

    for (int i = 0; i < size; i++)
    {
        delta_pressure_raw[i] = 1;
        delta_energy_raw[i]   = 1;
        delta_rho_raw[i]      = 1;
        // Ensure solution_dPd are not zero to prevent divide by zero
        for (int var = 0; var < 2; var++)
        {
            (*solution_dPd_raw)[i + var * size] = 1;
        }
    }

    Array3D<double> delta_pressure(n, n, n, delta_pressure_raw);
    Array3D<double> delta_energy(n, n, n, delta_energy_raw);
    Array3D<double> delta_rho(n, n, n, delta_rho_raw);

    PhysicsBasedPreconditioner pbp(dt, ndim, nmom, use_mhd, cell_widths, *solution, *solution_dPd, *squared_sound_speed);

    REQUIRE_NOTHROW(pbp.reconstructDensityDelta(delta_pressure, delta_energy, delta_rho));

    // Verify that looping through row-major i,j,k remains contiguous.
    int counter = 0;
    for (int k = 0; k < n; k++)
    {
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < n; i++)
            {
                // delta_pressure
                REQUIRE(delta_pressure(i, j, k) == delta_pressure_raw[counter]);
                REQUIRE(&delta_pressure(i, j, k) == &delta_pressure_raw[counter]);
                REQUIRE(delta_pressure(i, j, k) == delta_pressure_raw[counter]);
                REQUIRE(&delta_pressure(i, j, k) == &delta_pressure_raw[counter]);

                // delta_energy
                REQUIRE(delta_energy(i, j, k) == delta_energy_raw[counter]);
                REQUIRE(&delta_energy(i, j, k) == &delta_energy_raw[counter]);
                REQUIRE(delta_energy(i, j, k) == delta_energy_raw[counter]);
                REQUIRE(&delta_energy(i, j, k) == &delta_energy_raw[counter]);

                // delta_rho
                REQUIRE(delta_rho(i, j, k) == delta_rho_raw[counter]);
                REQUIRE(&delta_rho(i, j, k) == &delta_rho_raw[counter]);
                REQUIRE(delta_rho(i, j, k) == delta_rho_raw[counter]);
                REQUIRE(&delta_rho(i, j, k) == &delta_rho_raw[counter]);

                counter++;
            }
        }
    }
}

TEST_CASE_METHOD(PhysicsBasedPreconditionerTest, "PhysicsBasedPreconditioner::reconstructDensityDelta")
{
    const int ni      = 3;
    const int nj      = 4;
    const int nk      = 5;
    const size_t size = ni * nj * nk;

    std::vector<double> delta_pressure_raw(size);
    std::vector<double> delta_energy_raw(size);
    std::vector<double> delta_rho_raw(size);

    Array3D<double> delta_pressure(ni, nj, nk, delta_pressure_raw);
    Array3D<double> delta_energy(ni, nj, nk, delta_energy_raw);
    Array3D<double> delta_rho(ni, nj, nk, delta_rho_raw);

    alloc_solution(ni, nj, nk);

    delta_pressure.fill(2.0);
    solution_dPd->singleVariableView(PhysicsBasedPreconditioner::n_dPdenergy()).fill(3.0);
    delta_energy.fill(4.0);
    solution_dPd->singleVariableView(PhysicsBasedPreconditioner::n_dPdrho()).fill(5.0);

    PhysicsBasedPreconditioner pbp(dt, ndim, nmom, use_mhd, cell_widths, *solution, *solution_dPd, *squared_sound_speed);

    REQUIRE_NOTHROW(pbp.reconstructDensityDelta(delta_pressure, delta_energy, delta_rho));

    double expected_delta_rho = (2.0 - 3.0 * 4.0) / 5.0;  // -2.0
    for (int k = 0; k < nk; k++)
        for (int j = 0; j < nj; j++)
            for (int i = 0; i < ni; i++)
                REQUIRE_THAT(delta_rho(i, j, k), Catch::Matchers::WithinAbs(expected_delta_rho, 1e-12));
}
