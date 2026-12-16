
#include "fixtures/GhostExchangePlanTest.cxx"
#include "fixtures/PhysicsBasedPreconditionerTest.cxx"
#include "PhysicsBasedPreconditioner.h"
#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

TEST_CASE_METHOD(PhysicsBasedPreconditionerTest,
                 "PhysicsBasedPreconditioner::PhysicsBasedPreconditioner throws if solution is not a valid size")
{
    int n    = 2;
    int size = n * n * n;
    std::vector<double> invalid_solution_raw(size);
    PackedVariablesWithGhosts invalid_solution(invalid_solution_raw, n, n, n, GhostExchangePlanTest::arbitraryPlan());

    alloc_solution(n, n, n);

    REQUIRE_THROWS_WITH(
        PhysicsBasedPreconditioner(
            1.0, 3, 3, false, {1.0, 1.0, 1.0}, invalid_solution, *solution_dPd, *squared_sound_speed, *bc_is_reflective),
        Catch::Matchers::ContainsSubstring("Solution should contain exactly " +
                                           std::to_string(PhysicsBasedPreconditioner::num_sol_vars())));
}

TEST_CASE_METHOD(PhysicsBasedPreconditionerTest,
                 "PhysicsBasedPreconditioner::PhysicsBasedPreconditioner throws if solution_dPd is not a valid size")
{
    int n    = 2;
    int size = n * n * n;
    std::vector<double> invalid_solution_dPd_raw(size);
    PackedVariables invalid_solution_dPd(invalid_solution_dPd_raw, n, n, n);

    alloc_solution(n, n, n);

    REQUIRE_THROWS_WITH(
        PhysicsBasedPreconditioner(
            1.0, 3, 3, false, {1.0, 1.0, 1.0}, *solution, invalid_solution_dPd, *squared_sound_speed, *bc_is_reflective),
        Catch::Matchers::ContainsSubstring("Solution gradients should contain exactly 2 variables"));
}

TEST_CASE_METHOD(PhysicsBasedPreconditionerTest,
                 "PhysicsBasedPreconditioner::PhysicsBasedPreconditioner rejects invalid input ndim and/or nmom")
{
    alloc_solution(3, 3, 3);

    for (const auto [ndim, nmom, expected_err] : std::array<std::tuple<unsigned int, unsigned int, std::string>, 5> {
             {{1, 3, "ndim must be 2 or 3"},
              {4, 3, "ndim must be 2 or 3"},
              {3, 1, "nmom must be 2 or 3"},
              {3, 4, "nmom must be 2 or 3"},
              {3, 2, "nmom must be at least ndim"}}
    })
    {
        REQUIRE_THROWS_WITH(
            PhysicsBasedPreconditioner(
                1.0, ndim, nmom, false, {1.0, 1.0, 1.0}, *solution, *solution_dPd, *squared_sound_speed, *bc_is_reflective),
            Catch::Matchers::ContainsSubstring(expected_err));
    }
}
