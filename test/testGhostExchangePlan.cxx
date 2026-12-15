#include "DirectionalArray.h"
#include "fixtures/MpiTest.cxx"
#include "GhostExchangePlan.h"
#include "Slab.h"
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <mpi.h>
#include <string>
#include <type_traits>

// Test copy and move constructors have been deleted
static_assert(!std::is_copy_constructible_v<GhostExchangePlan<double>>);
static_assert(!std::is_copy_assignable_v<GhostExchangePlan<double>>);
static_assert(!std::is_move_constructible_v<GhostExchangePlan<double>>);
static_assert(!std::is_move_assignable_v<GhostExchangePlan<double>>);

TEST_CASE_METHOD(MpiTest, "Only one instance of GhostExchangePlan can exists at any time")
{
    {
        GhostExchangePlan<double> plan_1(m_global_domain_slab, m_global_bcs, m_neighbours, m_dimensions, m_cartesian_communicator);
        REQUIRE_THROWS_WITH(
            GhostExchangePlan<double>(m_global_domain_slab, m_global_bcs, m_neighbours, m_dimensions, m_cartesian_communicator),
            Catch::Matchers::ContainsSubstring("GhostExchangePlan instance already exists"));
    }
    REQUIRE_NOTHROW(GhostExchangePlan<double>(m_global_domain_slab, m_global_bcs, m_neighbours, m_dimensions, m_cartesian_communicator));
}

TEST_CASE_METHOD(MpiTest, "GhostExchangePlan::neighbourCellPosition returns the correct positions")
{
    int num_ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
    if (num_ranks != 4) { SKIP("Test requires exactly 4 ranks"); }

    const std::array<int, 3> global_start {11, 23, 37};
    std::array<int, 3> global_end;
    for (unsigned int axis = 0; axis < 3; ++axis)
        global_end[axis] = global_start[axis] + 2 * m_dimensions[axis];
    Slab global_slab(global_start, global_end);
    DirectionalArray<GhostBoundaryConditions> global_bcs {
        {GhostBoundaryConditions::EVEN_PARITY,
         GhostBoundaryConditions::EVEN_PARITY,
         GhostBoundaryConditions::PERIODIC,
         GhostBoundaryConditions::PERIODIC,
         GhostBoundaryConditions::ODD_PARITY,
         GhostBoundaryConditions::ODD_PARITY}
    };
    GhostExchangePlan<double> my_plan(global_slab, global_bcs, m_neighbours, m_dimensions, m_cartesian_communicator);
    Slab local_domain = my_plan.localDomain();

    // Test one axis at a time
    for (unsigned int axis = 0; axis < 3; ++axis)
    {
        // Populate a cell position in the centre of the local domain
        std::array<int, 3> local_cell;
        for (unsigned int other_axis = 0; other_axis < 3; ++other_axis)
            local_cell[other_axis] = local_domain.extent(other_axis) / 2;

        // Test one direction at a time
        for (Direction direction : {Direction::NEGATIVE, Direction::POSITIVE})
        {
            // Set the current axis index to the local boundary
            local_cell[axis] = direction == Direction::NEGATIVE ? 0 : local_domain.extent(axis) - 1;

            // initialise the expected position to the global original local cell position in global coordinates
            std::array<int, 3> expected;
            for (unsigned int other_axis = 0; other_axis < 3; ++other_axis)
                expected[other_axis] = local_domain.start(other_axis) + local_cell[other_axis];

            // Check if the current rank is at a global boundary in the current direction
            const bool rank_at_global_boundary = direction == Direction::NEGATIVE ?
                                                     m_cartesian_coordinates[axis] == 0 :
                                                     m_cartesian_coordinates[axis] == m_dimensions[axis] - 1;

            if (!rank_at_global_boundary)
            {
                // If we're at an inner boundary, set the expected index one step in the current direction
                expected[axis] = direction == Direction::NEGATIVE ? local_domain.start(axis) - 1 : local_domain.end(axis);
            }
            else if (global_bcs.get(axis, direction) == GhostBoundaryConditions::PERIODIC)
            {
                // If we're at a periodic boundary, set the expected index to the index at the opposite global boundary
                expected[axis] = direction == Direction::NEGATIVE ? global_slab.end(axis) - 1 : global_slab.start(axis);
            }
            else
            {
                // If we're at a global boundary that is not periodic we should have no neighbour (i.e. -1)
                expected[axis] = -1;
            }

            const std::array<int, 3> actual =
                my_plan.neighbourCellPosition(local_cell[0], local_cell[1], local_cell[2], axis, direction);
            INFO("axis=" + std::to_string(axis) + ", direction=" + std::to_string(static_cast<int>(direction)) +
                 ", coordinates={" + std::to_string(m_cartesian_coordinates[0]) + ", " +
                 std::to_string(m_cartesian_coordinates[1]) + ", " + std::to_string(m_cartesian_coordinates[2]) + "}");
            REQUIRE(actual == expected);
        }
    }
}

TEST_CASE_METHOD(MpiTest, "GhostExchangePlan Constructor throws for boundary without a required neighbour")
{
    DirectionalArray<int> invalid_neighbours;
    invalid_neighbours.fill(MPI_PROC_NULL);
    std::string expected_error_message;

    std::array<int, 3> global_end;
    for (unsigned int axis = 0; axis < 3; ++axis)
        global_end[axis] = 2 * m_dimensions[axis];
    Slab global_slab({0, 0, 0}, global_end);
    DirectionalArray<GhostBoundaryConditions> global_bcs {
        {GhostBoundaryConditions::EVEN_PARITY,
         GhostBoundaryConditions::EVEN_PARITY,
         GhostBoundaryConditions::PERIODIC,
         GhostBoundaryConditions::PERIODIC,
         GhostBoundaryConditions::ODD_PARITY,
         GhostBoundaryConditions::ODD_PARITY}
    };

    // Test one axis at a time
    for (unsigned int axis = 0; axis < 3; ++axis)
    {
        global_bcs.fill(GhostBoundaryConditions::PERIODIC);
        expected_error_message = "No neighbour found at periodic boundary";
        // The first error will come from the -ve ith direction. Therefore, the error message depends on
        // the valid neighbours in that direction. I.e. if the valid neighbours exists, the local boundary
        // will have been set to INNER.
        if (m_neighbours.get(0U, Direction::NEGATIVE) != MPI_PROC_NULL)
            expected_error_message = "No neighbour found at inner boundary";
    }

    SECTION("INNER boundary without neighbour")
    {
        global_bcs.fill(GhostBoundaryConditions::INNER);
        expected_error_message = "No neighbour found at inner boundary";
    }

    REQUIRE_THROWS_WITH(
        GhostExchangePlan<double>(m_global_domain_slab, global_bcs, invalid_neighbours, m_dimensions, m_cartesian_communicator),
        Catch::Matchers::ContainsSubstring(expected_error_message));
}

TEST_CASE_METHOD(MpiTest, "GhostExchangePlan Verify local domain and bcs are correct")
{
    DirectionalArray<GhostBoundaryConditions> global_bcs;
    global_bcs.fill(GhostBoundaryConditions::EVEN_PARITY);

    // No divisible by 8 to allow testing where the remainder is placed.
    Slab global_domain({0, 0, 0}, {31, 41, 31});
    GhostExchangePlan<double> plan(global_domain, global_bcs, m_neighbours, m_dimensions, m_cartesian_communicator);

    // Expected result will differ for each rank depending on the total number of ranks
    int num_ranks;
    MPI_Comm_size(m_cartesian_communicator, &num_ranks);
    int rank = plan.myRank();

    std::array<int, 3> expected_start;
    std::array<int, 3> expected_end;
    DirectionalArray<GhostBoundaryConditions> expected_local_bcs = global_bcs;
    if (num_ranks == 1)
    {
        expected_start = global_domain.start();
        expected_end   = global_domain.end();
    }


    // Domain is broken down in only the first 2 dimensions (i and j)
    if (num_ranks == 4)
    {
        if (rank == 0)
        {
            expected_start                                 = {0, 0, 0};
            expected_end                                   = {15, 20, 31};
            expected_local_bcs.get(0, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(1, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
        }
        else if (rank == 1)
        {
            expected_start                                 = {0, 20, 0};
            expected_end                                   = {15, 41, 31};
            expected_local_bcs.get(0, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(1, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
        }
        else if (rank == 2)
        {
            expected_start                                 = {15, 0, 0};
            expected_end                                   = {31, 20, 31};
            expected_local_bcs.get(0, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(1, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
        }
        else if (rank == 3)
        {
            expected_start                                 = {15, 20, 0};
            expected_end                                   = {31, 41, 31};
            expected_local_bcs.get(0, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(1, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
        }
    }

    // Domain is broken down in all 3 dimensions (i, then k, then j)
    if (num_ranks == 8)
    {
        if (rank == 0)
        {
            expected_start                                 = {0, 0, 0};
            expected_end                                   = {15, 20, 15};
            expected_local_bcs.get(0, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(1, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(2, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
        }
        else if (rank == 1)
        {
            expected_start                                 = {0, 0, 15};
            expected_end                                   = {15, 20, 31};
            expected_local_bcs.get(0, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(1, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(2, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
        }
        else if (rank == 2)
        {
            expected_start                                 = {0, 20, 0};
            expected_end                                   = {15, 41, 15};
            expected_local_bcs.get(0, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(1, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(2, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
        }
        else if (rank == 3)
        {
            expected_start                                 = {0, 20, 15};
            expected_end                                   = {15, 41, 31};
            expected_local_bcs.get(0, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(1, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(2, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
        }
        else if (rank == 4)
        {
            expected_start                                 = {15, 0, 0};
            expected_end                                   = {31, 20, 15};
            expected_local_bcs.get(0, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(1, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(2, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
        }
        else if (rank == 5)
        {
            expected_start                                 = {15, 0, 15};
            expected_end                                   = {31, 20, 31};
            expected_local_bcs.get(0, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(1, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(2, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
        }
        else if (rank == 6)
        {
            expected_start                                 = {15, 20, 0};
            expected_end                                   = {31, 41, 15};
            expected_local_bcs.get(0, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(1, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(2, Direction::POSITIVE) = GhostBoundaryConditions::INNER;
        }
        else if (rank == 7)
        {
            expected_start                                 = {15, 20, 15};
            expected_end                                   = {31, 41, 31};
            expected_local_bcs.get(0, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(1, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
            expected_local_bcs.get(2, Direction::NEGATIVE) = GhostBoundaryConditions::INNER;
        }
    }

    // Local boundary conditions
    REQUIRE(expected_local_bcs == plan.localBoundaryConditions());

    CAPTURE(rank, num_ranks);
    for (unsigned int axis = 0; axis < 3; axis++)
    {
        // Local domain
        REQUIRE(expected_start[axis] == plan.localDomain().start(axis));
        REQUIRE(expected_end[axis] == plan.localDomain().end(axis));
    }
}
