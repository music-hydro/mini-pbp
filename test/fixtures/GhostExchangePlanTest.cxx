/**
 * @class GhostExchangePlanTest
 *
 * @brief Convenience functions for tests that utilise GhostExchangePlan
 */

#ifndef GhostExchangePlanTest_H
#define GhostExchangePlanTest_H

#include "GhostExchangePlan.h"

#include "DirectionalArray.h"
#include "MpiTest.cxx"
#include <memory>
#include <mpi.h>

class GhostExchangePlanTest : public MpiTest
{
  public:
    /**
     * @brief Create an arbitrary plan for tests which require one to exist but don't care about its state.
     *
     * @param[in] global_domain - The global domain defining the cells for the entire problem.
     * @returns The arbitrary GhostExchangePlan
     */
    static std::shared_ptr<GhostExchangePlan<double>> arbitraryPlan(const Slab& global_domain)
    {
        // The plan shouldn't matter here
        DirectionalArray<GhostBoundaryConditions> bcs;
        bcs.fill(GhostBoundaryConditions::INNER);
        DirectionalArray<int> neighbours;
        neighbours.fill(0);
        // Equivalent to one rank
        std::array<int, 3> dims = createCartesianDimensions();
        return std::make_shared<GhostExchangePlan<double>>(global_domain, bcs, neighbours, dims, createCartesianTopology(dims, bcs));
    }

    static std::shared_ptr<GhostExchangePlan<double>> arbitraryPlan()
    {
        Slab global_domain({0, 0, 0}, {3, 3, 3});
        return arbitraryPlan(global_domain);
    }

    /**
     * @brief Create an periodic plan for tests which require one to exist.
     *
     * @param[in] global_domain - The global domain defining the cells for the entire problem.
     *
     * @returns The periodic GhostExchangePlan
     */
    static std::shared_ptr<GhostExchangePlan<double>> periodicPlan(const Slab& global_domain)
    {
        DirectionalArray<GhostBoundaryConditions> global_bcs;
        global_bcs.fill(GhostBoundaryConditions::PERIODIC);
        std::array<int, 3> communicator_dimensions(createCartesianDimensions());
        MPI_Comm communicator(createCartesianTopology(communicator_dimensions, global_bcs));
        DirectionalArray<int> nghbrs(neighbours(communicator));
        return std::make_shared<GhostExchangePlan<double>>(global_domain, global_bcs, nghbrs, communicator_dimensions, communicator);
    }
};

#endif  // GhostExchangePlanTest_H
