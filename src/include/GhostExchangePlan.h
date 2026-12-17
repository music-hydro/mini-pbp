/**
 * @class GhostExchangePlan
 *
 * @brief Defines the plan for exchanging ghost cells between MPI ranks.
 */

#ifndef GhostExchangePlan_H
#define GhostExchangePlan_H

#include "Array2D.h"
#include "DirectionalArray.h"
#include "MpiType.h"
#include "Slab.h"
#include <array>
#include <mpi.h>
#include <stdexcept>

/// @brief The boundary conditions used to define how ghost cells are populated.
enum GhostBoundaryConditions
{
    ODD_PARITY,   ///< Ghosts cells are populated as = -1 * boundary cells.
    EVEN_PARITY,  ///< Ghosts cells are populated as  = boundary cells.
    PERIODIC,     ///< Ghost cells are exchanged with neighbours on the opposite boundary.
    INNER         ///< Ghost cells are exchanged with neighbouring cells at an inner boundary.
};

template<typename T>
class GhostExchangePlan
{
    friend class Array3DWithGhostsTest;
    friend class MpiTest;

  public:
    /**
     * @brief Constructor
     *
     * @details `boundary_conditions` and `neighbours` should have the
     *          following structure:
     *              {-x, +x, -y, +y, -z, +z}
     *
     * @param[in] global_domain - The slab which defines the global domain (i.e. including all cells).
     * @param[in] global_boundary_conditions - The global boundary conditions.
     * @param[in] neighbours - The neighbouring MPI ranks for the current process.
     * @param[in] communicator_dimensions - The dimensions of the MPI communicator.
     * @param[in] communicator - The MPI communicator for this plan.
     */
    GhostExchangePlan(const Slab& global_domain,
                      const DirectionalArray<GhostBoundaryConditions>& global_boundary_conditions,
                      const DirectionalArray<int>& neighbours,
                      const std::array<int, 3> communicator_dimensions,
                      const MPI_Comm& communicator) :
        m_instance_guard(m_instance_exists),
        m_communicator(communicator),
        m_my_rank(getMyRank()),
        m_communicator_dimensions(communicator_dimensions),
        m_neighbours(neighbours),
        m_global_domain(global_domain),
        m_local_domain(determineLocalDomain()),
        m_global_boundary_conditions(global_boundary_conditions),
        m_local_boundary_conditions(determineLocalBCs()),
        m_ghosts_to_send({Array2D<T>(m_local_domain.extent(1), m_local_domain.extent(2)),
                          Array2D<T>(m_local_domain.extent(1), m_local_domain.extent(2)),
                          Array2D<T>(m_local_domain.extent(0), m_local_domain.extent(2)),
                          Array2D<T>(m_local_domain.extent(0), m_local_domain.extent(2)),
                          Array2D<T>(m_local_domain.extent(0), m_local_domain.extent(1)),
                          Array2D<T>(m_local_domain.extent(0), m_local_domain.extent(1))})
    {
    }

    /**
     * @brief Destructor
     */
    ~GhostExchangePlan()
    { m_instance_exists = false; }

    // Delete copy and move constructors
    GhostExchangePlan(const GhostExchangePlan&)             = delete;
    GhostExchangePlan(GhostExchangePlan&&)                  = delete;
    GhostExchangePlan& operator =(const GhostExchangePlan&) = delete;
    GhostExchangePlan& operator =(GhostExchangePlan&&)      = delete;

    /**
     * @brief Get the global indices of a neighbouring cell in a given direction along an axis.
     *
     * @param[in] i - The local cell index in the first dimension.
     * @param[in] j - The local cell index in the second dimension.
     * @param[in] k - The local cell index in the third dimension.
     * @param[in] axis - The axis along which to look for neighbours.
     * @param[in] direction - The direction in which along the axis to look for neighbours.
     */
    std::array<int, 3> neighbourCellPosition(const int& i,
                                             const int& j,
                                             const int& k,
                                             const unsigned int& axis,
                                             const Direction& direction) const
    {
        std::array<int, 3> position = {localDomain().start(0) + i, localDomain().start(1) + j, localDomain().start(2) + k};
        position[axis]              = direction == Direction::NEGATIVE ? position[axis] - 1 : position[axis] + 1;
        const int global_start      = globalDomain().start(axis);
        const int global_end        = globalDomain().end(axis);
        int n                       = globalDomain().extent(axis);
        if (globalBoundaryConditions().get(axis, direction) == GhostBoundaryConditions::PERIODIC)
        {
            const int offset = position[axis] - global_start;
            position[axis]   = global_start + ((offset % n) + n) % n;
        }
        else if (position[axis] < global_start || position[axis] >= global_end)
            position[axis] = -1;
        return position;
    }

    /**
     * @brief Get the global boundary conditions for this plan.
     *
     * @return An array of boundary conditions with the following structure:
     *              {-x, +x, -y, +y, -z, +z}
     */
    DirectionalArray<GhostBoundaryConditions> globalBoundaryConditions() const
    { return m_global_boundary_conditions; }

    /**
     * @brief Get the local boundary conditions for this plan.
     *
     * @return An array of boundary conditions with the following structure:
     *              {-x, +x, -y, +y, -z, +z}
     */
    DirectionalArray<GhostBoundaryConditions> localBoundaryConditions() const
    { return m_local_boundary_conditions; }

    /**
     * @brief Get the neighbours for this plan.
     *
     * @details `neighbours` should have the following structure:
     *              {-x, +x, -y, +y, -z, +z}
     */
    DirectionalArray<int> neighbours() const
    { return m_neighbours; }

    /**
     * @brief Get the dimensions of the MPI communicator for this plan.
     */
    std::array<int, 3> communicator_dimensions() const
    { return m_communicator_dimensions; }

    /**
     * @brief Get the MPI communicator for this plan.
     */
    MPI_Comm communicator() const
    { return m_communicator; }

    /**
     * @brief Getter for the current MPI process rank
     */
    int myRank() const
    { return m_my_rank; }

    /**
     * @brief Get the slab which defines the global domain.
     */
    Slab globalDomain() const
    { return m_global_domain; }

    /**
     * @brief Get the slab which defines the local domain (i.e. the section of the global domain owned by this rank).
     */
    Slab localDomain() const
    { return m_local_domain; }

    /**
     * @brief Add a new request to the list of requests
     */
    void addRequest(MPI_Request request)
    { m_requests.push_back(request); }

    /**
     * @brief Get a ghost plane to be sent for a given axis and direction.
     *
     * @param[in] axis - The axis who's plane should be returned {i, j, k} => {0, 1, 2}
     * @param[in] direction - The direction of the requested axis to be returned.
     *
     * @returns A copy of the requested boundary plane.
     */
    Array2D<T>& ghostToSend(const unsigned int& axis, const Direction& direction)
    { return m_ghosts_to_send.get(axis, direction); }

    const Array2D<T>& ghostToSend(const unsigned int& axis, const Direction& direction) const
    { return m_ghosts_to_send.get(axis, direction); }

    /**
     * @brief Ensure no ghost exchanges are in progress, throw if they are.
     */
    void ensureNoGhostExchangeInProgress() const
    {
        if (m_requests.size() > 0) throw std::runtime_error("Ghost exchange requested but exchange is already in progress.");
    }

    /**
     * @brief Wait for all ghost exchanges to finish.
     *
     * @details This is owned by the plan rather than the arrays to ensure only
     *          one ghost exchange happens at a time since they all reuse the
     *          same 2D array memory for the ghosts to be sent.
     */
    void finaliseGhostExchange()
    {
        for (int ridx = 0; ridx < m_requests.size(); ridx++)
        {
            int result = MPI_Wait(&m_requests[ridx], MPI_STATUS_IGNORE);
            if (result != MPI_SUCCESS) throw std::runtime_error("Ghost exchange failed for rank " + std::to_string(m_my_rank));
        }
        // Empty requests once complete
        m_requests.clear();
    }

  private:
    /**
     * @brief RAII guard to ensure only one instance of the GhostExchangePlan class exists at a time.
     *
     * @details Acquires an instance registration during construction and releases it upon
     *          destruction. If an instance is already registered, construction throws a
     *          std::runtime_error. The instance-tracking variable must outlive the guard.
     *          This implementation is not thread-safe.
     */
    class InstanceGuard
    {
      public:
        explicit InstanceGuard(bool& instance_exists) :
            m_instance_exists(instance_exists)
        {
            if (m_instance_exists) throw std::runtime_error("GhostExchangePlan instance already exists");

            m_instance_exists = true;
        }

        ~InstanceGuard()
        { m_instance_exists = false; }

        InstanceGuard(const InstanceGuard&)             = delete;
        InstanceGuard& operator =(const InstanceGuard&) = delete;

      private:
        bool& m_instance_exists;
    };

    /// @brief Tracker to ensure only one plan exists at a time.
    inline static bool m_instance_exists = false;

    /**
     * @brief A guard to prevent member allocation if an instance already exists
     *
     * @details This must be defined before all other non-static member variables.
     */
    InstanceGuard m_instance_guard;
    /// @brief The MPI communicator for this plan.
    const MPI_Comm m_communicator;
    /// @brief The rank of the current process in the communicator.
    const int m_my_rank;
    /// @brief The cartesian dimensions for this plan.
    const std::array<int, 3> m_communicator_dimensions;
    /// @brief The IDs of the current ranks neighbours.
    const DirectionalArray<int> m_neighbours;
    /// @brief The global domain defining the cells for the entire problem.
    const Slab m_global_domain;
    /// @brief The local domain defining the cells for the current rank.
    const Slab m_local_domain;
    /// @brief The boundary conditions for the global domain for the entire problem.
    const DirectionalArray<GhostBoundaryConditions> m_global_boundary_conditions;
    /// @brief The boundary conditions for the local domain for the current rank.
    const DirectionalArray<GhostBoundaryConditions> m_local_boundary_conditions;
    /// @brief The cells on the boundary of the domain owned by this array.
    DirectionalArray<Array2D<T>> m_ghosts_to_send;
    /// @brief Ghost exchange MPI requests to be waited on
    std::vector<MPI_Request> m_requests;

    /**
     * @brief Get the rank of the current MPI process in the communicator
     */
    int getMyRank()
    {
        int my_rank;
        MPI_Comm_rank(m_communicator, &my_rank);
        return my_rank;
    }

    /**
     * @brief Determine the cartesian coordinates of the current MPI rank.
     *
     * @returns The cartesian coordinates of this MPI rank.
     */
    std::array<int, 3> determineCartesianCoordinates()
    {
        std::array<int, 3> coordinates;
        MPI_Cart_coords(m_communicator, m_my_rank, 3, coordinates.data());
        return coordinates;
    }

    /**
     * @brief Determine the local domain for this plan.
     */
    Slab determineLocalDomain()
    {
        std::array<int, 3> local_start, local_end;
        std::array<int, 3> coordinates = determineCartesianCoordinates();
        for (unsigned int axis = 0; axis < 3; axis++)
        {
            int global_start  = m_global_domain.start(axis);
            int global_length = m_global_domain.extent(axis);
            // Start is global start + local length times coordinate
            unsigned int local_n = global_length / m_communicator_dimensions[axis];
            local_start[axis]    = global_start + local_n * coordinates[axis];

            // End is local_start + local length
            local_end[axis] = local_start[axis] + local_n;

            // Add remainder if rank is at a positive global boundary
            if (coordinates[axis] == m_communicator_dimensions[axis] - 1)
                local_end[axis] += global_length % m_communicator_dimensions[axis];
        }
        return Slab(local_start, local_end);
    }

    /**
     * @brief Determine this ranks local boundary conditions based on the global ones and this ranks neighbours.
     *
     * @details This is defined as a static function to ensure the correct state is used to determine the local boundary conditions.
     *
     * @returns The boundary conditions for the local domain for the current rank.
     */
    DirectionalArray<GhostBoundaryConditions> determineLocalBCs()
    {
        // Get the coordinates of this rank in the cartesian MPI topology
        std::array<int, 3> coordinates = determineCartesianCoordinates();

        DirectionalArray<GhostBoundaryConditions> local_bcs;
        local_bcs.fill(GhostBoundaryConditions::INNER);
        for (unsigned int axis = 0; axis < 3U; axis++)
        {
            // Do not link these two if statements as, in a single rank case, these -ve and +ve bounds can be at the same coordinate
            if (coordinates[axis] == 0)
                local_bcs.get(axis, Direction::NEGATIVE) = m_global_boundary_conditions.get(axis, Direction::NEGATIVE);
            if (coordinates[axis] == m_communicator_dimensions[axis] - 1)
                local_bcs.get(axis, Direction::POSITIVE) = m_global_boundary_conditions.get(axis, Direction::POSITIVE);
        }

        // Validate BCs and neighbours. PERIODIC BC should result in neighbours at boundaries.
        for (unsigned int axis_direction = 0; axis_direction < 6; axis_direction++)
        {
            if (m_neighbours[axis_direction] == MPI_PROC_NULL)
            {
                if (local_bcs[axis_direction] == GhostBoundaryConditions::PERIODIC)
                    throw std::invalid_argument("No neighbour found at periodic boundary");

                if (local_bcs[axis_direction] == GhostBoundaryConditions::INNER)
                    throw std::invalid_argument("No neighbour found at inner boundary");
            }
        }
        return local_bcs;
    }
};

#endif  // GhostExchangePlan_H
