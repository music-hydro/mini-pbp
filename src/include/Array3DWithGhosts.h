/**
 * @class Array3DWithGhosts
 *
 * @brief Provides a 3D view on a 1D array with custom bounds and ghost cells for MPI domain decomposition
 */

#ifndef Array3DWithGhosts_H
#define Array3DWithGhosts_H

#include "Array2D.h"
#include "Array3D.h"
#include "DirectionalArray.h"
#include "GhostExchangePlan.h"
#include "MpiType.h"
#include "Slab.h"
#include <array>
#include <memory>
#include <mpi.h>
#include <stdexcept>

template<typename T>
class Array3DWithGhosts : public Array3D<T>
{
    friend class Array3DWithGhostsTest;

  public:
    /**
     * @brief Constructs an Array3DWithGhosts from an Array3D and a GhostExchangePlan.
     *
     * @details Pre-allocates ghost cell arrays bases on the bounds set within
     *          the plan.
     *
     * @param[in] inner_array - The 3D view of the array without ghost cells.
     * @param[in] plan - The plan defining how ghost cells should be exchanged.
     */
    Array3DWithGhosts(const Array3D<T>& inner_array, std::shared_ptr<GhostExchangePlan<T>> plan) :
        Array3D<T>(inner_array),
        m_plan(plan),
        m_ghosts({Array2D<T>(m_plan->localDomain().extent(1), m_plan->localDomain().extent(2)),
                  Array2D<T>(m_plan->localDomain().extent(1), m_plan->localDomain().extent(2)),
                  Array2D<T>(m_plan->localDomain().extent(0), m_plan->localDomain().extent(2)),
                  Array2D<T>(m_plan->localDomain().extent(0), m_plan->localDomain().extent(2)),
                  Array2D<T>(m_plan->localDomain().extent(0), m_plan->localDomain().extent(1)),
                  Array2D<T>(m_plan->localDomain().extent(0), m_plan->localDomain().extent(1))})
    {
        if (this->m_is_sub_array) throw std::invalid_argument("A sub array cannot be used to create an array with ghosts");
    }

    /**
     * @brief access operator to return a reference to the given element.
     *
     * @details The values for indices overlapping within ghost are returned
     *          from the respective contiguous slab arrays, rather than the
     *          bulk array.
     *
     *          Note that the axes are ordered in priority as i->j->k. For
     *          example, any cell within an ith axis ghost plane will be
     *          returned from that plane. If a cell is not in an ith axis ghost
     *          plane but is in a jth axis ghost plane it will be returned from
     *          sed plane. Finally, if a cell is neither in an ith or jth axis
     *          ghost plane, but is in a kth axis ghost plane, only then will
     *          it be returned from that kth axis ghost plane.
     *
     *          For safety, we have added a check that the indices are not
     *          out of the slabs bounds. However, this will likely have a big
     *          negative hit on performance and should be revisited.
     *
     * @param i - The index in the first dimension.
     * @param j - The index in the second dimension.
     * @param k - The index in the third dimension.
     *
     * @return Reference to the element at the requested 3D coordinates
     */
    T& operator ()(int i, int j, int k) override
    {
        std::array<int, 3> indices = {i, j, k};
        for (unsigned int axis = 0; axis < 3; ++axis)
        {
            Direction direction;
            if (!determineAxisDirection(indices[axis], axis, direction)) continue;

            Array2D<T>& current_ghost = ghost(axis, direction);
            switch (axis)
            {
                case 0: return current_ghost(j, k);
                case 1: return current_ghost(i, k);
                case 2: return current_ghost(i, j);
            }
        }

        return this->Array3D<T>::operator ()(i, j, k);
    }

    /**
     * @copydoc Array3DWithGhosts::operator()(int, int, int)
     */
    const T& operator ()(int i, int j, int k) const override
    {
        std::array<int, 3> indices = {i, j, k};
        for (unsigned int axis = 0; axis < 3; ++axis)
        {
            Direction direction;
            if (!determineAxisDirection(indices[axis], axis, direction)) continue;

            const Array2D<T>& current_ghost = ghost(axis, direction);
            switch (axis)
            {
                case 0: return current_ghost(j, k);
                case 1: return current_ghost(i, k);
                case 2: return current_ghost(i, j);
            }
        }

        return this->Array3D<T>::operator ()(i, j, k);
    }

    /**
     * @brief Get the contiguous ghost plane for a given axis and direction.
     *
     * @param[in] axis - The axis who's ghost should be returned {i, j, k} => {0, 1, 2}
     * @param[in] direction - The direction of the requested axis to be returned.
     *
     * @returns A copy of the requested ghost plane.
     */
    Array2D<T>& ghost(const unsigned int& axis, const Direction& direction)
    { return m_ghosts.get(axis, direction); }

    const Array2D<T>& ghost(const unsigned int& axis, const Direction& direction) const
    { return m_ghosts.get(axis, direction); }

    /**
     * @brief Begin exchanging ghost cells with neighbour ranks according to the plan.
     */
    void beginGhostExchange()
    {
        m_plan->ensureNoGhostExchangeInProgress();

        MPI_Comm communicator = m_plan->communicator();

        // Fill contiguous boundary slabs to be sent to neighbour ghosts
        populateGhostsToSend();

        // Exchange ghosts
        for (unsigned int axis = 0; axis < 3; ++axis)
        {
            // Set the negative direction boundary ghosts
            int positive_neighbour_rank = m_plan->neighbours().get(axis, Direction::POSITIVE);
            if (positive_neighbour_rank != MPI_PROC_NULL)
            {
                MPI_Request send_request;
                const Array2D<T>& positive_boundary_plane = m_plan->ghostToSend(axis, Direction::POSITIVE);
                int buffer_size                           = positive_boundary_plane.cellSlab().volume();
                MPI_Isend(positive_boundary_plane.start(),
                          buffer_size,
                          MpiType<T>::value,
                          positive_neighbour_rank,
                          Direction::POSITIVE,
                          communicator,
                          &send_request);
                m_plan->addRequest(send_request);

                MPI_Request recv_request;
                const Array2D<T>& positive_ghost_plane = ghost(axis, Direction::POSITIVE);
                MPI_Irecv(positive_ghost_plane.start(),
                          buffer_size,
                          MpiType<T>::value,
                          positive_neighbour_rank,
                          Direction::NEGATIVE,
                          communicator,
                          &recv_request);
                m_plan->addRequest(recv_request);
            }
            else
                applyBoundaryConditions(axis, Direction::POSITIVE);

            int negative_neighbour_rank = m_plan->neighbours().get(axis, Direction::NEGATIVE);
            if (negative_neighbour_rank != MPI_PROC_NULL)
            {
                MPI_Request send_request;
                const Array2D<T>& negative_boundary_plane = m_plan->ghostToSend(axis, Direction::NEGATIVE);
                int buffer_size                           = negative_boundary_plane.cellSlab().volume();
                MPI_Isend(negative_boundary_plane.start(),
                          buffer_size,
                          MpiType<T>::value,
                          negative_neighbour_rank,
                          Direction::NEGATIVE,
                          communicator,
                          &send_request);
                m_plan->addRequest(send_request);

                MPI_Request recv_request;
                const Array2D<T>& negative_ghost_plane = ghost(axis, Direction::NEGATIVE);
                MPI_Irecv(negative_ghost_plane.start(),
                          buffer_size,
                          MpiType<T>::value,
                          negative_neighbour_rank,
                          Direction::POSITIVE,
                          communicator,
                          &recv_request);
                m_plan->addRequest(recv_request);
            }
            else
                applyBoundaryConditions(axis, Direction::NEGATIVE);
        }
    }

    /**
     * @brief Wait for ghost exchanged to finish.
     */
    void finaliseGhostExchange()
    { m_plan->finaliseGhostExchange(); }

    /**
     * @brief Exchange ghost cells with neighbour ranks according to the plan and ensure exchange is finalised.
     */
    void exchangeGhostsSynchronously()
    {
        beginGhostExchange();
        finaliseGhostExchange();
    }

    /**
     * @brief Get the ghost exchange plan for this array
     */
    const GhostExchangePlan<T>& plan() const
    { return *m_plan; }

  private:
    /**
     * @brief Determine if the given index is at a boundary and return that boundaries direction
     *
     * @param[in]  index - The index along the current axis.
     * @param[in]  axis - The current axis.
     * @param[out] direction - If index is at a boundary, the direction of that boundary.
     *
     * @returns Flag to indicate if the cell at index is at a slab boundary.
     *
     * @throws std::out_of_range Thrown if index is out of the slab range
     */
    const bool determineAxisDirection(const int& index, const int& axis, Direction& direction) const
    {
        direction = Direction::POSITIVE;
        if (index == this->m_slab.start(axis) - 1)
        {
            direction = Direction::NEGATIVE;
            return true;
        }
        else if (index == this->m_slab.end(axis))
        {
            direction = Direction::POSITIVE;
            return true;
        }
        else if (index < this->m_slab.start(axis) - 1 || index > this->m_slab.end(axis))
            throw std::out_of_range("Requested cell out of slab range for axis " + std::to_string(axis));

        return false;
    }

    /**
     * @brief Update the contiguous boundary planes to be sent via MPI.
     *
     * @details Values from the non-contiguous boundaries stored in the bulk inner
     *          array are copied to the contiguous boundary arrays ready for
     *          sending.
     */
    void populateGhostsToSend()
    {
        int i0 = this->m_slab.start(0), j0 = this->m_slab.start(1), k0 = this->m_slab.start(2);
        int in = this->m_slab.end(0), jn = this->m_slab.end(1), kn = this->m_slab.end(2);
        // Populate the contiguous boundary planes within m_boundaries
        // axis i
        Array2D<T>& i_negative_boundary = m_plan->ghostToSend(0U, Direction::NEGATIVE);
        Array2D<T>& i_positive_boundary = m_plan->ghostToSend(0U, Direction::POSITIVE);
        for (int k = k0; k < kn; k++)
        {
            for (int j = j0; j < jn; j++)
            {
                unsigned int jk_idx       = (j * this->m_stride_j) + (k * this->m_stride_k);
                i_negative_boundary(j, k) = this->m_data_origin[jk_idx + (i0 * this->m_stride_i)];
                i_positive_boundary(j, k) = this->m_data_origin[jk_idx + ((in - 1) * this->m_stride_i)];
            }
        }
        // axis j
        Array2D<T>& j_negative_boundary = m_plan->ghostToSend(1U, Direction::NEGATIVE);
        Array2D<T>& j_positive_boundary = m_plan->ghostToSend(1U, Direction::POSITIVE);
        for (int k = k0; k < kn; k++)
        {
            for (int i = i0; i < in; i++)
            {
                unsigned int ik_idx       = (i * this->m_stride_i) + (k * this->m_stride_k);
                j_negative_boundary(i, k) = this->m_data_origin[ik_idx + (j0 * this->m_stride_j)];
                j_positive_boundary(i, k) = this->m_data_origin[ik_idx + ((jn - 1) * this->m_stride_j)];
            }
        }
        // axis k
        Array2D<T>& k_negative_boundary = m_plan->ghostToSend(2U, Direction::NEGATIVE);
        Array2D<T>& k_positive_boundary = m_plan->ghostToSend(2U, Direction::POSITIVE);
        for (int j = j0; j < jn; j++)
        {
            for (int i = i0; i < in; i++)
            {
                unsigned ij_idx           = (i * this->m_stride_i) + (j * this->m_stride_j);
                k_negative_boundary(i, j) = this->m_data_origin[ij_idx + (k0 * this->m_stride_k)];
                k_positive_boundary(i, j) = this->m_data_origin[ij_idx + ((kn - 1) * this->m_stride_k)];
            }
        }
    }

    /**
     * @brief Apply the boundary conditions to a ghost plane.
     *
     * @param[in] axis - The axis whose ghost should be filled.
     * @param[in] direction - The direction on which the ghost plane should be filled.
     */
    void applyBoundaryConditions(unsigned int axis, Direction direction)
    {
        Array2D<T> ghost_plane     = ghost(axis, direction);
        Array2D<T> ghost_to_send   = m_plan->ghostToSend(axis, direction);
        GhostBoundaryConditions bc = m_plan->localBoundaryConditions().get(axis, direction);

        T parity;
        if (bc == GhostBoundaryConditions::ODD_PARITY)
            parity = -1.0;
        else if (bc == GhostBoundaryConditions::EVEN_PARITY)
            parity = 1.0;
        else
            throw std::runtime_error("Invalid boundary condition: " + std::to_string((int)bc));

        ghost_to_send.deepCopy(ghost_plane, parity);
    }

    /// @brief The ghost exchange plan this array abides by.
    std::shared_ptr<GhostExchangePlan<T>> m_plan;
    /// @brief Persistent store of the ghost cells.
    DirectionalArray<Array2D<T>> m_ghosts;
};

#endif  // Array3DWithGhosts_H
