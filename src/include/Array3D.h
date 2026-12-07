/**
 * @class Array3D
 *
 * @brief Provides a 3D view on a 1D array with custom bounds
 */

#ifndef Array3D_H
#define Array3D_H

#include "DirectionalArray.h"
#include "Slab.h"
#include <memory>
#include <stdexcept>
#include <vector>

template<typename T>
class Array3D
{
  public:
    /**
     * @brief Constructs an Array3D with shared data ownership.
     *
     * @details the wrapped 1D data will be freed if, on deletion of this
     *          instance, it is the last reference.
     *
     * @param[in] ni - The number of elements in the first direction.
     * @param[in] nj - The number of elements in the second direction.
     * @param[in] nk - The number of elements in the third direction.
     * @param[in] data_owner - Shared pointer to the 1D data.
     */
    Array3D(const unsigned int ni,
            const unsigned int nj,
            const unsigned int nk,
            const std::shared_ptr<std::vector<T>>& data_owner) :
        m_data_origin(data_owner->data()),
        m_data_owner(data_owner),
        m_stride_i(1),
        m_stride_j(ni),
        m_stride_k(ni * nj),
        m_slab({0, 0, 0}, {(int)ni, (int)nj, (int)nk}),
        m_is_sub_array(false)
    {
        if (data_owner->size() != static_cast<size_t>(ni) * nj * nk)
        {
            throw std::invalid_argument("Size of 1D data is not equal to (ni * nj * nk)");
        }
    }

    /**
     * @brief Constructs an Array3D from a pointer to a 1D array.
     *
     * @param[in] ni - The number of elements in the first direction.
     * @param[in] nj - The number of elements in the second direction.
     * @param[in] nk - The number of elements in the third direction.
     * @param[in] data_1D - Pointer to the input 1D array.
     */
    Array3D(const unsigned int ni, const unsigned int nj, const unsigned int nk, T* const data_1D) :
        m_data_origin(data_1D),
        m_data_owner(nullptr),
        m_stride_i(1),
        m_stride_j(ni),
        m_stride_k(ni * nj),
        m_slab({0, 0, 0}, {(int)ni, (int)nj, (int)nk}),
        m_is_sub_array(false)
    {
    }

    /**
     * @brief Constructs an Array3D from a 1D vector.
     *
     * @details The use of vector allows explicit bounds checking.
     *
     * @param[in] ni - The number of elements in the first direction.
     * @param[in] nj - The number of elements in the second direction.
     * @param[in] nk - The number of elements in the third direction.
     * @param[in] data_1D - The 1D array vector to wrap.
     */
    Array3D(const unsigned int ni, const unsigned int nj, const unsigned int nk, std::vector<T>& data_1D) :
        m_data_origin(&data_1D[0]),
        m_data_owner(nullptr),
        m_stride_i(1),
        m_stride_j(ni),
        m_stride_k(ni * nj),
        m_slab({0, 0, 0}, {(int)ni, (int)nj, (int)nk}),
        m_is_sub_array(false)
    {
        size_t domain_size = ni * nj * nk;
        if (data_1D.size() != domain_size) { throw std::invalid_argument("Size of 1D data is not equal to (ni * nj * nk)"); }
    }

    /**
     * @brief Sub slab constructor
     *
     * @details Returns a copy of a sub slab of the parent's slab. This is a
     *          shallow copy, meaning the 1D data will not be copied.
     *
     * @param[in] parent - The parent Array3D whose sub slab should be copied.
     * @param[in] sub_slab - The sub slab to be copied from the parent slab.
     */
    Array3D(const Array3D<T>& parent, const Slab& sub_slab) :
        m_data_origin(parent.start()),
        m_data_owner(parent.m_data_owner),
        m_stride_i(parent.m_stride_i),
        m_stride_j(parent.m_stride_j),
        m_stride_k(parent.m_stride_k),
        m_slab(sub_slab),
        m_is_sub_array(true)
    {
        Slab parent_slab = parent.cellSlab();
        for (int axis = 0; axis < 3; axis++)
        {
            if (sub_slab.start(axis) < parent_slab.start(axis) || sub_slab.end(axis) > parent_slab.end(axis))
            {
                throw std::invalid_argument("The requested sub slab is not within the currently defined slab.");
            }
        }
    }

    /**
     * @brief Copy constructor.
     */
    Array3D(const Array3D<T>& parent) :
        m_data_origin(parent.m_data_origin),
        m_data_owner(parent.m_data_owner),
        m_stride_i(parent.m_stride_i),
        m_stride_j(parent.m_stride_j),
        m_stride_k(parent.m_stride_k),
        m_slab(parent.m_slab),
        m_is_sub_array(parent.m_is_sub_array)
    {
    }

    /**
     * @brief Get a subsection of this array
     *
     * @details It is likely the data wrapped by the returned Array3D will not
     *          be contiguous.
     *
     * @param[in] sub_slab - A slab defining the sub domain which should be
     *                       returned.
     *
     * @returns An Array3D wrapper around a potentially non-contiguous slab of
     *          cells defined within the this Array3D's current slab.
     */
    Array3D subArray(const Slab& sub_slab) const
    { return Array3D<T>(*this, sub_slab); }

    /**
     * @brief access operator to return a reference to the given element.
     *
     * @details Indices are signed ints to allow for custom bounds in
     *          overriding methods.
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
    virtual const T& operator ()(int i, int j, int k) const
    { return internalFetch(i, j, k); }

    /**
     * @copydoc Array3D::operator()(int, int, int) const
     */
    virtual T& operator ()(int i, int j, int k)
    { return internalFetch(i, j, k); }

    /**
     * @brief Getter for the slab this array represents
     */
    const Slab cellSlab() const
    { return m_slab; }

    /**
     * @brief Deep copy this array into the target array
     *
     * @details This function will not allocate any memory. This must be done
     *          prior to this call.
     *
     * @param[out] targetArray - The array into which the copy should be made.
     * @param[in] factor - Factor by which to multiply each array value when copying.
     */
    void deepCopy(Array3D<T>& targetArray, const T& factor = 1) const
    {
        Slab slab = cellSlab();
        for (int k = slab.start(2); k < slab.end(2); k++)
        {
            for (int j = slab.start(1); j < slab.end(1); j++)
            {
                for (int i = slab.start(0); i < slab.end(0); i++)
                {
                    targetArray(i, j, k) = operator ()(i, j, k) * factor;
                }
            }
        }
    }

    /**
     * @brief Fill this array with a scalar value
     *
     * @param val - Scalar value to fill the array with.
     */
    void fill(const T& val)
    {
        Slab slab = cellSlab();
        for (int k = slab.start(2); k < slab.end(2); k++)
        {
            for (int j = slab.start(1); j < slab.end(1); j++)
            {
                for (int i = slab.start(0); i < slab.end(0); i++)
                {
                    operator ()(i, j, k) = val;
                }
            }
        }
    }

    /**
     * @brief Fill the boundary of a single axis in a given direction with one value
     *
     * @param[in] axis - The axis whose boundary should be set.
     * @param[in] direction - The direction along the axis to be set.
     * @param[in] value - The value to fill the boundary plane with.
     */
    void fillBoundaryPlane(const int axis, const Direction direction, const double value)
    {
        std::array<int, 3> start = m_slab.start();
        std::array<int, 3> end   = m_slab.end();

        // Ensure we only loop over one cell width along the chosen axis.
        if (direction == Direction::NEGATIVE) end[axis] = 1;
        if (direction == Direction::POSITIVE) start[axis] = end[axis] - 1;

        for (int k = start[2]; k < end[2]; k++)
            for (int j = start[1]; j < end[1]; j++)
                for (int i = start[0]; i < end[0]; i++)
                    this->operator ()(i, j, k) = value;
    }

    /**
     * @brief Get a pointer to the origin of the Arrays cell slab.
     */
    T* start() const
    {
        const int i0              = m_slab.start(0);
        const int j0              = m_slab.start(1);
        const int k0              = m_slab.start(2);
        const unsigned int offset = (static_cast<unsigned int>(i0) * m_stride_i) + (static_cast<unsigned int>(j0) * m_stride_j) +
                                    (static_cast<unsigned int>(k0) * m_stride_k);
        return m_data_origin + offset;
    }

    /**
     * @brief Get if this array is a sub array.
     */
    bool isSubArray() const
    { return m_is_sub_array; }

    /**
     * @brief Check if this array's slab matches that of another.
     *
     * @param[in] other_array - The other array to compare slabs with.
     * @param[in] error_info - Extra information to include in an error log, in the event the slabs do not match.
     *
     * @throws std::invalid_argument Thrown if the slabs do not match.
     */
    void requireSameSlab(const Array3D<T>& other_array, const std::string& error_info)
    {
        const Slab my_slab = cellSlab(), their_slab = other_array.cellSlab();
        if (my_slab.start() != their_slab.start() || my_slab.end() != their_slab.end())
        {
            throw std::invalid_argument("Slabs do not cover the same nodes: " + error_info);
        }
    }

  protected:
    /// @brief Pointer to array memory origin.
    T* const m_data_origin;
    /// @brief Shared allocation owner. Empty for Array3D views of external data.
    const std::shared_ptr<std::vector<T>> m_data_owner;
    /// @brief Index stride along the first dimension.
    const unsigned int m_stride_i;
    /// @brief Index stride along the second dimension.
    const unsigned int m_stride_j;
    /// @brief Index stride along the third dimension.
    const unsigned int m_stride_k;
    /// @brief The cell slab this array represents.
    const Slab m_slab;
    /// @brief A flag to indicate if this is a sub array or a larger array.
    const bool m_is_sub_array;

  private:
    /**
     * @copydoc Array3D::operator()(int, int, int) const
     */
    T& internalFetch(int i, int j, int k) const
    {
        std::array<int, 3> indices = {i, j, k};
        for (int axis = 0; axis < 3; axis++)
            if (indices[axis] < this->m_slab.start(axis) || indices[axis] >= this->m_slab.end(axis))
                throw std::out_of_range("Requested cell out of slab range for axis " + std::to_string(axis));

        const unsigned int offset = (i * m_stride_i) + (j * m_stride_j) + (k * m_stride_k);
        return m_data_origin[offset];
    }
};

#endif  // Array3D_H
