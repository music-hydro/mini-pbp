/**
 * @file  PackedVariables
 *
 * @details Classes for storing packed variables arrays, i.e. a single contiguous 1D array
 *          where the values for each variable is stored contiguously in (i, j, k), i being
 *          fastest. i.e. Iterating through the 1D array would consume a single variable in
 *          its entirety. Once this variable has been consumed the next variable begins in
 *          an unbroken chain.
 */

#ifndef PackedVariables_H
#define PackedVariables_H

#include "Array3D.h"
#include "Array3DWithGhosts.h"
#include "GhostExchangePlan.h"
#include <vector>

/**
 * @class BasePackedVariables
 *
 * @brief A base class for storing packed variable arrays.
 */
template<class T>
class BasePackedVariables
{
  public:
    /**
     * @brief Constructor
     *
     * @details An empty packed array represents zero variables. However,
     *          the domain size must be non-zero (i.e. ni * nj * nk).
     *
     * @param packed_variables_1D - The full 1D vector containing all variables
     * @param ni - The number of physical cells in the first direction.
     * @param nj - The number of physical cells in the second direction.
     * @param nk - The number of physical cells in the third direction.
     */
    BasePackedVariables(std::vector<double>& packed_variables_1D,
                        const unsigned int ni,
                        const unsigned int nj,
                        const unsigned int nk) :
        m_data_origin(packed_variables_1D.data()),
        m_ni(ni),
        m_nj(nj),
        m_nk(nk),
        m_total_data_size(packed_variables_1D.size())
    {
        // Verify the size of solutions
        unsigned long long domain_size = m_ni * m_nj * m_nk;
        if (domain_size == 0) { throw std::invalid_argument("Packed variables must have a non-empty domain"); }
        if (packed_variables_1D.size() % domain_size != 0)
        {
            throw std::invalid_argument("Size of packed_array_pointer is not a multiple of (ni * nj * nk)");
        }
        m_num_variables = (packed_variables_1D.size() / domain_size);
    }

    /**
     * @brief Construct a view of a contiguous subset of a parent packed array.
     *
     * @param parent - The packed array containing the variables to wrap.
     * @param first_variable - The index of the first variable in the subset.
     * @param num_variables - The number of variables in the subset.
     */
    BasePackedVariables(const BasePackedVariables& parent, const unsigned int first_variable, const unsigned int num_variables) :
        m_data_origin(subsetDataOrigin(parent, first_variable, num_variables)),
        m_ni(parent.m_ni),
        m_nj(parent.m_nj),
        m_nk(parent.m_nk),
        m_num_variables(num_variables),
        m_total_data_size(m_ni * m_nj * m_nk * num_variables)
    {
    }

    /**
     * @brief Return the full 3D array view for a chosen variable
     *
     * @param variable_index - The variable whose 3D array is to be extracted.
     *
     * @return An Array3D instance providing a 3D view of the requested variable's 1D array
     */
    T& singleVariableView(const unsigned int variable_index)
    { return internalSingleVariableView(variable_index); }

    /**
     * @copydoc BasePackedVariables::singleVariableView(unsigned int)
     */
    const T& singleVariableView(const unsigned int variable_index) const
    { return internalSingleVariableView(variable_index); }

    /**
     * @brief Return the number of variables
     */
    unsigned int numVariables() const
    { return m_num_variables; }

    /**
     * @brief Get the domain size in the ith direction.
     */
    unsigned int ni() const
    { return m_ni; }

    /**
     * @brief Get the domain size in the jth direction.
     */
    unsigned int nj() const
    { return m_nj; }

    /**
     * @brief Get the domain size in the kth direction.
     */
    unsigned int nk() const
    { return m_nk; }

    /**
     * @brief Get the size of the full 1D packed array.
     */
    const unsigned long long totalDataSize()
    { return m_total_data_size; }

  protected:
    /// @brief 3D views of the larger 1D array
    std::vector<std::shared_ptr<T>> m_packed_arrays;
    /// @brief Pointer to origin of the 3D view in the larger 1D array
    double* const m_data_origin;
    /// The lengths of the physical cell dimensions
    const unsigned int m_ni;
    const unsigned int m_nj;
    const unsigned int m_nk;
    const unsigned long long m_total_data_size;
    /// The number of variables stored in the packed array
    unsigned int m_num_variables;

  private:
    /**
     * @brief Get a the origin of the a contiguous subset of a parent packed array.
     *
     * @param[in] parent - The parent packed array to extract the origin from.
     * @param[in] first_variable - The first variable of the parent to be included.
     * @param[in] num_variables - The number of variables to be included in the child.
     *
     * @throws std::invalid_argument if first_variable or num_variables are out of range.
     *
     * @returns A pointer to the origin of the contiguous array subset.
     */
    static double*
        subsetDataOrigin(const BasePackedVariables& parent, const unsigned int first_variable, const unsigned int num_variables)
    {
        if (first_variable >= parent.m_num_variables || num_variables > parent.m_num_variables - first_variable)
            throw std::invalid_argument("Requested packed variable subset is out of range");
        if (num_variables == 0) throw std::invalid_argument("Subset cannot be empty");

        const size_t domain_size = static_cast<size_t>(parent.m_ni) * parent.m_nj * parent.m_nk;
        const size_t offset      = static_cast<size_t>(first_variable) * domain_size;
        return offset == 0 ? parent.m_data_origin : parent.m_data_origin + offset;
    }

    /**
     * @brief Fills the vector of 3D array views of the 1D contiguous array.
     */
    virtual void populatePackedArrays() = 0;

    /**
     * @copydoc BasePackedVariables::singleVariableView(unsigned int)
     */
    T& internalSingleVariableView(const unsigned int variable_index) const
    {
        if (variable_index >= m_num_variables)
            throw std::invalid_argument("Provided variable index not found: " + std::to_string(variable_index));
        return *m_packed_arrays[variable_index];
    }
};

/**
 * @class PackedVariablesWithGhosts
 *
 * @brief A class for storing packed variable arrays with ghosts.
 */
class PackedVariablesWithGhosts : public BasePackedVariables<Array3DWithGhosts<double>>
{
  public:
    /**
     * @brief Constructor
     *
     * @param packed_variables_1D - The full 1D array containing all variables
     * @param ni - The number of physical cells in the first direction.
     * @param nj - The number of physical cells in the second direction.
     * @param nk - The number of physical cells in the third direction.
     * @param plan - The plan for exchanging ghosts.
     */
    PackedVariablesWithGhosts(std::vector<double>& packed_variables_1D,
                              const unsigned int ni,
                              const unsigned int nj,
                              const unsigned int nk,
                              std::shared_ptr<const GhostExchangePlan> plan) :
        BasePackedVariables<Array3DWithGhosts<double>>(packed_variables_1D, ni, nj, nk),
        m_plan(plan)
    { populatePackedArrays(); }

    /**
     * @brief Construct a view of a contiguous subset of a parent packed array.
     *
     * @param parent - The packed array containing the variables to wrap.
     * @param first_variable - The index of the first variable in the subset.
     * @param num_variables - The number of variables in the subset.
     */
    PackedVariablesWithGhosts(const PackedVariablesWithGhosts& parent,
                              const unsigned int first_variable,
                              const unsigned int num_variables) :
        BasePackedVariables<Array3DWithGhosts<double>>(parent, first_variable, num_variables),
        m_plan(parent.m_plan)
    { populatePackedArrays(); }

  private:
    std::shared_ptr<const GhostExchangePlan> m_plan;

    /**
     * @copydoc BasePackedVariables::populatePackedArrays
     */
    void populatePackedArrays() override
    {
        size_t domain_size = m_ni * m_nj * m_nk;
        // Pre-allocate ghost arrays
        for (unsigned int ivar = 0; ivar < m_num_variables; ivar++)
        {
            Array3D<double> new_inner_array(m_ni, m_nj, m_nk, &m_data_origin[domain_size * ivar]);
            std::shared_ptr<Array3DWithGhosts<double>> new_array_with_ghosts =
                std::make_shared<Array3DWithGhosts<double>>(new_inner_array, m_plan);
            m_packed_arrays.push_back(new_array_with_ghosts);
        }
    }
};

/**
 * @class PackedVariables
 *
 * @brief A class for storing packed variable arrays without ghosts.
 */
class PackedVariables : public BasePackedVariables<Array3D<double>>
{
  public:
    /**
     * @copydoc BasePackedVariables::BasePackedVariables
     */
    PackedVariables(std::vector<double>& packed_variables_1D,
                    const unsigned int ni,
                    const unsigned int nj,
                    const unsigned int nk) :
        BasePackedVariables<Array3D<double>>(packed_variables_1D, ni, nj, nk)
    { populatePackedArrays(); }

    /**
     * @brief Construct a view of a contiguous subset of a parent packed array.
     *
     * @param parent - The packed array containing the variables to wrap.
     * @param first_variable - The index of the first variable in the subset.
     * @param num_variables - The number of variables in the subset.
     */
    PackedVariables(const PackedVariables& parent, const unsigned int first_variable, const unsigned int num_variables) :
        BasePackedVariables<Array3D<double>>(parent, first_variable, num_variables)
    { populatePackedArrays(); }

    /**
     * @copydoc BasePackedVariables::populatePackedArrays
     */
    void populatePackedArrays() override
    {
        size_t domain_size = m_ni * m_nj * m_nk;
        // Pre-allocate ghost arrays
        for (unsigned int ivar = 0; ivar < m_num_variables; ivar++)
        {
            std::shared_ptr<Array3D<double>> new_inner_array =
                std::make_shared<Array3D<double>>(m_ni, m_nj, m_nk, &m_data_origin[domain_size * ivar]);
            m_packed_arrays.push_back(new_inner_array);
        }
    }
};

#endif  // PackedVariables_H
