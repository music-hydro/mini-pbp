#include "fixtures/GhostExchangePlanTest.cxx"
#include "PackedVariables.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <functional>

template<class T>
void verifySingleVariableViewIsContiguous(std::function<T(std::vector<double>&, int, int, int)> packed_variable_constructor)
{
    // Define the problem
    int num_variables = 6;
    int ni            = 2;
    int nj            = 2;
    int nk            = 3;
    int size          = ni * nj * nk;

    // Allocate a 1D array equal to the size of a 3D array
    std::vector<double> input_1d_pointer(size * num_variables);

    // Populate the 1D array with the variable index
    for (int i = 0; i < num_variables; i++)
    {
        int offset = size * i;
        for (int j = 0; j < size; j++)
            input_1d_pointer[i + offset] = (double)i;
    }

    // Create a PackedVariables instance wrapping the 1D array
    T packed_variables = packed_variable_constructor(input_1d_pointer, ni, nj, nk);

    for (int variable_index = 0; variable_index < num_variables; variable_index++)
    {
        Array3D<double> variable_array = packed_variables.singleVariableView(variable_index);

        int offset = variable_index * size;

        // Verify that looping through row-major i,j,k remains contiguous.
        int counter = 0;
        for (int k = 0; k < nk; k++)
        {
            for (int j = 0; j < nj; j++)
            {
                for (int i = 0; i < ni; i++)
                {
                    REQUIRE(variable_array(i, j, k) == input_1d_pointer[counter + offset]);
                    REQUIRE(&variable_array(i, j, k) == &input_1d_pointer[counter + offset]);
                    counter++;
                }
            }
        }
    }
}

TEST_CASE("PackedVariables::singleVariableView stores contiguously without copies")
{
    auto packed_variable_constructor = [](std::vector<double>& input_array, int ni, int nj, int nk)
    { return PackedVariables(input_array, ni, nj, nk); };
    verifySingleVariableViewIsContiguous<PackedVariables>(packed_variable_constructor);
}

TEST_CASE("PackedVariablesWithGhosts::singleVariableView stores contiguously without copies")
{
    auto packed_variable_constructor = [](std::vector<double>& input_array, int ni, int nj, int nk)
    { return PackedVariablesWithGhosts(input_array, ni, nj, nk, GhostExchangePlanTest::arbitraryPlan()); };
    verifySingleVariableViewIsContiguous<PackedVariablesWithGhosts>(packed_variable_constructor);
}

TEST_CASE("PackedVariables can wrap a contiguous subset of a parent")
{
    constexpr unsigned int ni = 2, nj = 2, nk = 3;
    constexpr size_t domain_size       = ni * nj * nk;
    const unsigned int total_variables = 6;
    std::vector<double> input(domain_size * total_variables);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<double>(i);

    PackedVariables parent(input, ni, nj, nk);

    unsigned int first_variable;
    unsigned int num_variables;
    SECTION("Subset is full array")
    {
        first_variable = 0;
        num_variables  = total_variables;
    }
    SECTION("Arbitrary subset")
    {
        first_variable = 1;
        num_variables  = 3;
    }
    SECTION("Single variable which is final")
    {
        first_variable = 5;
        num_variables  = 1;
    }

    PackedVariables subset(parent, first_variable, num_variables);

    REQUIRE(subset.numVariables() == num_variables);
    REQUIRE(&subset.singleVariableView(0)(1, 1, 2) == &parent.singleVariableView(first_variable)(1, 1, 2));
    subset.singleVariableView(0)(0, 0, 0) = -1.0;
    REQUIRE(parent.singleVariableView(first_variable)(0, 0, 0) == -1.0);
    // num_variables out of range
    REQUIRE_THROWS_WITH(PackedVariables(parent, 3, 6),
                        Catch::Matchers::ContainsSubstring("Requested packed variable subset is out of range"));
    // first_variable out of range
    REQUIRE_THROWS_WITH(PackedVariables(parent, 6, 1),
                        Catch::Matchers::ContainsSubstring("Requested packed variable subset is out of range"));
    // num_variables is empty
    REQUIRE_THROWS_WITH(PackedVariables(parent, 1, 0), Catch::Matchers::ContainsSubstring("Subset cannot be empty"));
}

TEST_CASE("PackedVariables can wrap a nested contiguous subset of a parent")
{
    constexpr unsigned int ni = 2, nj = 2, nk = 3;
    constexpr size_t domain_size = ni * nj * nk;
    std::vector<double> input(domain_size * 6);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<double>(i);

    unsigned int first_variable = 1;
    unsigned int num_variables  = 2;

    PackedVariables parent(input, ni, nj, nk);
    PackedVariables subset(parent, 1, 3);
    PackedVariables nested_subset(subset, 1, num_variables);

    REQUIRE(nested_subset.numVariables() == num_variables);
    REQUIRE(&nested_subset.singleVariableView(0)(1, 1, 2) == &subset.singleVariableView(first_variable)(1, 1, 2));
    REQUIRE(&nested_subset.singleVariableView(0)(1, 1, 2) == &parent.singleVariableView(first_variable + 1)(1, 1, 2));
    nested_subset.singleVariableView(0)(0, 0, 0) = -1.0;
    REQUIRE(parent.singleVariableView(first_variable + 1)(0, 0, 0) == -1.0);
}

TEST_CASE("PackedVariablesWithGhosts can wrap a contiguous subset of a parent")
{
    constexpr unsigned int ni = 2, nj = 2, nk = 3;
    constexpr size_t domain_size = ni * nj * nk;
    std::vector<double> input(domain_size * 6);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<double>(i);

    std::shared_ptr<GhostExchangePlan> plan = GhostExchangePlanTest::arbitraryPlan();
    PackedVariablesWithGhosts parent(input, ni, nj, nk, plan);
    PackedVariablesWithGhosts subset(parent, 2, 3);

    REQUIRE(subset.numVariables() == 3);
    REQUIRE(&subset.singleVariableView(0)(1, 1, 2) == &parent.singleVariableView(2)(1, 1, 2));
    REQUIRE(subset.singleVariableView(0).plan().communicator() == parent.singleVariableView(0).plan().communicator());
    REQUIRE_THROWS_WITH(PackedVariablesWithGhosts(parent, 6, 1),
                        Catch::Matchers::ContainsSubstring("Requested packed variable subset is out of range"));
}

TEST_CASE("PackedVariablesWithGhosts copy constructor does not copy underlying data")
{
    // Define the problem
    int num_variables = 6;
    int ni            = 2;
    int nj            = 2;
    int nk            = 3;
    int size          = ni * nj * nk;

    // Allocate a 1D array equal to the size of a 3D array
    std::vector<double> input_array(size * num_variables);

    // Populate the 1D array with the variable index
    for (int i = 0; i < num_variables; i++)
    {
        int offset = size * i;
        for (int j = 0; j < size; j++)
            input_array[i + offset] = (double)i;
    }

    PackedVariablesWithGhosts packed_variables(input_array, ni, nj, nk, GhostExchangePlanTest::arbitraryPlan());
    PackedVariablesWithGhosts copy(packed_variables);

    // Check an arbitrary variable and inner cell has matching addresses
    REQUIRE(&copy.singleVariableView(2)(1, 1, 1) == &packed_variables.singleVariableView(2)(1, 1, 1));
    // Check an arbitrary variable and ghost cell has matching addresses
    REQUIRE(&copy.singleVariableView(2)(-1, 1, 1) == &packed_variables.singleVariableView(2)(-1, 1, 1));
}

template<class T>
void verifyPackedVariablesFailsForIncorrectSize(std::function<T(std::vector<double>&, int, int, int)> packed_variable_constructor)
{
    int n = 2;
    std::vector<double> input_1d_pointer(2);
    REQUIRE_THROWS_WITH(packed_variable_constructor(input_1d_pointer, n, n, n),
                        Catch::Matchers::ContainsSubstring("Size of packed_array_pointer is not a multiple of (ni * nj * nk)"));
}

TEST_CASE("PackedVariables::PackedVariables fails for incorrect array size")
{
    auto packed_variable_constructor = [](std::vector<double>& input_array, int ni, int nj, int nk)
    { return PackedVariables(input_array, ni, nj, nk); };
    verifyPackedVariablesFailsForIncorrectSize<PackedVariables>(packed_variable_constructor);
}

TEST_CASE("PackedVariablesWithGhosts::PackedVariables fails for incorrect array size")
{
    auto packed_variable_constructor = [](std::vector<double>& input_array, int ni, int nj, int nk)
    { return PackedVariablesWithGhosts(input_array, ni, nj, nk, GhostExchangePlanTest::arbitraryPlan()); };
    verifyPackedVariablesFailsForIncorrectSize<PackedVariablesWithGhosts>(packed_variable_constructor);
}

template<class T>
void verifySingleVariableViewFailsInvalidIndex(std::function<T(std::vector<double>&, int, int, int)> packed_variable_constructor)
{
    // Define the problem
    int num_variables = 6;
    int ni            = 2;
    int nj            = 2;
    int nk            = 3;
    int size          = ni * nj * nk;

    // Allocate a 1D array equal to the size of a 3D array
    std::vector<double> input_1d_pointer(size * num_variables);

    // Create a PackedVariables instance wrapping the 1D array
    T packed_variables = packed_variable_constructor(input_1d_pointer, ni, nj, nk);

    REQUIRE_THROWS_WITH(packed_variables.singleVariableView(12),
                        Catch::Matchers::ContainsSubstring("Provided variable index not found:"));
}

TEST_CASE("PackedVariables::singleVariableView fails for invalid variable_index")
{
    auto packed_variable_constructor = [](std::vector<double>& input_array, int ni, int nj, int nk)
    { return PackedVariables(input_array, ni, nj, nk); };
    verifySingleVariableViewFailsInvalidIndex<PackedVariables>(packed_variable_constructor);
}

TEST_CASE("PackedVariablesWithGhosts::singleVariableView fails for invalid variable_index")
{
    auto packed_variable_constructor = [](std::vector<double>& input_array, int ni, int nj, int nk)
    { return PackedVariablesWithGhosts(input_array, ni, nj, nk, GhostExchangePlanTest::arbitraryPlan()); };
    verifySingleVariableViewFailsInvalidIndex<PackedVariablesWithGhosts>(packed_variable_constructor);
}
