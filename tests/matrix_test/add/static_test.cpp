#include <boost/mpl/list.hpp>
#include <boost/test/included/unit_test.hpp>
#include <boost/test/tools/interface.hpp>
#include <boost/test/tools/old/interface.hpp>
#include <boost/test/unit_test_suite.hpp>
#include <cstddef>
#include <limits>
#include <type_traits>

#include "src/matrices/matrix.hpp" // IWYU pragma: keep
#include "tests/test_matrix_add_array_defines.hpp"
#include "tests/test_type_defines.hpp"
#include "tests/test_utilities.hpp"
#include "tests/test_matrix_add_vector_defines.hpp"

using mknnlib::matrix::Matrix;

namespace matrix_test_add {
BOOST_AUTO_TEST_CASE_TEMPLATE(add_matrix_static_test, Cases, CheckTypeCases) {
    using T = typename Cases::first;
    using Backend = typename Cases::second;

    // 3x3
    constexpr size_t rowAAndB = 3;
    constexpr size_t columnAAndB = 3;
    constexpr size_t elementSizeAAndB = rowAAndB * columnAAndB;

    auto arrayA = MakeVectorA<T>();
    auto arrayB = MakeVectorB<T>();

    auto A = Matrix<T, rowAAndB, columnAAndB, Backend>(arrayA);
    auto B = Matrix<T, rowAAndB, columnAAndB, Backend>(arrayB);

    auto expectedAPlusB = MakeExpectedVectorAPlusB<T>();

    auto acceptableErrorAPlusB = MakeAcceptableErrorVectorAPlusB<T>();

    for (size_t i = 0; i < elementSizeAAndB; i++) {
        acceptableErrorAPlusB[i] *= std::numeric_limits<T>::epsilon();
    }

    auto APlusB = A + B;

    auto typeCheckAPlusB = std::is_same<decltype(APlusB), Matrix<T, rowAAndB, columnAAndB, Backend>>::value;
    BOOST_CHECK(typeCheckAPlusB);
    CheckCloseEachVectorElement<T>(APlusB.Elements().GetVector(), expectedAPlusB, acceptableErrorAPlusB);

    // 2x5
    constexpr size_t rowCAndD = 2;
    constexpr size_t columnCAndD = 5;
    constexpr size_t elementSizeCAndD = rowCAndD * columnCAndD;

    auto arrayC = MakeVectorC<T>();
    auto arrayD = MakeVectorD<T>();

    auto C = Matrix<T, rowCAndD, columnCAndD, Backend>(arrayC);
    auto D = Matrix<T, rowCAndD, columnCAndD, Backend>(arrayD);

    auto expectedCPlusD = MakeExpectedVectorCPlusD<T>();

    auto acceptableErrorCPlusD = MakeAcceptableErrorVectorCPlusD<T>();
    for (size_t i = 0; i < elementSizeCAndD; i++) {
        acceptableErrorCPlusD[i] *= std::numeric_limits<T>::epsilon();
    }

    auto CPlusD = C + D;

    auto typeCheckCPlusD = std::is_same<decltype(CPlusD), Matrix<T, rowCAndD, columnCAndD, Backend>>::value;
    BOOST_CHECK(typeCheckCPlusD);
    CheckCloseEachVectorElement<T>(CPlusD.Elements().GetVector(), expectedCPlusD, acceptableErrorCPlusD);

    // throw exception test
    auto arrayE = MakeArrayE<T>();
    auto arrayF = MakeArrayF<T>();
    auto arrayG = MakeArrayG<T>();
    auto arrayH = MakeArrayH<T>();

    auto E = Matrix<T, 3, 2, Backend>(arrayE);
    auto F = Matrix<T, 2, 3, Backend>(arrayF);
    auto G = Matrix<T, 2, 3, Backend>(arrayG);
    auto H = Matrix<T, 2, 2, Backend>(arrayH);

    static_assert(!requires{E + F;});
    static_assert(!requires{F + E;});
    BOOST_CHECK_NO_THROW(F + G);
    BOOST_CHECK_NO_THROW(G + F);
    static_assert(!requires{E + H;});
    static_assert(!requires{H + E;});
    static_assert(!requires{F + H;});
    static_assert(!requires{H + F;});
}
}  // namespace matrix_test_add