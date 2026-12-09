#include <boost/mpl/list.hpp>
#include <boost/test/included/unit_test.hpp>
#include <boost/test/tools/interface.hpp>
#include <boost/test/tools/old/interface.hpp>
#include <boost/test/unit_test_suite.hpp>
#include <cstddef>
#include <limits>
#include <type_traits>

#include "src/matrices/matrix.hpp" // IWYU pragma: keep
#include "tests/test_matrix_sub_array_defines.hpp" // IWYU pragma: keep
#include "tests/test_type_defines.hpp"
#include "tests/test_utilities.hpp"
#include "tests/test_matrix_sub_vector_defines.hpp"

using mknnlib::matrix::Matrix;

namespace matrix_test_sub {
BOOST_AUTO_TEST_CASE_TEMPLATE(sub_matrix_static_test, Cases, CheckTypeCases) {
    using T = typename Cases::first;
    using Backend = typename Cases::second;

    // 3x3
    constexpr size_t rowAMinusB = 3;
    constexpr size_t columnAMinusB = 3;
    constexpr size_t elementSizeAMinusB = rowAMinusB * columnAMinusB;

    auto arrayA = MakeVectorA<T>();
    auto arrayB = MakeVectorB<T>();

    auto A = Matrix<T, rowAMinusB, columnAMinusB, Backend>(arrayA);
    auto B = Matrix<T, rowAMinusB, columnAMinusB, Backend>(arrayB);

    auto expectedAMinusB = MakeExpectedVectorAMinusB<T>();

    auto acceptableErrorAMinusB = MakeAcceptableErrorVectorAMinusB<T>();

    for (size_t i = 0; i < elementSizeAMinusB; i++) {
        acceptableErrorAMinusB[i] *= std::numeric_limits<T>::epsilon();
    }

    auto AMinusB = A - B;

    auto typeCheckAMinusB = std::is_same<decltype(AMinusB), Matrix<T, rowAMinusB, columnAMinusB, Backend>>::value;
    BOOST_CHECK(typeCheckAMinusB);
    CheckCloseEachVectorElement<T>(AMinusB.Elements().GetVector(), expectedAMinusB, acceptableErrorAMinusB);

    // 2x5
    constexpr size_t rowCMinusD = 2;
    constexpr size_t columnCMinusD = 5;
    constexpr size_t elementSizeCMinusD = rowCMinusD * columnCMinusD;

    auto arrayC = MakeVectorC<T>();
    auto arrayD = MakeVectorD<T>();

    auto C = Matrix<T, rowCMinusD, columnCMinusD, Backend>(arrayC);
    auto D = Matrix<T, rowCMinusD, columnCMinusD, Backend>(arrayD);

    auto expectedCMinusD = MakeExpectedVectorCMinusD<T>();

    auto acceptableErrorCMinusD = MakeAcceptableErrorVectorCMinusD<T>();
    for (size_t i = 0; i < elementSizeCMinusD; i++) {
        acceptableErrorCMinusD[i] *= std::numeric_limits<T>::epsilon();
    }

    auto CMinusD = C - D;

    auto typeCheckCMinusD = std::is_same<decltype(CMinusD), Matrix<T, rowCMinusD, columnCMinusD, Backend>>::value;
    BOOST_CHECK(typeCheckCMinusD);
    CheckCloseEachVectorElement<T>(CMinusD.Elements().GetVector(), expectedCMinusD, acceptableErrorCMinusD);

    // throw exception test
    auto arrayE = MakeArrayE<T>();
    auto arrayF = MakeArrayF<T>();
    auto arrayG = MakeArrayG<T>();
    auto arrayH = MakeArrayH<T>();

    auto E = Matrix<T, 3, 2, Backend>(arrayE);
    auto F = Matrix<T, 2, 3, Backend>(arrayF);
    auto G = Matrix<T, 2, 3, Backend>(arrayG);
    auto H = Matrix<T, 2, 2, Backend>(arrayH);

    static_assert(!requires{E - F;});
    static_assert(!requires{F - E;});
    BOOST_CHECK_NO_THROW(F - G);
    BOOST_CHECK_NO_THROW(G - F);
    static_assert(!requires{E - H;});
    static_assert(!requires{H - E;});
    static_assert(!requires{F - H;});
    static_assert(!requires{H - F;});
}
}  // namespace matrix_test_add