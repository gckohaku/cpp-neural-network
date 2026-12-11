#include <boost/mpl/list.hpp>
#include <boost/test/included/unit_test.hpp>
#include <boost/test/tools/interface.hpp>
#include <boost/test/tools/old/interface.hpp>
#include <boost/test/unit_test_suite.hpp>
#include <cstddef>
#include <limits>
#include <type_traits>

#include "src/matrices/matrix.hpp" // IWYU pragma: keep
#include "tests/test_matrix_sub_vector_defines.hpp"
#include "tests/test_type_defines.hpp"
#include "tests/test_utilities.hpp"

using mknnlib::matrix::MatrixRowStatic;

namespace matrix_test_sub {
BOOST_AUTO_TEST_CASE_TEMPLATE(sub_matrix_row_static_test, Cases, CheckTypeCases) {
    using T = typename Cases::first;
    using Backend = typename Cases::second;

    // 3x3
    constexpr size_t rowAAndB = 3;
    constexpr size_t columnAAndB = 3;
    constexpr size_t elementSizeAAndB = rowAAndB * columnAAndB;

    auto arrayA = MakeVectorA<T>();
    auto arrayB = MakeVectorB<T>();

    auto A = MatrixRowStatic<T, rowAAndB, Backend>(arrayA, columnAAndB);
    auto B = MatrixRowStatic<T, rowAAndB, Backend>(arrayB, columnAAndB);

    auto expectedAMinusB = MakeExpectedVectorAMinusB<T>();

    auto acceptableErrorAMinusB = MakeAcceptableErrorVectorAMinusB<T>();

    for (size_t i = 0; i < elementSizeAAndB; i++) {
        acceptableErrorAMinusB[i] *= std::numeric_limits<T>::epsilon();
    }

    auto AMinusB = A - B;

    auto typeCheckAMinusB = std::is_same<decltype(AMinusB), MatrixRowStatic<T, rowAAndB, Backend>>::value;
    BOOST_CHECK(typeCheckAMinusB);
    CheckCloseEachVectorElement<T>(AMinusB.Elements().GetVector(), expectedAMinusB, acceptableErrorAMinusB);

    // 2x5
    constexpr size_t rowCAndD = 2;
    constexpr size_t columnCAndD = 5;
    constexpr size_t elementSizeCAndD = rowCAndD * columnCAndD;

    auto arrayC = MakeVectorC<T>();
    auto arrayD = MakeVectorD<T>();

    auto C = MatrixRowStatic<T, rowCAndD, Backend>(arrayC, columnCAndD);
    auto D = MatrixRowStatic<T, rowCAndD, Backend>(arrayD, columnCAndD);

    auto expectedCMinusD = MakeExpectedVectorCMinusD<T>();

    auto acceptableErrorCMinusD = MakeAcceptableErrorVectorCMinusD<T>();
    for (size_t i = 0; i < elementSizeCAndD; i++) {
        acceptableErrorCMinusD[i] *= std::numeric_limits<T>::epsilon();
    }

    auto CMinusD = C - D;

    auto typeCheckCMinusD = std::is_same<decltype(CMinusD), MatrixRowStatic<T, rowCAndD, Backend>>::value;
    BOOST_CHECK(typeCheckCMinusD);
    CheckCloseEachVectorElement<T>(CMinusD.Elements().GetVector(), expectedCMinusD, acceptableErrorCMinusD);

    // throw exception test
    auto arrayE = MakeVectorE<T>();
    auto arrayF = MakeVectorF<T>();
    auto arrayG = MakeVectorG<T>();
    auto arrayH = MakeVectorH<T>();

    auto E = MatrixRowStatic<T, 3, Backend>(arrayE, 2);
    auto F = MatrixRowStatic<T, 2, Backend>(arrayF, 3);
    auto G = MatrixRowStatic<T, 2, Backend>(arrayG, 3);
    auto H = MatrixRowStatic<T, 2, Backend>(arrayH, 2);

    // BOOST_CHECK_THROW(E - F, std::domain_error);
    static_assert(!requires{E - F;});
    // BOOST_CHECK_THROW(F - E, std::domain_error);
    static_assert(!requires{F - E;});
    BOOST_CHECK_NO_THROW(F - G);
    BOOST_CHECK_NO_THROW(G - F);
    // BOOST_CHECK_THROW(E - H, std::domain_error);
    static_assert(!requires{E - H;});
    // BOOST_CHECK_THROW(H - E, std::domain_error);
    static_assert(!requires{H - E;});
    BOOST_CHECK_THROW(F - H, std::domain_error);
    BOOST_CHECK_THROW(H - F, std::domain_error);
}
}  // namespace matrix_test_add