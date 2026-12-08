#include <boost/mpl/list.hpp>
#include <boost/test/included/unit_test.hpp>
#include <boost/test/tools/interface.hpp>
#include <boost/test/tools/old/interface.hpp>
#include <boost/test/unit_test_suite.hpp>
#include <cstddef>
#include <limits>
#include <type_traits>

#include "src/matrices/matrix.hpp" // IWYU pragma: keep
#include "tests/test_matrix_mul_vector_defines.hpp"
#include "tests/test_type_defines.hpp"
#include "tests/test_utilities.hpp"

using mknnlib::matrix::MatrixRowStatic;

namespace matrix_test_mul {
BOOST_AUTO_TEST_CASE_TEMPLATE(mul_matrix_row_static_test, Cases, CheckTypeCases) {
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

    auto expectedATimesB = MakeExpectedVectorATimesB<T>();

    auto acceptableErrorATimesB = MakeAcceptableErrorVectorATimesB<T>();

    for (size_t i = 0; i < elementSizeAAndB; i++) {
        acceptableErrorATimesB[i] *= std::numeric_limits<T>::epsilon();
    }

    auto AHadamardB = A * B;

    auto typeCheckATimesB = std::is_same<decltype(AHadamardB), MatrixRowStatic<T, rowAAndB, Backend>>::value;
    BOOST_CHECK(typeCheckATimesB);
    CheckCloseEachVectorElement<T>(AHadamardB.Elements().GetVector(), expectedATimesB, acceptableErrorATimesB);

    // 2x5
    constexpr size_t rowCAndD = 2;
    constexpr size_t columnCAndD = 5;
    constexpr size_t elementSizeCAndD = rowCAndD * columnCAndD;

    auto arrayC = MakeVectorC<T>();
    auto arrayD = MakeVectorD<T>();

    auto C = MatrixRowStatic<T, rowCAndD, Backend>(arrayC, columnCAndD);
    auto D = MatrixRowStatic<T, rowCAndD, Backend>(arrayD, columnCAndD);

    auto expectedCTimesD = MakeExpectedVectorCTimesD<T>();

    auto acceptableErrorCTimesD = MakeAcceptableErrorVectorCTimesD<T>();
    for (size_t i = 0; i < elementSizeCAndD; i++) {
        acceptableErrorCTimesD[i] *= std::numeric_limits<T>::epsilon();
    }

    auto CHadamardD = C * D;

    auto typeCheckCTimesD = std::is_same<decltype(CHadamardD), MatrixRowStatic<T, rowCAndD, Backend>>::value;
    BOOST_CHECK(typeCheckCTimesD);
    CheckCloseEachVectorElement<T>(CHadamardD.Elements().GetVector(), expectedCTimesD, acceptableErrorCTimesD);

    // throw exception test
    auto arrayE = MakeVectorE<T>();
    auto arrayF = MakeVectorF<T>();
    auto arrayG = MakeVectorG<T>();
    auto arrayH = MakeVectorH<T>();

    auto E = MatrixRowStatic<T, 3, Backend>(arrayE, 2);
    auto F = MatrixRowStatic<T, 2, Backend>(arrayF, 3);
    auto G = MatrixRowStatic<T, 2, Backend>(arrayG, 3);
    auto H = MatrixRowStatic<T, 2, Backend>(arrayH, 2);

    // BOOST_CHECK_THROW(E * F, std::domain_error);
    // BOOST_CHECK_THROW(F * E, std::domain_error);
    BOOST_CHECK_NO_THROW(F * G);
    BOOST_CHECK_NO_THROW(G * F);
    // BOOST_CHECK_THROW(E * H, std::domain_error);
    // BOOST_CHECK_THROW(H * E, std::domain_error);
    BOOST_CHECK_THROW(F * H, std::domain_error);
    BOOST_CHECK_THROW(H * F, std::domain_error);
}
}  // namespace matrix_test_add