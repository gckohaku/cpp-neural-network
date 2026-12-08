#include <boost/mpl/list.hpp>
#include <boost/test/included/unit_test.hpp>
#include <boost/test/tools/interface.hpp>
#include <boost/test/tools/old/interface.hpp>
#include <boost/test/unit_test_suite.hpp>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include "src/matrices/matrix.hpp" // IWYU pragma: keep
#include "tests/test_matrix_mul_vector_defines.hpp"
#include "tests/test_type_defines.hpp"
#include "tests/test_utilities.hpp"

using mknnlib::matrix::MatrixDynamic;

namespace matrix_test_mul {
BOOST_AUTO_TEST_CASE_TEMPLATE(mul_matrix_dynamic_test, Cases, CheckTypeCases) {
    using T = typename Cases::first;
    using Backend = typename Cases::second;

    // 3x3
    constexpr size_t rowAAndB = 3;
    constexpr size_t columnAAndB = 3;
    constexpr size_t elementSizeAAndB = rowAAndB * columnAAndB;

    auto arrayA = MakeVectorA<T>();
    auto arrayB = MakeVectorB<T>();

    auto A = MatrixDynamic<T, Backend>(arrayA, rowAAndB, columnAAndB);
    auto B = MatrixDynamic<T, Backend>(arrayB, rowAAndB, columnAAndB);

    auto expectedAPlusB = MakeExpectedVectorATimesB<T>();

    auto acceptableErrorAPlusB = MakeAcceptableErrorVectorATimesB<T>();

    for (size_t i = 0; i < elementSizeAAndB; i++) {
        acceptableErrorAPlusB[i] *= std::numeric_limits<T>::epsilon();
    }

    auto AHadamardB = A * B;

    auto typeCheckAPlusB = std::is_same<decltype(AHadamardB), MatrixDynamic<T, Backend>>::value;
    BOOST_CHECK(typeCheckAPlusB);
    CheckCloseEachVectorElement<T>(AHadamardB.Elements().GetVector(), expectedAPlusB, acceptableErrorAPlusB);

    // 2x5
    constexpr size_t rowCAndD = 2;
    constexpr size_t columnCAndD = 5;
    constexpr size_t elementSizeCAndD = rowCAndD * columnCAndD;

    auto arrayC = MakeVectorC<T>();
    auto arrayD = MakeVectorD<T>();

    auto C = MatrixDynamic<T, Backend>(arrayC, rowCAndD, columnCAndD);
    auto D = MatrixDynamic<T, Backend>(arrayD, rowCAndD, columnCAndD);

    auto expectedCPlusD = MakeExpectedVectorCTimesD<T>();

    auto acceptableErrorCPlusD = MakeAcceptableErrorVectorCTimesD<T>();
    for (size_t i = 0; i < elementSizeCAndD; i++) {
        acceptableErrorCPlusD[i] *= std::numeric_limits<T>::epsilon();
    }

    auto CHadamardD = C * D;

    auto typeCheckCPlusD = std::is_same<decltype(CHadamardD), MatrixDynamic<T, Backend>>::value;
    BOOST_CHECK(typeCheckCPlusD);
    CheckCloseEachVectorElement<T>(CHadamardD.Elements().GetVector(), expectedCPlusD, acceptableErrorCPlusD);

    // throw exception test
    auto arrayE = MakeVectorE<T>();
    auto arrayF = MakeVectorF<T>();
    auto arrayG = MakeVectorG<T>();
    auto arrayH = MakeVectorH<T>();

    auto E = MatrixDynamic<T, Backend>(arrayE, 3, 2);
    auto F = MatrixDynamic<T, Backend>(arrayF, 2, 3);
    auto G = MatrixDynamic<T, Backend>(arrayG, 2, 3);
    auto H = MatrixDynamic<T, Backend>(arrayH, 2, 2);

    BOOST_CHECK_THROW(E * F, std::domain_error);
    BOOST_CHECK_THROW(F * E, std::domain_error);
    BOOST_CHECK_NO_THROW(F * G);
    BOOST_CHECK_NO_THROW(G * F);
    BOOST_CHECK_THROW(E * H, std::domain_error);
    BOOST_CHECK_THROW(H * E, std::domain_error);
    BOOST_CHECK_THROW(F * H, std::domain_error);
    BOOST_CHECK_THROW(H * F, std::domain_error);
}
}  // namespace matrix_test_add