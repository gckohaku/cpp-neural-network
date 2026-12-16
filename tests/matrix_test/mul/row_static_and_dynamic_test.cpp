#include <boost/mpl/list.hpp>
#include <boost/test/included/unit_test.hpp>
#include <boost/test/tools/interface.hpp>
#include <boost/test/tools/old/interface.hpp>
#include <boost/test/unit_test_suite.hpp>
#include <cstddef>
#include <limits>
#include <span>

#include "src/matrices/matrix.hpp" // IWYU pragma: keep
#include "tests/test_matrix_mul_array_defines.hpp"
#include "tests/test_matrix_mul_vector_defines.hpp"
#include "tests/test_type_defines.hpp"
#include "tests/test_utilities.hpp"

using mknnlib::matrix::Matrix;
using mknnlib::matrix::MatrixRowStatic;
using mknnlib::matrix::MatrixDynamic;

namespace matrix_test_mul {
BOOST_AUTO_TEST_CASE_TEMPLATE(mul_matrix_row_static_and_dynamic_test, Cases, CheckTypeCases) {
    using T = typename Cases::first;
    using Backend = typename Cases::second;

    // 3x3
    constexpr size_t rowAAndB = 3;
    constexpr size_t columnAAndB = 3;
    constexpr size_t elementSizeAAndB = rowAAndB * columnAAndB;

    auto arrayA = MakeArrayA<T>();
    auto arrayB = MakeVectorB<T>();

    auto A = MatrixRowStatic<T, rowAAndB, Backend>(arrayA, columnAAndB);
    auto B = MatrixDynamic<T, Backend>(arrayB, rowAAndB, columnAAndB);

    auto expectedAPlusB = MakeExpectedVectorATimesB<T>();

    auto acceptableErrorAPlusB = MakeAcceptableErrorVectorATimesB<T>();

    for (size_t i = 0; i < elementSizeAAndB; i++) {
        acceptableErrorAPlusB[i] *= std::numeric_limits<T>::epsilon();
    }

    auto APlusB = A * B;
    auto BPlusA = B * A;

    auto typeCheckAPlusB = std::is_same<decltype(APlusB), Matrix<T, rowAAndB, std::dynamic_extent, Backend>>::value;
    auto typeCheckBPlusA = std::is_same<decltype(BPlusA), Matrix<T, rowAAndB, std::dynamic_extent, Backend>>::value;
    BOOST_CHECK(typeCheckAPlusB);
    BOOST_CHECK(typeCheckBPlusA);
    CheckCloseEachVectorElement<T>(APlusB.Elements().GetVector(), expectedAPlusB, acceptableErrorAPlusB);
    CheckCloseEachVectorElement<T>(BPlusA.Elements().GetVector(), expectedAPlusB, acceptableErrorAPlusB);

    // 2x5
    constexpr size_t rowCAndD = 2;
    constexpr size_t columnCAndD = 5;
    constexpr size_t elementSizeCAndD = rowCAndD * columnCAndD;

    auto arrayC = MakeArrayC<T>();
    auto arrayD = MakeVectorD<T>();

    auto C = MatrixRowStatic<T, rowCAndD, Backend>(arrayC, columnCAndD);
    auto D = MatrixDynamic<T, Backend>(arrayD, rowCAndD, columnCAndD);

    auto expectedCPlusD = MakeExpectedVectorCTimesD<T>();

    auto acceptableErrorCPlusD = MakeAcceptableErrorVectorCTimesD<T>();
    for (size_t i = 0; i < elementSizeCAndD; i++) {
        acceptableErrorCPlusD[i] *= std::numeric_limits<T>::epsilon();
    }

    auto CPlusD = C * D;
    auto DPlusC = D * C;

    auto typeCheckCPlusD = std::is_same<decltype(CPlusD), Matrix<T, rowCAndD, std::dynamic_extent, Backend>>::value;
    auto typeCheckDPlusC = std::is_same<decltype(DPlusC), Matrix<T, rowCAndD, std::dynamic_extent, Backend>>::value;
    BOOST_CHECK(typeCheckCPlusD);
    BOOST_CHECK(typeCheckDPlusC);
    CheckCloseEachVectorElement<T>(CPlusD.Elements().GetVector(), expectedCPlusD, acceptableErrorCPlusD);
    CheckCloseEachVectorElement<T>(DPlusC.Elements().GetVector(), expectedCPlusD, acceptableErrorCPlusD);

    // throw exception test
    auto arrayE = MakeArrayE<T>();
    auto vectorF = MakeVectorF<T>();
    auto arrayG = MakeArrayG<T>();
    auto arrayH = MakeArrayH<T>();
    auto vectorH = MakeVectorH<T>();

    auto rowStaticE = MatrixRowStatic<T, 3, Backend>(arrayE, 2);
    auto dynamicF = MatrixDynamic<T, Backend>(vectorF, 2, 3);
    auto rowStaticG = MatrixRowStatic<T, 2, Backend>(arrayG, 3);
    auto dynamicH = MatrixDynamic<T, Backend>(vectorH, 2, 2);
    auto rowStaticH = MatrixRowStatic<T, 2, Backend>(arrayH, 2);

    BOOST_CHECK_THROW(rowStaticE * dynamicF, std::domain_error);
    BOOST_CHECK_THROW(dynamicF * rowStaticE, std::domain_error);
    BOOST_CHECK_NO_THROW(dynamicF * rowStaticG);
    BOOST_CHECK_NO_THROW(rowStaticG * dynamicF);
    BOOST_CHECK_THROW(rowStaticE * dynamicH, std::domain_error);
    BOOST_CHECK_THROW(dynamicH * rowStaticE, std::domain_error);
    BOOST_CHECK_THROW(dynamicF * rowStaticH, std::domain_error);
    BOOST_CHECK_THROW(rowStaticH * dynamicF, std::domain_error);
}
}  // namespace matrix_test_add