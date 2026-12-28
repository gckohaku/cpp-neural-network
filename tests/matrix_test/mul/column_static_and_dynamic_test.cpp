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
using mknnlib::matrix::MatrixColumnStatic;
using mknnlib::matrix::MatrixDynamic;

namespace matrix_test_mul {
BOOST_AUTO_TEST_CASE_TEMPLATE(mul_matrix_column_static_and_dynamic_test, Cases, CheckTypeCases) {
    using T = typename Cases::first;
    using Backend = typename Cases::second;

    // 3x3
    constexpr size_t rowAAndB = 3;
    constexpr size_t columnAAndB = 3;
    constexpr size_t elementSizeAAndB = rowAAndB * columnAAndB;

    auto arrayA = MakeArrayA<T>();
    auto arrayB = MakeVectorB<T>();

    auto A = MatrixColumnStatic<T, columnAAndB, Backend>(arrayA, rowAAndB);
    auto B = MatrixDynamic<T, Backend>(arrayB, rowAAndB, columnAAndB);

    auto expectedAPlusB = MakeExpectedVectorATimesB<T>();

    auto acceptableErrorAPlusB = MakeAcceptableErrorVectorATimesB<T>();

    for (size_t i = 0; i < elementSizeAAndB; i++) {
        acceptableErrorAPlusB[i] *= std::numeric_limits<T>::epsilon();
    }

    auto APlusB = A * B;
    auto BPlusA = B * A;

    auto typeCheckAPlusB = std::is_same<decltype(APlusB), Matrix<T, std::dynamic_extent, columnAAndB, Backend>>::value;
    auto typeCheckBPlusA = std::is_same<decltype(BPlusA), Matrix<T, std::dynamic_extent, columnAAndB, Backend>>::value;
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

    auto C = MatrixColumnStatic<T, columnCAndD, Backend>(arrayC, rowCAndD);
    auto D = MatrixDynamic<T, Backend>(arrayD, rowCAndD, columnCAndD);

    auto expectedCPlusD = MakeExpectedVectorCTimesD<T>();

    auto acceptableErrorCPlusD = MakeAcceptableErrorVectorCTimesD<T>();
    for (size_t i = 0; i < elementSizeCAndD; i++) {
        acceptableErrorCPlusD[i] *= std::numeric_limits<T>::epsilon();
    }

    auto CPlusD = C * D;
    auto DPlusC = D * C;

    auto typeCheckCPlusD = std::is_same<decltype(CPlusD), Matrix<T, std::dynamic_extent, columnCAndD, Backend>>::value;
    auto typeCheckDPlusC = std::is_same<decltype(DPlusC), Matrix<T, std::dynamic_extent, columnCAndD, Backend>>::value;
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

    auto columnStaticE = MatrixColumnStatic<T, 2, Backend>(arrayE, 3);
    auto dynamicF = MatrixDynamic<T, Backend>(vectorF, 2, 3);
    auto columnStaticG = MatrixColumnStatic<T, 3, Backend>(arrayG, 2);
    auto dynamicH = MatrixDynamic<T, Backend>(vectorH, 2, 2);
    auto columnStaticH = MatrixColumnStatic<T, 2, Backend>(arrayH, 2);

    BOOST_CHECK_THROW(columnStaticE * dynamicF, std::domain_error);
    BOOST_CHECK_THROW(dynamicF * columnStaticE, std::domain_error);
    BOOST_CHECK_NO_THROW(dynamicF * columnStaticG);
    BOOST_CHECK_NO_THROW(columnStaticG * dynamicF);
    BOOST_CHECK_THROW(columnStaticE * dynamicH, std::domain_error);
    BOOST_CHECK_THROW(dynamicH * columnStaticE, std::domain_error);
    BOOST_CHECK_THROW(dynamicF * columnStaticH, std::domain_error);
    BOOST_CHECK_THROW(columnStaticH * dynamicF, std::domain_error);
}
}  // namespace matrix_test_add