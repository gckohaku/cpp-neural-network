#include <boost/mpl/list.hpp>
#include <boost/test/included/unit_test.hpp>
#include <boost/test/tools/interface.hpp>
#include <boost/test/tools/old/interface.hpp>
#include <boost/test/unit_test_suite.hpp>
#include <cstddef>
#include <limits>

#include "src/matrices/matrix.hpp"  // IWYU pragma: keep
#include "tests/test_matrix_sub_array_defines.hpp"
#include "tests/test_matrix_sub_vector_defines.hpp"
#include "tests/test_type_defines.hpp"
#include "tests/test_utilities.hpp"

using mknnlib::matrix::Matrix;
using mknnlib::matrix::MatrixRowStatic;
using mknnlib::matrix::MatrixDynamic;

namespace matrix_test_sub {
BOOST_AUTO_TEST_CASE_TEMPLATE(sub_row_matrix_static_and_dynamic_test, Cases, CheckTypeCases) {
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

    auto expectedAMinusB = MakeExpectedVectorAMinusB<T>();
    auto expectedBMinusA = MakeExpectedVectorBMinusA<T>();

    auto acceptableErrorAMinusB = MakeAcceptableErrorVectorAMinusB<T>();
    auto acceptableErrorBMinusA = MakeAcceptableErrorVectorAMinusB<T>();

    for (size_t i = 0; i < elementSizeAAndB; i++) {
        acceptableErrorAMinusB[i] *= std::numeric_limits<T>::epsilon();
        acceptableErrorBMinusA[i] *= std::numeric_limits<T>::epsilon();
    }

    auto AMinusB = A - B;
    auto BMinusA = B - A;

    auto typeCheckAMinusB = std::is_same<decltype(AMinusB), Matrix<T, rowAAndB, std::dynamic_extent, Backend>>::value;
    auto typeCheckBMinusA = std::is_same<decltype(BMinusA), Matrix<T, rowAAndB, std::dynamic_extent, Backend>>::value;
    BOOST_CHECK(typeCheckAMinusB);
    BOOST_CHECK(typeCheckBMinusA);
    CheckCloseEachVectorElement<T>(AMinusB.Elements().GetVector(), expectedAMinusB, acceptableErrorAMinusB);
    CheckCloseEachVectorElement<T>(BMinusA.Elements().GetVector(), expectedBMinusA, acceptableErrorBMinusA);

    // 2x5
    constexpr size_t rowCAndD = 2;
    constexpr size_t columnCAndD = 5;
    constexpr size_t elementSizeCAndD = rowCAndD * columnCAndD;

    auto arrayC = MakeArrayC<T>();
    auto arrayD = MakeVectorD<T>();

    auto C = MatrixRowStatic<T, rowCAndD, Backend>(arrayC, columnCAndD);
    auto D = MatrixDynamic<T, Backend>(arrayD, rowCAndD, columnCAndD);

    auto expectedCMinusD = MakeExpectedVectorCMinusD<T>();
    auto expectedDMinusC = MakeExpectedVectorDMinusC<T>();

    auto acceptableErrorCMinusD = MakeAcceptableErrorVectorCMinusD<T>();
    auto acceptableErrorDMinusC = MakeAcceptableErrorVectorCMinusD<T>();
    for (size_t i = 0; i < elementSizeCAndD; i++) {
        acceptableErrorCMinusD[i] *= std::numeric_limits<T>::epsilon();
        acceptableErrorDMinusC[i] *= std::numeric_limits<T>::epsilon();
    }

    auto CMinusD = C - D;
    auto DMinusC = D - C;

    auto typeCheckCMinusD = std::is_same<decltype(CMinusD), Matrix<T, rowCAndD, std::dynamic_extent, Backend>>::value;
    auto typeCheckDMinusC = std::is_same<decltype(DMinusC), Matrix<T, rowCAndD, std::dynamic_extent, Backend>>::value;
    BOOST_CHECK(typeCheckCMinusD);
    BOOST_CHECK(typeCheckDMinusC);
    CheckCloseEachVectorElement<T>(CMinusD.Elements().GetVector(), expectedCMinusD, acceptableErrorCMinusD);
    CheckCloseEachVectorElement<T>(DMinusC.Elements().GetVector(), expectedDMinusC, acceptableErrorDMinusC);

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

    BOOST_CHECK_THROW(rowStaticE - dynamicF, std::domain_error);
    BOOST_CHECK_THROW(dynamicF - rowStaticE, std::domain_error);
    BOOST_CHECK_NO_THROW(dynamicF - rowStaticG);
    BOOST_CHECK_NO_THROW(rowStaticG - dynamicF);
    BOOST_CHECK_THROW(rowStaticE - dynamicH, std::domain_error);
    BOOST_CHECK_THROW(dynamicH - rowStaticE, std::domain_error);
    BOOST_CHECK_THROW(dynamicF - rowStaticH, std::domain_error);
    BOOST_CHECK_THROW(rowStaticH - dynamicF, std::domain_error);
}
}  // namespace matrix_test_sub