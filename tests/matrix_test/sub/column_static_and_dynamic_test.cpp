#include <boost/mpl/list.hpp>
#include <boost/test/included/unit_test.hpp>
#include <boost/test/tools/interface.hpp>
#include <boost/test/tools/old/interface.hpp>
#include <boost/test/unit_test_suite.hpp>
#include <cstddef>
#include <limits>
#include <span>

#include "src/matrices/matrix.hpp"  // IWYU pragma: keep
#include "tests/test_matrix_sub_array_defines.hpp"
#include "tests/test_matrix_sub_vector_defines.hpp"
#include "tests/test_type_defines.hpp"
#include "tests/test_utilities.hpp"

using mknnlib::matrix::Matrix;
using mknnlib::matrix::MatrixColumnStatic;
using mknnlib::matrix::MatrixDynamic;

namespace matrix_test_sub {
BOOST_AUTO_TEST_CASE_TEMPLATE(sub_matrix_column_static_and_dynamic_test, Cases, CheckTypeCases) {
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

    auto typeCheckAMinusB = std::is_same<decltype(AMinusB), Matrix<T, std::dynamic_extent, columnAAndB, Backend>>::value;
    auto typeCheckBMinusA = std::is_same<decltype(BMinusA), Matrix<T, std::dynamic_extent, columnAAndB, Backend>>::value;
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

    auto C = MatrixColumnStatic<T, columnCAndD, Backend>(arrayC, rowCAndD);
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

    auto typeCheckCMinusD = std::is_same<decltype(CMinusD), Matrix<T, std::dynamic_extent, columnCAndD, Backend>>::value;
    auto typeCheckDMinusC = std::is_same<decltype(DMinusC), Matrix<T, std::dynamic_extent, columnCAndD, Backend>>::value;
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

    auto columnStaticE = Matrix<T, 3, 2, Backend>(arrayE);
    auto dynamicF = MatrixDynamic<T, Backend>(vectorF, 2, 3);
    auto columnStaticG = Matrix<T, 2, 3, Backend>(arrayG);
    auto dynamicH = MatrixDynamic<T, Backend>(vectorH, 2, 2);
    auto columnStaticH = Matrix<T, 2, 2, Backend>(arrayH);

    BOOST_CHECK_THROW(columnStaticE - dynamicF, std::domain_error);
    BOOST_CHECK_THROW(dynamicF - columnStaticE, std::domain_error);
    BOOST_CHECK_NO_THROW(dynamicF - columnStaticG);
    BOOST_CHECK_NO_THROW(columnStaticG - dynamicF);
    BOOST_CHECK_THROW(columnStaticE - dynamicH, std::domain_error);
    BOOST_CHECK_THROW(dynamicH - columnStaticE, std::domain_error);
    BOOST_CHECK_THROW(dynamicF - columnStaticH, std::domain_error);
    BOOST_CHECK_THROW(columnStaticH - dynamicF, std::domain_error);
}
}  // namespace matrix_test_sub