#include <boost/mpl/list.hpp>
#include <boost/test/included/unit_test.hpp>
#include <boost/test/tools/interface.hpp>
#include <boost/test/tools/old/interface.hpp>
#include <boost/test/unit_test_suite.hpp>
#include <cstddef>
#include <limits>

#include "src/matrices/matrix.hpp" // IWYU pragma: keep
#include "tests/test_matrix_sub_array_defines.hpp"
#include "tests/test_matrix_sub_vector_defines.hpp"
#include "tests/test_type_defines.hpp"
#include "tests/test_utilities.hpp"

using mknnlib::matrix::Matrix;
using mknnlib::matrix::MatrixColumnStatic;

namespace matrix_test_sub {
BOOST_AUTO_TEST_CASE_TEMPLATE(sub_matrix_static_and_column_static_test, Cases, CheckTypeCases) {
    using T = typename Cases::first;
    using Backend = typename Cases::second;

    // 3x3
    constexpr size_t rowAAndB = 3;
    constexpr size_t columnAAndB = 3;
    constexpr size_t elementSizeAAndB = rowAAndB * columnAAndB;

    auto arrayA = MakeArrayA<T>();
    auto arrayB = MakeVectorB<T>();

    auto A = Matrix<T, rowAAndB, columnAAndB, Backend>(arrayA);
    auto B = MatrixColumnStatic<T, columnAAndB, Backend>(arrayB, rowAAndB);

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

    auto typeCheckAMinusB = std::is_same<decltype(AMinusB), Matrix<T, rowAAndB, columnAAndB, Backend>>::value;
    auto typeCheckBMinusA = std::is_same<decltype(BMinusA), Matrix<T, rowAAndB, columnAAndB, Backend>>::value;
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

    auto C = Matrix<T, rowCAndD, columnCAndD, Backend>(arrayC);
    auto D = MatrixColumnStatic<T, columnCAndD, Backend>(arrayD, rowCAndD);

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

    auto typeCheckCMinusD = std::is_same<decltype(CMinusD), Matrix<T, rowCAndD, columnCAndD, Backend>>::value;
    auto typeCheckDMinusC = std::is_same<decltype(DMinusC), Matrix<T, rowCAndD, columnCAndD, Backend>>::value;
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

    auto staticE = Matrix<T, 3, 2, Backend>(arrayE);
    auto columnStaticF = MatrixColumnStatic<T, 3, Backend>(vectorF, 2);
    auto staticG = Matrix<T, 2, 3, Backend>(arrayG);
    auto columnStaticH = MatrixColumnStatic<T, 2, Backend>(vectorH, 2);
    auto staticH = Matrix<T, 2, 2, Backend>(arrayH);

    // BOOST_CHECK_THROW(staticE - rowStaticF, std::domain_error);
    static_assert(!requires{staticE - columnStaticF;});
    // BOOST_CHECK_THROW(rowStaticF - staticE, std::domain_error);
    static_assert(!requires{columnStaticF - staticE;});
    BOOST_CHECK_NO_THROW(columnStaticF - staticG);
    BOOST_CHECK_NO_THROW(staticG - columnStaticF);
    BOOST_CHECK_THROW(staticE - columnStaticH, std::domain_error);
    BOOST_CHECK_THROW(columnStaticH - staticE, std::domain_error);
    // BOOST_CHECK_THROW(rowStaticF - staticH, std::domain_error);
    static_assert(!requires{columnStaticF - staticH;});
    // BOOST_CHECK_THROW(staticH - rowStaticF, std::domain_error);
    static_assert(!requires{staticH - columnStaticF;});
}
}  // namespace matrix_test_add