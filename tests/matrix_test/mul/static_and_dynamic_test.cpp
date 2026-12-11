#include <boost/mpl/list.hpp>
#include <boost/test/included/unit_test.hpp>
#include <boost/test/tools/interface.hpp>
#include <boost/test/tools/old/interface.hpp>
#include <boost/test/unit_test_suite.hpp>
#include <cstddef>
#include <limits>

#include "src/matrices/matrix.hpp" // IWYU pragma: keep
#include "tests/test_matrix_mul_array_defines.hpp"
#include "tests/test_matrix_mul_vector_defines.hpp"
#include "tests/test_type_defines.hpp"
#include "tests/test_utilities.hpp"

using mknnlib::matrix::Matrix;
using mknnlib::matrix::MatrixDynamic;

namespace matrix_test_mul {
BOOST_AUTO_TEST_CASE_TEMPLATE(mul_matrix_static_and_dynamic_test, Cases, CheckTypeCases) {
    using T = typename Cases::first;
    using Backend = typename Cases::second;

    // 3x3
    constexpr size_t rowAAndB = 3;
    constexpr size_t columnAAndB = 3;
    constexpr size_t elementSizeAAndB = rowAAndB * columnAAndB;

    auto arrayA = MakeArrayA<T>();
    auto arrayB = MakeVectorB<T>();

    auto A = Matrix<T, rowAAndB, columnAAndB, Backend>(arrayA);
    auto B = MatrixDynamic<T, Backend>(arrayB, rowAAndB, columnAAndB);

    auto expectedATimesB = MakeExpectedVectorATimesB<T>();

    auto acceptableErrorATimesB = MakeAcceptableErrorVectorATimesB<T>();

    for (size_t i = 0; i < elementSizeAAndB; i++) {
        acceptableErrorATimesB[i] *= std::numeric_limits<T>::epsilon();
    }

    auto ATimesB = A * B;
    auto BPlusA = B * A;

    auto typeCheckATimesB = std::is_same<decltype(ATimesB), Matrix<T, rowAAndB, columnAAndB, Backend>>::value;
    auto typeCheckBPlusA = std::is_same<decltype(BPlusA), Matrix<T, rowAAndB, columnAAndB, Backend>>::value;
    BOOST_CHECK(typeCheckATimesB);
    BOOST_CHECK(typeCheckBPlusA);
    CheckCloseEachVectorElement<T>(ATimesB.Elements().GetVector(), expectedATimesB, acceptableErrorATimesB);
    CheckCloseEachVectorElement<T>(BPlusA.Elements().GetVector(), expectedATimesB, acceptableErrorATimesB);

    // 2x5
    constexpr size_t rowCAndD = 2;
    constexpr size_t columnCAndD = 5;
    constexpr size_t elementSizeCAndD = rowCAndD * columnCAndD;

    auto arrayC = MakeArrayC<T>();
    auto arrayD = MakeVectorD<T>();

    auto C = Matrix<T, rowCAndD, columnCAndD, Backend>(arrayC);
    auto D = MatrixDynamic<T, Backend>(arrayD, rowCAndD, columnCAndD);

    auto expectedCTimesD = MakeExpectedVectorCTimesD<T>();

    auto acceptableErrorCTimesD = MakeAcceptableErrorVectorCTimesD<T>();
    for (size_t i = 0; i < elementSizeCAndD; i++) {
        acceptableErrorCTimesD[i] *= std::numeric_limits<T>::epsilon();
    }

    auto CTimesD = C * D;
    auto DPlusC = D * C;

    auto typeCheckCTimesD = std::is_same<decltype(CTimesD), Matrix<T, rowCAndD, columnCAndD, Backend>>::value;
    auto typeCheckDPlusC = std::is_same<decltype(DPlusC), Matrix<T, rowCAndD, columnCAndD, Backend>>::value;
    BOOST_CHECK(typeCheckCTimesD);
    BOOST_CHECK(typeCheckDPlusC);
    CheckCloseEachVectorElement<T>(CTimesD.Elements().GetVector(), expectedCTimesD, acceptableErrorCTimesD);
    CheckCloseEachVectorElement<T>(DPlusC.Elements().GetVector(), expectedCTimesD, acceptableErrorCTimesD);

    // throw exception test
    auto arrayE = MakeArrayE<T>();
    auto vectorF = MakeVectorF<T>();
    auto arrayG = MakeArrayG<T>();
    auto arrayH = MakeArrayH<T>();
    auto vectorH = MakeVectorH<T>();

    auto staticE = Matrix<T, 3, 2, Backend>(arrayE);
    auto dynamicF = MatrixDynamic<T, Backend>(vectorF, 2, 3);
    auto staticG = Matrix<T, 2, 3, Backend>(arrayG);
    auto dynamicH = MatrixDynamic<T, Backend>(vectorH, 2, 2);
    auto staticH = Matrix<T, 2, 2, Backend>(arrayH);

    BOOST_CHECK_THROW(staticE * dynamicF, std::domain_error);
    BOOST_CHECK_THROW(dynamicF * staticE, std::domain_error);
    BOOST_CHECK_NO_THROW(dynamicF * staticG);
    BOOST_CHECK_NO_THROW(staticG * dynamicF);
    BOOST_CHECK_THROW(staticE * dynamicH, std::domain_error);
    BOOST_CHECK_THROW(dynamicH * staticE, std::domain_error);
    BOOST_CHECK_THROW(dynamicF * staticH, std::domain_error);
    BOOST_CHECK_THROW(staticH * dynamicF, std::domain_error);
}
}  // namespace matrix_test_add