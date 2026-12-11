#include <boost/mpl/list.hpp>
#include <boost/test/included/unit_test.hpp>
#include <boost/test/tools/interface.hpp>
#include <boost/test/tools/old/interface.hpp>
#include <boost/test/unit_test_suite.hpp>
#include <cstddef>
#include <limits>

#include "src/matrices/matrix.hpp"
#include "tests/test_matrix_mul_array_defines.hpp"
#include "tests/test_matrix_mul_vector_defines.hpp"
#include "tests/test_type_defines.hpp"
#include "tests/test_utilities.hpp"

using mknnlib::matrix::Matrix;
using mknnlib::matrix::MatrixRowStatic;

namespace matrix_test_mul {
BOOST_AUTO_TEST_CASE_TEMPLATE(mul_matrix_static_and_row_static_test, Cases, CheckTypeCases) {
    using T = typename Cases::first;
    using Backend = typename Cases::second;

    // 3x3
    constexpr size_t rowAAndB = 3;
    constexpr size_t columnAAndB = 3;
    constexpr size_t elementSizeAAndB = rowAAndB * columnAAndB;

    auto arrayA = MakeArrayA<T>();
    auto arrayB = MakeVectorB<T>();

    auto A = Matrix<T, rowAAndB, columnAAndB, Backend>(arrayA);
    auto B = MatrixRowStatic<T, rowAAndB, Backend>(arrayB, columnAAndB);

    auto expectedAPlusB = MakeExpectedVectorATimesB<T>();

    auto acceptableErrorAPlusB = MakeAcceptableErrorVectorATimesB<T>();

    for (size_t i = 0; i < elementSizeAAndB; i++) {
        acceptableErrorAPlusB[i] *= std::numeric_limits<T>::epsilon();
    }

    auto AHadamardB = A * B;
    auto BHadamardA = B * A;

    auto typeCheckAPlusB = std::is_same<decltype(AHadamardB), Matrix<T, rowAAndB, columnAAndB, Backend>>::value;
    auto typeCheckBPlusA = std::is_same<decltype(BHadamardA), Matrix<T, rowAAndB, columnAAndB, Backend>>::value;
    BOOST_CHECK(typeCheckAPlusB);
    BOOST_CHECK(typeCheckBPlusA);
    CheckCloseEachVectorElement<T>(AHadamardB.Elements().GetVector(), expectedAPlusB, acceptableErrorAPlusB);
    CheckCloseEachVectorElement<T>(BHadamardA.Elements().GetVector(), expectedAPlusB, acceptableErrorAPlusB);

    // 2x5
    constexpr size_t rowCAndD = 2;
    constexpr size_t columnCAndD = 5;
    constexpr size_t elementSizeCAndD = rowCAndD * columnCAndD;

    auto arrayC = MakeArrayC<T>();
    auto arrayD = MakeVectorD<T>();

    auto C = Matrix<T, rowCAndD, columnCAndD, Backend>(arrayC);
    auto D = MatrixRowStatic<T, rowCAndD, Backend>(arrayD, columnCAndD);

    auto expectedCPlusD = MakeExpectedVectorCTimesD<T>();

    auto acceptableErrorCPlusD = MakeAcceptableErrorVectorCTimesD<T>();
    for (size_t i = 0; i < elementSizeCAndD; i++) {
        acceptableErrorCPlusD[i] *= std::numeric_limits<T>::epsilon();
    }

    auto CHadamardD = C * D;
    auto DHadamardC = D * C;

    auto typeCheckCPlusD = std::is_same<decltype(CHadamardD), Matrix<T, rowCAndD, columnCAndD, Backend>>::value;
    auto typeCheckDPlusC = std::is_same<decltype(DHadamardC), Matrix<T, rowCAndD, columnCAndD, Backend>>::value;
    BOOST_CHECK(typeCheckCPlusD);
    BOOST_CHECK(typeCheckDPlusC);
    CheckCloseEachVectorElement<T>(CHadamardD.Elements().GetVector(), expectedCPlusD, acceptableErrorCPlusD);
    CheckCloseEachVectorElement<T>(DHadamardC.Elements().GetVector(), expectedCPlusD, acceptableErrorCPlusD);

    // throw exception test
    auto arrayE = MakeArrayE<T>();
    auto vectorF = MakeVectorF<T>();
    auto arrayG = MakeArrayG<T>();
    auto arrayH = MakeArrayH<T>();
    auto vectorH = MakeVectorH<T>();

    auto staticE = Matrix<T, 3, 2, Backend>(arrayE);
    auto rowStaticF = MatrixRowStatic<T, 2, Backend>(vectorF, 3);
    auto staticG = Matrix<T, 2, 3, Backend>(arrayG);
    auto rowStaticH = MatrixRowStatic<T, 2, Backend>(vectorH, 2);
    auto staticH = Matrix<T, 2, 2, Backend>(arrayH);

    // BOOST_CHECK_THROW(staticE * rowStaticF, std::domain_error);
    static_assert(!requires{staticE * rowStaticF;});
    // BOOST_CHECK_THROW(rowStaticF * staticE, std::domain_error);
    static_assert(!requires{rowStaticF * staticE;});
    BOOST_CHECK_NO_THROW(rowStaticF * staticG);
    BOOST_CHECK_NO_THROW(staticG * rowStaticF);
    // BOOST_CHECK_THROW(staticE * rowStaticH, std::domain_error);
    static_assert(!requires{staticE * rowStaticH;});
    // BOOST_CHECK_THROW(rowStaticH * staticE, std::domain_error);
    static_assert(!requires{rowStaticH * staticE;});
    BOOST_CHECK_THROW(rowStaticF * staticH, std::domain_error);
    BOOST_CHECK_THROW(staticH * rowStaticF, std::domain_error);
}
}  // namespace matrix_test_add