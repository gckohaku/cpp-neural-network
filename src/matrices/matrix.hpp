#ifndef MKNNLIB_MATRICES_MATRIX_HPP
#define MKNNLIB_MATRICES_MATRIX_HPP

#include <openblas_config.h>

#include <algorithm>
#include <array>
#include <boost/operators.hpp>
#include <cstddef>
#include <iostream>
#include <mdspan>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "src/concept_defines/types/type_concepts.hpp"
#include "src/concept_defines/matrices/matrix_concepts.hpp"
#include "src/matrices/core/blas_storages/blas_storage.hpp"  // IWYU pragma: keep
#include "src/matrices/core/matrix_size_utilities.hpp"
#include "src/matrices/core/transposed_state.hpp"
#include "src/matrices/core/type_utilities.hpp"
#include "src/matrices/core/blas_dispatchers/blas_dispatchers.hpp"  // IWYU pragma: keep
#include "src/matrices/matrix_binary_operators.hpp"                 // IWYU pragma: keep

namespace mknnlib::matrix {
template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
class Matrix;
template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
std::ostream& operator<<(std::ostream& os, const Matrix<K, Row, Col, Backend, State>& mat);

template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
class Matrix {
    template <typename T, std::size_t FRow, std::size_t FCol, typename FBackend, core::TransposedState FState>
        requires mk_concepts::BLASSupported<FBackend, T>
    friend class Matrix;

public:
    // type alias
    using MatrixExtent = std::extents<std::size_t, Row, Col>;
    using ElementType = K;
    using MdView = std::mdspan<K, MatrixExtent, std::layout_left>;
    using MatrixBackend = Backend;
    static constexpr core::TransposedState TransposeState = State;

private:
    MatrixExtent _extents;
    core::Storage<Backend, K, core::MatrixElementSize<MatrixExtent>> _elements;
    MdView _span;

public:
    // TODO: ドキュメントをちゃんと書く
    /* begin constructors declaration */
    // both static
    Matrix()
        requires(Matrix::MatrixExtent::rank_dynamic() == 0);
    template <std::size_t ArrSize>
    Matrix(std::array<K, ArrSize> elements)
        requires(Matrix::MatrixExtent::rank_dynamic() == 0 && ArrSize == Row * Col);
    Matrix(std::vector<K> elements)
        requires(Matrix::MatrixExtent::rank_dynamic() == 0);

    // dynamic included
    template <mk_concepts::SizeCompatible... Sizes>
    explicit Matrix(Sizes... sizes)
        requires(Matrix::MatrixExtent::rank_dynamic() > 0 && sizeof...(Sizes) == Matrix::MatrixExtent::rank_dynamic());

    template <std::size_t ArrSize, mk_concepts::SizeCompatible... Sizes>
    explicit Matrix(std::array<K, ArrSize> elements, Sizes... sizes)
        requires(Matrix::MatrixExtent::rank_dynamic() > 0 && sizeof...(Sizes) == Matrix::MatrixExtent::rank_dynamic());

    template <mk_concepts::SizeCompatible... Sizes>
    explicit Matrix(std::vector<K> elements, Sizes... sizes)
        requires(Matrix::MatrixExtent::rank_dynamic() > 0 && sizeof...(Sizes) == Matrix::MatrixExtent::rank_dynamic());

    // copy constructor
    Matrix(const Matrix& mat);

    template <typename OtherM>
        requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<OtherM>> &&
            !std::same_as<std::remove_cvref_t<OtherM>, Matrix>)
    explicit Matrix(const OtherM& mat);

    // move constructor
    Matrix(Matrix&&);
    /* end constructors declaration */

    /* begin operator overloads declaration */
    // arithmetics compound operators
    template <mk_concepts::ReadableMatrix OppM>
        requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<OppM>> && core::CanDotProduct<Matrix, OppM>)
    auto operator+=(const OppM& mat);

    template <mk_concepts::ReadableMatrix OppM>
        requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<OppM>> && core::CanDotProduct<Matrix, OppM>)
    auto operator-=(const OppM& mat);

    template <mk_concepts::ReadableMatrix OppM>
        requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<OppM>> && core::CanDotProduct<Matrix, OppM>)
    auto operator*=(const OppM& mat);

    // element access
    constexpr ElementType& operator[](const std::size_t a, const std::size_t b);
    constexpr const ElementType& operator[](const std::size_t a, const std::size_t b) const;

    // ostream
    friend std::ostream& operator<< <>(std::ostream& os, const Matrix& mat);
    /* end operator overloads declaration */

    /* begin matrix unique functions declaration */
    constexpr std::size_t RowSize();
    constexpr std::size_t RowSize() const;
    constexpr std::size_t ColumnSize();
    constexpr std::size_t ColumnSize() const;
    constexpr std::size_t ElementSize();
    std::string GetSizeString() const;
    constexpr core::Storage<Backend, K, core::MatrixElementSize<MatrixExtent>>& Elements() noexcept;
    constexpr const core::Storage<Backend, K, core::MatrixElementSize<MatrixExtent>>& Elements() const noexcept;
    constexpr std::size_t Extent(const std::size_t index);
    constexpr std::size_t Extent(const std::size_t index) const;
    constexpr std::extents<std::size_t, Row, Col> Extents();
    constexpr std::extents<std::size_t, Row, Col> Extents() const;
    constexpr std::size_t Stride(const std::size_t index);
    constexpr std::size_t Stride(const std::size_t index) const;
    /* end matrix unique functions declaration */

    /* begin matrix unique arithmetics declaration */
    template <typename OppM>
        requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<OppM>> && core::CanDotProduct<Matrix, OppM>)
    auto Dot(const OppM& mat);
    /* end matrix unique arithmetics declaration */
};

/* begin constructors definition */
// both static
template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
Matrix<K, Row, Col, Backend, State>::Matrix()
    requires(MatrixExtent::rank_dynamic() == 0)
    : _extents{}, _elements{}, _span(_elements.data(), Matrix::MatrixExtent{}) {}

template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
template <std::size_t ArrSize>
Matrix<K, Row, Col, Backend, State>::Matrix(std::array<K, ArrSize> elements)
    requires(MatrixExtent::rank_dynamic() == 0 && ArrSize == Row * Col)
    : _extents{}, _elements{elements}, _span(_elements.data(), Matrix::MatrixExtent{}) {}

template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
Matrix<K, Row, Col, Backend, State>::Matrix(std::vector<K> elements)
    requires(MatrixExtent::rank_dynamic() == 0)
    : _extents{}, _elements{elements}, _span(_elements.data(), Matrix::MatrixExtent{}) {}

// dynamic included
template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
template <mk_concepts::SizeCompatible... Sizes>
Matrix<K, Row, Col, Backend, State>::Matrix(Sizes... sizes)
    requires(MatrixExtent::rank_dynamic() > 0 && sizeof...(Sizes) == MatrixExtent::rank_dynamic())
    : _extents{sizes...}, _elements(_extents.extent(0) * _extents.extent(1)), _span(_elements.data(), _extents) {}

template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
template <std::size_t ArrSize, mk_concepts::SizeCompatible... Sizes>
Matrix<K, Row, Col, Backend, State>::Matrix(std::array<K, ArrSize> elements, Sizes... sizes)
    requires(MatrixExtent::rank_dynamic() > 0 && sizeof...(Sizes) == MatrixExtent::rank_dynamic())
    : _extents{sizes...}, _elements{elements}, _span(_elements.data(), _extents) {}

template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
template <mk_concepts::SizeCompatible... Sizes>
Matrix<K, Row, Col, Backend, State>::Matrix(std::vector<K> elements, Sizes... sizes)
    requires(MatrixExtent::rank_dynamic() > 0 && sizeof...(Sizes) == MatrixExtent::rank_dynamic())
    : _extents{sizes...}, _elements{elements}, _span(_elements.data(), _extents) {}

// copy constructor
template <typename K, size_t Row, size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
Matrix<K, Row, Col, Backend, State>::Matrix(const Matrix<K, Row, Col, Backend, State>& mat) :
    _extents{mat._extents}, _elements(mat._elements), _span(_elements.data(), _extents) {
    // std::cout << "called copy constructor" << std::endl;
}

template <typename K, size_t Row, size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
template <typename OtherM>
    requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<OtherM>> &&
                !std::same_as<std::remove_cvref_t<OtherM>, Matrix<K, Row, Col, Backend, State>>)
Matrix<K, Row, Col, Backend, State>::Matrix(const OtherM& mat) :
    _extents(mat.Extents()), _elements(mat._elements), _span(_elements.data(), _extents) {}

// move constructor
template <typename K, size_t Row, size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
Matrix<K, Row, Col, Backend, State>::Matrix(Matrix<K, Row, Col, Backend, State>&& mat) :
    _extents{mat._extents}, _elements(std::move(mat._elements)), _span(_elements.data(), _extents) {
    // std::cout << "called move constructor" << std::endl;
}
/* end constructors definition */

/* begin operator overloads definition */
// arithmetics compound operators
template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
template <mk_concepts::ReadableMatrix OppM>
    requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<OppM>> &&
        core::CanDotProduct<Matrix<K, Row, Col, Backend, State>, OppM>)
inline auto Matrix<K, Row, Col, Backend, State>::operator+=(const OppM& mat) {
#if !defined(NDEBUG)
    if (this->RowSize() != mat.RowSize() || this->ColumnSize() != mat.ColumnSize()) {
        std::string errorString = "Mismatch matrix size for matrix product.\n";
        errorString += "this size    : " + this->GetSizeString() + "\n";
        errorString += "opponent size: " + mat.GetSizeString() + ".\n";

        throw std::domain_error(errorString);
    }
#endif
    core::BLAS<Backend, K>::add_assign(*this, mat);
    return *this;
}

template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
template <mk_concepts::ReadableMatrix OppM>
    requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<OppM>> &&
        core::CanDotProduct<Matrix<K, Row, Col, Backend, State>, OppM>)
inline auto Matrix<K, Row, Col, Backend, State>::operator-=(const OppM& mat) {
#if !defined(NDEBUG)
    if (this->RowSize() != mat.RowSize() || this->ColumnSize() != mat.ColumnSize()) {
        std::string errorString = "Mismatch matrix size for matrix product.\n";
        errorString += "this size    : " + this->GetSizeString() + "\n";
        errorString += "opponent size: " + mat.GetSizeString() + ".\n";

        throw std::domain_error(errorString);
    }
#endif
    core::BLAS<Backend, K>::subtract_assign(*this, mat);
    return *this;
}

template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
template <mk_concepts::ReadableMatrix OppM>
    requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<OppM>> &&
        core::CanDotProduct<Matrix<K, Row, Col, Backend, State>, OppM>)
inline auto Matrix<K, Row, Col, Backend, State>::operator*=(const OppM& mat) {
#if !defined(NDEBUG)
    if (this->RowSize() != mat.RowSize() || this->ColumnSize() != mat.ColumnSize()) {
        std::string errorString = "Mismatch matrix size for matrix product.\n";
        errorString += "this size    : " + this->GetSizeString() + "\n";
        errorString += "opponent size: " + mat.GetSizeString() + ".\n";

        throw std::domain_error(errorString);
    }
#endif
    core::BLAS<Backend, K>::hadamard_assign(*this, mat);
    return *this;
}

// element access
template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr auto Matrix<K, Row, Col, Backend, State>::operator[](const std::size_t row, const std::size_t column)
    -> ElementType& {
    return this->_span[row, column];
}

template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr auto Matrix<K, Row, Col, Backend, State>::operator[](
    const std::size_t row, const std::size_t column) const -> const ElementType& {
    return this->_span[row, column];
}

// ostream
template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
std::ostream& operator<<(std::ostream& os, const Matrix<K, Row, Col, Backend, State>& mat) {
    for (size_t i = 0; i < mat._extents.extent(0); i++) {
        for (size_t j = 0; j < mat._extents.extent(1); j++) {
            os << mat._span[i, j] << " ";
        }
        os << std::endl;
    }
    return os;
}
/* end operator overloads definition */

/* begin matrix unique functions definition */
template <typename K, size_t Row, size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
std::string Matrix<K, Row, Col, Backend, State>::GetSizeString() const {
    return "(" + std::to_string(_extents.extent(0)) + ", " + std::to_string(_extents.extent(1)) + ")";
}

template <typename K, size_t Row, size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr auto Matrix<K, Row, Col, Backend, State>::Elements() noexcept
    -> core::Storage<Backend, K, core::MatrixElementSize<MatrixExtent>>& {
    return this->_elements;
}

template <typename K, size_t Row, size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr auto Matrix<K, Row, Col, Backend, State>::Elements() const noexcept
    -> const core::Storage<Backend, K, core::MatrixElementSize<MatrixExtent>>& {
    return this->_elements;
}

template <typename K, size_t Row, size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr std::size_t Matrix<K, Row, Col, Backend, State>::Extent(const std::size_t index) {
    return _extents.extent(index);
}

template <typename K, size_t Row, size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr std::size_t Matrix<K, Row, Col, Backend, State>::Extent(const std::size_t index) const {
    return _extents.extent(index);
}

template <typename K, size_t Row, size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr std::extents<std::size_t, Row, Col> Matrix<K, Row, Col, Backend, State>::Extents() {
    return _extents;
}

template <typename K, size_t Row, size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr std::extents<std::size_t, Row, Col> Matrix<K, Row, Col, Backend, State>::Extents() const {
    return _extents;
}

template <typename K, size_t Row, size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr std::size_t Matrix<K, Row, Col, Backend, State>::RowSize() {
    return _extents.extent(0);
}

template <typename K, size_t Row, size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr std::size_t Matrix<K, Row, Col, Backend, State>::RowSize() const {
    return _extents.extent(0);
}

template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr std::size_t Matrix<K, Row, Col, Backend, State>::ColumnSize() {
    return _extents.extent(1);
}

template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr std::size_t Matrix<K, Row, Col, Backend, State>::ColumnSize() const {
    return _extents.extent(1);
}

template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr std::size_t Matrix<K, Row, Col, Backend, State>::ElementSize() {
    return _extents.extent(0) * _extents.extent(1);
}

template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
inline constexpr std::size_t Matrix<K, Row, Col, Backend, State>::Stride(const std::size_t index) {
    return _span.stride(index);
}

/* end matrix unique functions definition */

/* begin matrix unique arithmetics definition */
template <typename K, std::size_t Row, std::size_t Col, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
template <typename OppM>
    requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<OppM>> &&
        core::CanDotProduct<Matrix<K, Row, Col, Backend, State>, OppM>)
inline auto Matrix<K, Row, Col, Backend, State>::Dot(const OppM& mat) {
#if !defined(NDEBUG)
    if (this->ColumnSize() != mat.RowSize()) {
        std::string errorString = "Mismatch matrix size for matrix product.\n";
        errorString += "this size    : " + this->GetSizeString() + "\n";
        errorString += "opponent size: " + mat.GetSizeString() + ".\n";

        throw std::domain_error(errorString);
    }
#endif
    using Result = core::MatrixDotProductResult<Matrix, OppM>;
    constexpr bool isRowDynamic = core::MatrixExtents<Result>::static_extent(0) == std::dynamic_extent;
    constexpr bool isColumnDynamic = core::MatrixExtents<Result>::static_extent(1) == std::dynamic_extent;

    Result result = [&]() -> Result {
        if constexpr (isRowDynamic && isColumnDynamic) {
            return Result{this->_extents.extent(0), mat._extents.extent(1)};
        } else if constexpr (isRowDynamic) {
            return Result{this->_extents.extent(0)};
        } else if constexpr (isColumnDynamic) {
            return Result{mat._extents.extent(1)};
        } else {
            return Result{};
        }
    }();

    core::BLAS<Backend, K>::dot_into(result, *this, mat);
    return result;
}
/* end matrix unique arithmetics definition */
#include "src/matrices/matrix_template_base.hpp"
#include "src/matrices/matrix_view.hpp"
}  // namespace mknnlib::matrix

#endif