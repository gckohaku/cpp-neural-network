#ifndef MKNNLIB_MATRICES_CORE_BLAS_DISPATCHERS_OPENBLAS_HPP
#define MKNNLIB_MATRICES_CORE_BLAS_DISPATCHERS_OPENBLAS_HPP

#include <cblas.h>
#include <openblas_config.h>
#include <cstddef>
#include <iostream>  // IWYU pragma: keep

#include "src/concept_defines/types/type_concepts.hpp"
#include "src/concept_defines/matrices/matrix_concepts.hpp"
#include "src/matrices/core/matrix_size_utilities.hpp"
#include "src/matrices/core/blas_backends.hpp"
#include "src/matrices/core/blas_dispatchers/blas_primary_template.hpp"

namespace mknnlib::matrix::core {
template <typename Type>
struct BLAS<OpenBLASBackend, Type> {
    static void axpy(
        const blasint n, const Type alpha, const Type* x, const blasint incx, Type* y, const blasint incy) {
        if constexpr (mk_concepts::SingleFloatingPoint<Type>) {
            cblas_saxpy(n, alpha, x, incx, y, incy);
        } else if constexpr (mk_concepts::DoubleFloatingPoint<Type>) {
            cblas_daxpy(n, alpha, x, incx, y, incy);
        }
    }

    static void gemm(const enum CBLAS_ORDER Order, const enum CBLAS_TRANSPOSE TransA, const enum CBLAS_TRANSPOSE TransB,
        const blasint M, const blasint N, const blasint K, const Type alpha, const Type* A, const blasint lda,
        const Type* B, const blasint ldb, const Type beta, Type* C, const blasint ldc) {
        if constexpr (mk_concepts::SingleFloatingPoint<Type>) {
            cblas_sgemm(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        } else if constexpr (mk_concepts::DoubleFloatingPoint<Type>) {
            cblas_dgemm(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        }
    }

    static void add_into(std::size_t elementSize, Type* destination, const Type* source,
        std::ptrdiff_t destinationStride = 1, std::ptrdiff_t sourceStride = 1) {
        if constexpr (mk_concepts::SingleFloatingPoint<Type>) {
            cblas_saxpy(elementSize, Type{1}, source, sourceStride, destination, destinationStride);
        } else if constexpr (mk_concepts::DoubleFloatingPoint<Type>) {
            cblas_daxpy(elementSize, Type{1}, source, sourceStride, destination, destinationStride);
        }
    }

    template <mk_concepts::WritableMatrix DstM, mk_concepts::ReadableMatrix SrcM>
        requires(std::is_same_v<typename std::remove_cvref_t<DstM>::ElementType, Type> &&
            std::is_same_v<typename std::remove_cvref_t<SrcM>::ElementType, Type> && CompatibleMatrixShape<DstM, SrcM>)
    static inline void add_assign(DstM& destination, const SrcM& source) {
        if constexpr (mk_concepts::SingleFloatingPoint<Type>) {
            // std::cout << "type is single floating point." << std::endl;
            cblas_saxpy(static_cast<blasint>(destination.Extent(0) * destination.Extent(1)), Type{1},
                source.Elements().data(), 1, destination.Elements().data(), 1);
        } else if constexpr (mk_concepts::DoubleFloatingPoint<Type>) {
            // std::cout << "type is double floating point." << std::endl;
            cblas_daxpy(static_cast<blasint>(destination.Extent(0) * destination.Extent(1)), Type{1},
                source.Elements().data(), 1, destination.Elements().data(), 1);
        }
    }

    template <mk_concepts::WritableMatrix DstM, mk_concepts::ReadableMatrix SrcM>
        requires(std::is_same_v<typename std::remove_cvref_t<DstM>::ElementType, Type> &&
            std::is_same_v<typename std::remove_cvref_t<SrcM>::ElementType, Type> && CompatibleMatrixShape<DstM, SrcM>)
    static inline void subtract_assign(DstM& destination, const SrcM& source) {
        // using DstNoRef = std::remove_cvref_t<DstM>;
        // using SrcNoRef = std::remove_cvref_t<SrcM>;
        if constexpr (mk_concepts::SingleFloatingPoint<Type>) {
            cblas_saxpy(static_cast<blasint>(destination.Extent(0) * destination.Extent(1)), Type{-1},
                source.Elements().data(), 1, destination.Elements().data(), 1);
        } else if constexpr (mk_concepts::DoubleFloatingPoint<Type>) {
            cblas_daxpy(static_cast<blasint>(destination.Extent(0) * destination.Extent(1)), Type{-1},
                source.Elements().data(), 1, destination.Elements().data(), 1);
        }
    }

    template <mk_concepts::WritableMatrix DstM, mk_concepts::ReadableMatrix SrcM>
        requires(std::is_same_v<typename std::remove_cvref_t<DstM>::ElementType, Type> &&
            std::is_same_v<typename std::remove_cvref_t<SrcM>::ElementType, Type> && CompatibleMatrixShape<DstM, SrcM>)
    static inline void hadamard_assign(DstM& destination, const SrcM& source) {
        // using DstNoRef = std::remove_cvref_t<DstM>;
        // using SrcNoRef = std::remove_cvref_t<SrcM>;
        std::ranges::transform(
            destination.Elements(), source.Elements(), destination.Elements().begin(), std::multiplies<>());
    }

    template <mk_concepts::WritableMatrix DstM, mk_concepts::ReadableMatrix SrcML, mk_concepts::ReadableMatrix SrcMR>
        requires(std::is_same_v<typename std::remove_cvref_t<DstM>::ElementType, Type> &&
            std::is_same_v<typename std::remove_cvref_t<SrcML>::ElementType, Type> &&
            std::is_same_v<typename std::remove_cvref_t<SrcMR>::ElementType, Type> && CanDotProduct<SrcML, SrcMR>)
    static inline void dot_into(DstM& source, SrcML& lhs, SrcMR& rhs) {
        if constexpr (mk_concepts::SingleFloatingPoint<Type>) {
            cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, static_cast<blasint>(lhs.RowSize()), static_cast<blasint>(rhs.ColumnSize()), static_cast<blasint>(lhs.ColumnSize()), 1.0 , lhs.Elements().data(), static_cast<blasint>(lhs.RowSize()), rhs.Elements().data(), static_cast<blasint>(lhs.ColumnSize()), 0.0, source.Elements().data(), static_cast<blasint>(lhs.RowSize()));
        } else if constexpr (mk_concepts::DoubleFloatingPoint<Type>) {
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, static_cast<blasint>(lhs.RowSize()), static_cast<blasint>(rhs.ColumnSize()), static_cast<blasint>(lhs.ColumnSize()), 1.0 , lhs.Elements().data(), static_cast<blasint>(lhs.RowSize()), rhs.Elements().data(), static_cast<blasint>(lhs.ColumnSize()), 0.0, source.Elements().data(), static_cast<blasint>(lhs.RowSize()));
        }
    }

    static void add_scaled_into(std::size_t elementSize, Type* destination, const Type scaleSize, const Type* source,
        std::ptrdiff_t destinationStride = 1, std::ptrdiff_t sourceStride = 1) {
        if constexpr (mk_concepts::SingleFloatingPoint<Type>) {
            cblas_saxpy(elementSize, scaleSize, source, sourceStride, destination, destinationStride);
        } else if constexpr (mk_concepts::DoubleFloatingPoint<Type>) {
            cblas_daxpy(elementSize, scaleSize, source, sourceStride, destination, destinationStride);
        }
    }
};
}  // namespace mknnlib::matrix::core
#endif