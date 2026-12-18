#include <cstddef>
#include <mdspan>
#include "src/concept_defines/types/type_concepts.hpp"
#include "src/matrices/core/transposed_state.hpp"

namespace mknnlib::matrix {
template <typename K, typename Extents, typename Layout, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
class MatrixView {
    template <typename T, std::size_t FRow, std::size_t FCol, typename FBackend, core::TransposedState FState>
        requires mk_concepts::BLASSupported<FBackend, T>
    friend class Matrix;

public:
    // type alias
    using MatrixExtent = Extents;
    using ElementType = K;
    using MdView = std::mdspan<K, MatrixExtent, std::layout_left>;
    using MatrixBackend = Backend;
    static constexpr core::TransposedState TransposeState = State;

private:
    MatrixExtent _extents;
    MdView _span;

    public:
    MatrixView()
        requires(MatrixExtent::rank_dynamic() == 0);
        MatrixView(std::mdspan<K, MatrixExtent, std::layout_left> originalSpan)
        requires(MatrixExtent::rank_dynamic() == 0);
};
}  // namespace mknnlib::matrix