#include <concepts>
#include <cstddef>
#include <mdspan>
#include "src/concept_defines/matrices/matrix_concepts.hpp"
#include "src/concept_defines/types/type_concepts.hpp"
#include "src/matrices/core/transposed_state.hpp"
#include "src/matrices/matrix_slice.hpp"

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
    /* begin constructors declaration */
    MatrixView()
        requires(std::default_initializable<MdView>)
    = default;

    template <typename Src>
        requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<Src>>)
    MatrixView(Src&& mat, MatrixSlice slice)
        requires(MatrixExtent::rank_dynamic() == 0);
    template <typename Src>
        requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<Src>>)
    MatrixView(Src&& mat, Slice rowSlice, Slice columnSlice)
        requires(MatrixExtent::rank_dynamic() == 0);
    /* end constructors declaration */
};

/* begin constructors definition */
template <typename K, typename Extents, typename Layout, typename Backend, core::TransposedState State>
    requires mk_concepts::BLASSupported<Backend, K>
template <typename Src>
    requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<Src>>)
MatrixView<K, Extents, Layout, Backend, State>::MatrixView(Src&& mat, MatrixSlice slice)
    requires(MatrixExtent::rank_dynamic() == 0)
    : _extents{Extents{}} {}
/* end constructors definition */

}  // namespace mknnlib::matrix