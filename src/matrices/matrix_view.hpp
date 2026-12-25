#include <concepts>
#include <cstddef>
#include <mdspan>
#include "src/concept_defines/matrices/matrix_concepts.hpp"
#include "src/concept_defines/types/type_concepts.hpp"
#include "src/matrices/core/transposed_state.hpp"
#include "src/matrices/matrix_slice.hpp"

namespace mknnlib::matrix {
template <typename K, typename Extents, core::TransposedState State, typename Backend>
    requires mk_concepts::BLASSupported<Backend, K>
class MatrixView {
    template <typename T, std::size_t FRow, std::size_t FCol, core::TransposedState FState, typename FBackend>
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

    // copy constructor
    MatrixView(const MatrixView& mat);

    template <typename OtherM>
        requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<OtherM>> &&
            !std::same_as<std::remove_cvref_t<OtherM>, MatrixView>)
    explicit MatrixView(const OtherM& mat);

    // move constructor
    MatrixView(MatrixView&&);
    /* end constructors declaration */
};

/* begin constructors definition */
// template <typename K, typename Extents, core::TransposedState State, typename Backend>
//     requires mk_concepts::BLASSupported<Backend, K>
// template <typename Src>
//     requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<Src>>)
// MatrixView<K, Extents, State, Backend>::MatrixView(Src&& mat, MatrixSlice slice)
//     requires(MatrixExtent::rank_dynamic() == 0)
//     : _extents{Extents{}} {}

// copy constructor
template <typename K, typename Extents, core::TransposedState State, typename Backend>
    requires mk_concepts::BLASSupported<Backend, K>
MatrixView<K, Extents, State, Backend>::MatrixView(const MatrixView& mat) :
    _extents{mat._extents}, _span(K{}, MatrixExtent{}, std::layout_left{}) {
    // std::cout << "called copy constructor" << std::endl;
}

template <typename K, typename Extents, core::TransposedState State, typename Backend>
    requires mk_concepts::BLASSupported<Backend, K>
template <typename OtherM>
    requires(mk_concepts::ReadableMatrix<std::remove_cvref_t<OtherM>> &&
                !std::same_as<std::remove_cvref_t<OtherM>, MatrixView<K, Extents, State, Backend>>)
MatrixView<K, Extents, State, Backend>::MatrixView(const OtherM& mat) : _extents{mat._extents}, _span(mat._span) {}

// move constructor
template <typename K, typename Extents, core::TransposedState State, typename Backend>
    requires mk_concepts::BLASSupported<Backend, K>
MatrixView<K, Extents, State, Backend>::MatrixView(MatrixView&& mat) :
    _extents{mat._extents}, _span(std::move(mat._span)) {
    // std::cout << "called move constructor" << std::endl;
}
/* end constructors definition */

}  // namespace mknnlib::matrix