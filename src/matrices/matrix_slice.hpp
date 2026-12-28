#include <cstddef>

namespace mknnlib {
struct Slice {
    std::size_t offset;
    std::size_t length;
};

namespace matrix {
struct MatrixSlice {
    Slice rowSlice;
    Slice columnSlice;
};
}  // namespace matrix
}  // namespace mknnlib
