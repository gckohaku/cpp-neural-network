#ifndef MKNNLIB_MATRICES_CORE_BLAS_STORAGES_OPENBLAS_STATIC_STORAGE
#define MKNNLIB_MATRICES_CORE_BLAS_STORAGES_OPENBLAS_STATIC_STORAGE

#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/matrices/core/blas_backends.hpp"
#include "src/matrices/core/blas_storages/storage_primary_template.hpp"

namespace mknnlib::matrix::core {
template <typename T, size_t Size>
struct Storage<OpenBLASBackend, T, Size> {
private:
    std::array<T, Size> _elements;

public:
    using iterator = std::array<T, Size>::iterator;
    using const_iterator = std::array<T, Size>::const_iterator;
    using size_type = std::array<T, Size>::size_type;

    Storage();

    Storage(std::array<T, Size> elements);
    Storage(T init);
    Storage(std::vector<T> elements);

    // copy constructor
    Storage(const Storage&) = default;
    Storage(const Storage<OpenBLASBackend, T, std::dynamic_extent>& elements);

    // move constructor
    Storage(Storage&&) = default;

    Storage& operator=(const Storage&) = default;
    Storage& operator=(Storage&&) = default;

    constexpr std::array<T, Size>& elements() noexcept;
    constexpr const std::array<T, Size>& elements() const noexcept;

    constexpr size_type size() const noexcept;
    constexpr T* data() noexcept;
    constexpr const T* data() const noexcept;

    constexpr iterator begin() noexcept;
    constexpr const_iterator begin() const noexcept;

    constexpr iterator end() noexcept;
    constexpr const_iterator end() const noexcept;

    std::vector<T> GetVector();
    std::vector<T> GetVector() const;
    std::array<T, Size> GetArray();
    std::array<T, Size> GetArray() const;
};

template <typename T, size_t Size>
Storage<OpenBLASBackend, T, Size>::Storage() : _elements({}) {};

template <typename T, size_t Size>
Storage<OpenBLASBackend, T, Size>::Storage(T init) : _elements(T{init}) {};

template <typename T, size_t Size>
Storage<OpenBLASBackend, T, Size>::Storage(std::array<T, Size> elements) : _elements(elements) {};

template <typename T, size_t Size>
Storage<OpenBLASBackend, T, Size>::Storage(std::vector<T> elements) : _elements{} {
#ifndef NDEBUG
    if (elements.size() != Size) {
        throw std::invalid_argument("At Storage constructor: invalid element size");
    }
#endif

    std::copy(elements.begin(), elements.end(), _elements.begin());
}

// copy constructor
template <typename T, size_t Size>
Storage<OpenBLASBackend, T, Size>::Storage(const Storage<OpenBLASBackend, T, std::dynamic_extent>& elements) {
#ifndef NDEBUG
    if (elements.size() != Size) {
        throw std::invalid_argument("At Storage constructor: invalid element size");
    }
#endif
    std::copy(elements.begin(), elements.end(), _elements.begin());
}

template <typename T, size_t Size>
inline constexpr std::array<T, Size>& Storage<OpenBLASBackend, T, Size>::elements() noexcept {
    return this->_elements;
}

template <typename T, size_t Size>
inline constexpr const std::array<T, Size>& Storage<OpenBLASBackend, T, Size>::elements() const noexcept {
    return this->_elements;
}

template <typename T, size_t Size>
inline constexpr auto Storage<OpenBLASBackend, T, Size>::size() const noexcept -> size_type {
    return _elements.size();
}

template <typename T, size_t Size>
inline constexpr T* Storage<OpenBLASBackend, T, Size>::data() noexcept {
    return _elements.data();
}

template <typename T, size_t Size>
inline constexpr const T* Storage<OpenBLASBackend, T, Size>::data() const noexcept {
    return _elements.data();
}

template <typename T, size_t Size>
inline constexpr auto Storage<OpenBLASBackend, T, Size>::begin() noexcept -> iterator {
    return _elements.begin();
}

template <typename T, size_t Size>
inline constexpr auto Storage<OpenBLASBackend, T, Size>::begin() const noexcept -> const_iterator {
    return _elements.begin();
}

template <typename T, size_t Size>
inline constexpr auto Storage<OpenBLASBackend, T, Size>::end() noexcept -> iterator {
    return _elements.end();
}

template <typename T, size_t Size>
inline constexpr auto Storage<OpenBLASBackend, T, Size>::end() const noexcept -> const_iterator {
    return _elements.end();
}

template <typename T, size_t Size>
std::vector<T> Storage<OpenBLASBackend, T, Size>::GetVector() {
    std::vector<T> vec(this->_elements.begin(), this->_elements.end());
    return vec;
}

template <typename T, size_t Size>
std::vector<T> Storage<OpenBLASBackend, T, Size>::GetVector() const {
    std::vector<T> vec(this->_elements.begin(), this->_elements.end());
    return vec;
}

template <typename T, size_t Size>
std::array<T, Size> Storage<OpenBLASBackend, T, Size>::GetArray() {
    return this->_elements;
}

template <typename T, size_t Size>
std::array<T, Size> Storage<OpenBLASBackend, T, Size>::GetArray() const {
    return this->_elements;
}
}  // namespace mknnlib::matrix::core

#endif