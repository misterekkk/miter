#pragma once

// Leaf ids of the symmetric grower: one per row (position), the leaf's path bits, and under
// MITER_EXP_MC=shex the class above them (k << depth | path, core/exp_mc.hpp). 16 bits: up to
// 65536 (class, leaf) cells, i.e. every K <= 256 at depth 8 (was 8 bits: K * 2^depth <= 256).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>

namespace miter {

using LeafId = std::uint16_t;

/// Largest number of (class, leaf) cells a level or a tree's leaves can have (the LeafId range).
inline constexpr std::size_t kMaxLeafCells = std::size_t{1} << 16U;

/// Per-leaf scratch of the symmetric grower (was T[256] on the stack): n zeroed elements, in an
/// inline buffer up to kInline (every tree without MITER_EXP_MC=shex: 2 x 256 children + 1), on
/// the heap beyond (shex with K x 2^depth > 256 cells). Used as a T* (pointer arithmetic, calls).
template <class T> class LeafBuf {
public:
    static constexpr std::size_t kInline = 513U;

    // noexcept: the grower's scans are noexcept; out of memory ends the process, as a throw from
    // them would.
    explicit LeafBuf(std::size_t n) noexcept {
        if (n > kInline) {
            heap_.reset(new (std::nothrow) T[n]()); // value-initialized: zeros
            if (!heap_) {
                std::abort();
            }
            p_ = heap_.get();
        } else {
            p_ = inline_;
            std::fill_n(inline_, n, T{});
        }
    }
    LeafBuf(const LeafBuf&) = delete;
    LeafBuf& operator=(const LeafBuf&) = delete;
    LeafBuf(LeafBuf&&) = delete;
    LeafBuf& operator=(LeafBuf&&) = delete;
    ~LeafBuf() = default;

    // NOLINTNEXTLINE(google-explicit-constructor,hicpp-explicit-conversions): an array stand-in
    operator T*() noexcept { return p_; }
    // NOLINTNEXTLINE(google-explicit-constructor,hicpp-explicit-conversions): an array stand-in
    operator const T*() const noexcept { return p_; }
    template <class I> T& operator[](I i) noexcept { return p_[static_cast<std::size_t>(i)]; }
    template <class I> const T& operator[](I i) const noexcept {
        return p_[static_cast<std::size_t>(i)];
    }
    T* data() noexcept { return p_; }

private:
    T inline_[kInline]; // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    std::unique_ptr<T[]> heap_;
    T* p_ = nullptr;
};

/// The LeafBuf size of a level with n_leaves (class, leaf) cells: its children and one more.
constexpr std::size_t leaf_buf_n(std::size_t n_leaves) noexcept {
    return 2U * n_leaves + 1U;
}

} // namespace miter
