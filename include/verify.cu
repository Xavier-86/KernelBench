#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

// Inputs and integral outputs must match bit for bit. Floating outputs use
// numerical equality for ReLU and absolute + relative tolerance otherwise.
template<class T>
__global__ void compare_tiles(const T* values, const T* tile, size_t count,
                              unsigned period, bool exact, unsigned long long* first) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const T got = values[i];
    const T want = tile[i % period];
    if (got == want) return;
    if constexpr (std::is_same_v<T, float>) {
        if (!exact && isfinite(got) && isfinite(want) &&
            fabsf(got - want) <= 1e-4f + 1e-4f * fabsf(want)) return;
    }
    // Only the lowest mismatching lane in each active group can win.
    const int lane = threadIdx.x % warpSize;
    if (lane == __ffs(__activemask()) - 1)
        atomicMin(first, static_cast<unsigned long long>(i * sizeof(T)));
}

extern "C" void compare(const void* values, const void* tile, size_t bytes, unsigned tile_bytes,
                        bool floats, bool exact, unsigned long long* first, cudaStream_t stream) {
    if (floats) {
        compare_tiles<<<(bytes / 4 + 255) / 256, 256, 0, stream>>>(
            static_cast<const float*>(values), static_cast<const float*>(tile),
            bytes / 4, tile_bytes / 4, exact, first);
    } else if (exact && (bytes | tile_bytes) % 4 == 0) {
        compare_tiles<<<(bytes / 4 + 255) / 256, 256, 0, stream>>>(
            static_cast<const uint32_t*>(values), static_cast<const uint32_t*>(tile),
            bytes / 4, tile_bytes / 4, true, first);
    } else {
        compare_tiles<<<(bytes + 255) / 256, 256, 0, stream>>>(
            static_cast<const uint8_t*>(values), static_cast<const uint8_t*>(tile),
            bytes, tile_bytes, true, first);
    }
}

// Read each repeated tile from the cache and write the expanded input once.
// Fall back to narrower loads for odd-sized tensors and partial final pairs.
template<class T>
__global__ void repeat_tile(T* data, const T* tile, size_t count, unsigned period) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) data[i] = tile[i % period];
}

template<class T>
void fill(void* data, const void* tile, size_t bytes, unsigned tile_bytes, cudaStream_t stream) {
    const auto count = bytes / sizeof(T);
    repeat_tile<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<T*>(data), static_cast<const T*>(tile), count, tile_bytes / sizeof(T));
}

extern "C" void expand(void* data, const void* tile, size_t bytes, unsigned tile_bytes,
                       cudaStream_t stream) {
    if ((bytes | tile_bytes) % 16 == 0) fill<uint4>(data, tile, bytes, tile_bytes, stream);
    else if ((bytes | tile_bytes) % 4 == 0) fill<uint32_t>(data, tile, bytes, tile_bytes, stream);
    else fill<uint8_t>(data, tile, bytes, tile_bytes, stream);
}
