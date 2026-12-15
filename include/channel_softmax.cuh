#pragma once
#include "primitives.cuh"

// One thread normalizes a complete channel vector of [rows, channels, spatial].
// The input and output may alias because each thread owns a disjoint vector.
inline void channel_softmax(Batch batch, BatchView<float> input, BatchView<float> output,
                            int rows, int channels, int spatial, cudaStream_t stream) {
    batch.parallel_for(rows * spatial, stream, [=] __device__ (int i) {
        int start = i / spatial * channels * spatial + i % spatial;
        double log_sum = reduce(input + start, channels, spatial, Reduce::LogSumExp);
        for (int c = 0; c < channels; ++c) {
            int offset = start + c * spatial;
            output[offset] = exp(input[offset] - log_sum);
        }
    });
}
