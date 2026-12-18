#include "problem.cuh"

struct Volume {
    int depth, height, width;
    __device__ int size() const { return depth * height * width; }
    __device__ int index(int z, int y, int x) const {
        return (z * height + y) * width + x;
    }
};

struct Window {
    Volume input, output, kernel, stride, padding, dilation;

    __device__ int coordinate(int out, int tap, int step, int pad, int gap, bool transpose) const {
        if (!transpose) return out * step - pad + tap * gap;
        int pos = out + pad - tap * gap;
        return pos % step == 0 ? pos / step : -1;
    }

    __device__ int sample(int i, int tap, bool transpose) const {
        int x = coordinate(i % output.width, tap % kernel.width,
                           stride.width, padding.width, dilation.width, transpose);
        int y = coordinate(i / output.width % output.height, tap / kernel.width % kernel.height,
                           stride.height, padding.height, dilation.height, transpose);
        int z = coordinate(i / (output.width * output.height), tap / (kernel.width * kernel.height),
                           stride.depth, padding.depth, dilation.depth, transpose);
        if (x < 0 || x >= input.width || y < 0 || y >= input.height || z < 0 || z >= input.depth)
            return -1;
        return input.index(z, y, x);
    }
};

__device__ float convolution(int i, const float* x, const float* weights, const float* bias,
                             Window window, int channels, int filters, int groups, bool transpose) {
    int plane = i / window.output.size();
    int batch = plane / filters;
    int filter = plane % filters;
    int first = filter / (filters / groups) * (channels / groups);
    float sum = bias ? bias[filter] : 0;
    for (int tap = 0; tap < window.kernel.size(); ++tap) {
        int pos = window.sample(i % window.output.size(), tap, transpose);
        if (pos < 0) continue;
        for (int c = 0; c < channels / groups; ++c) {
            int pair = transpose ? (first + c) * (filters / groups) + filter % (filters / groups)
                                 : filter * (channels / groups) + c;
            int offset = (batch * channels + first + c) * window.input.size();
            sum += x[offset + pos] * weights[pair * window.kernel.size() + tap];
        }
    }
    return sum;
}

__global__ void output_kernel(const float* x, const float* conv_transpose3d_weight, float* out) {
    int64_t instance = blockIdx.x / 6489;
    int i = (blockIdx.x % 6489) * blockDim.x + threadIdx.x;
    if (i >= 1661168) return;
    x += instance * 221184;
    conv_transpose3d_weight += instance * 1728;
    out += instance * 1661168;

    out[i] = convolution(i, x, conv_transpose3d_weight, nullptr,
                Window{{24, 24, 24}, {47, 47, 47}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                8, 8, 1, true);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 1661168 ||
        inputs[0].count != 221184 ||
        inputs[1].count != 1728) return;
    const float* x = inputs[0].fp32();  // [2, 8, 24, 24, 24]
    const float* conv_transpose3d_weight = inputs[1].fp32();  // [8, 8, 3, 3, 3]

    // convolution
    float* out = output.fp32();
    output_kernel<<<6489 * instances, 256, 0, stream>>>(x, conv_transpose3d_weight, out);
}
