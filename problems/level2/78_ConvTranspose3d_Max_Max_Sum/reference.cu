#include "problem.cuh"

__device__ double reduce_sum(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum;
}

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

__device__ float pool(int i, const float* x, Window window, bool average) {
    int base = i / window.output.size() * window.input.size();
    float value = average ? 0 : -__int_as_float(0x7f800000);
    for (int tap = 0; tap < window.kernel.size(); ++tap) {
        int pos = window.sample(i % window.output.size(), tap, false);
        if (pos >= 0)
            value = average ? value + x[base + pos] : fmaxf(value, x[base + pos]);
    }
    return average ? value / window.kernel.size() : value;
}

__global__ void convolution_kernel(
    const float* x,
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 6084;
    int i = (blockIdx.x % 6084) * blockDim.x + threadIdx.x;
    if (i >= 1557376) return;
    x += instance * 110592;
    conv_transpose_weight += instance * 256000;
    conv_transpose_bias += instance * 64;
    convolution_out += instance * 1557376;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{12, 12, 12}, {23, 23, 23}, {5, 5, 5}, {2, 2, 2}, {2, 2, 2}, {1, 1, 1}},
                32, 64, 1, true);
}

__global__ void max_pool3d_kernel(const float* convolution_out, float* max_pool3d_out) {
    int64_t instance = blockIdx.x / 666;
    int i = (blockIdx.x % 666) * blockDim.x + threadIdx.x;
    if (i >= 170368) return;
    convolution_out += instance * 1557376;
    max_pool3d_out += instance * 170368;

    max_pool3d_out[i] = pool(i, convolution_out, Window{{23, 23, 23}, {11, 11, 11}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, false);
}

__global__ void max_pool3d_out_2_kernel(const float* max_pool3d_out, float* max_pool3d_out_2) {
    int64_t instance = blockIdx.x / 14;
    int i = (blockIdx.x % 14) * blockDim.x + threadIdx.x;
    if (i >= 3456) return;
    max_pool3d_out += instance * 170368;
    max_pool3d_out_2 += instance * 3456;

    max_pool3d_out_2[i] = pool(i, max_pool3d_out, Window{{11, 11, 11}, {3, 3, 3}, {3, 3, 3}, {3, 3, 3}, {0, 0, 0}, {1, 1, 1}}, false);
}

__global__ void output_kernel(const float* max_pool3d_out_2, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 54) return;
    max_pool3d_out_2 += instance * 3456;
    out += instance * 54;

    out[i] = reduce_sum(max_pool3d_out_2 + i / 27 * 1728 + i % 27, 64, 27);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 54 ||
        inputs[0].count != 110592 ||
        inputs[1].count != 256000 ||
        inputs[2].count != 64) return;
    const float* x = inputs[0].fp32();  // [2, 32, 12, 12, 12]
    const float* conv_transpose_weight = inputs[1].fp32();  // [32, 64, 5, 5, 5]
    const float* conv_transpose_bias = inputs[2].fp32();  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 1731200 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<6084 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // max_pool3d_with_indices
    float* max_pool3d_out = scratch + 1557376LL * instances;
    max_pool3d_kernel<<<666 * instances, 256, 0, stream>>>(convolution_out, max_pool3d_out);

    // max_pool3d_with_indices
    float* max_pool3d_out_2 = scratch + 1727744LL * instances;
    max_pool3d_out_2_kernel<<<14 * instances, 256, 0, stream>>>(max_pool3d_out, max_pool3d_out_2);

    // sum
    float* out = output.fp32();
    output_kernel<<<instances, 128, 0, stream>>>(max_pool3d_out_2, out);
    cudaFreeAsync(scratch, stream);
}
