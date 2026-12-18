#include "problem.cuh"

__device__ double reduce_min(const float* x, int count, int stride) {
    int best = 0;
    for (int j = 1; j < count; ++j) {
        if (x[j * stride] < x[best * stride]) best = j;
    }
    return x[best * stride];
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

__global__ void convolution_kernel(
    const float* x,
    const float* conv_weight,
    const float* conv_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 50;
    int i = (blockIdx.x % 50) * blockDim.x + threadIdx.x;
    x += instance * 4608;
    conv_weight += instance * 9216;
    conv_bias += instance * 64;
    convolution_out += instance * 12800;

    convolution_out[i] = convolution(i, x, conv_weight, conv_bias,
                Window{{1, 12, 12}, {1, 10, 10}, {1, 3, 3}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}},
                16, 64, 1, false);
}

__global__ void min_kernel(const float* convolution_out, float* min_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 200) return;
    convolution_out += instance * 12800;
    min_out += instance * 200;

    min_out[i] = reduce_min(convolution_out + i / 100 * 6400 + i % 100, 64, 100);
}

__global__ void tanh_kernel(const float* min_out, float* tanh_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 200) return;
    min_out += instance * 200;
    tanh_out += instance * 200;

    tanh_out[i] = tanhf(min_out[i]);
}

__global__ void output_kernel(const float* tanh_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 200) return;
    tanh_out += instance * 200;
    out += instance * 200;

    out[i] = tanhf(tanh_out[i]);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 200 ||
        inputs[0].count != 4608 ||
        inputs[1].count != 9216 ||
        inputs[2].count != 64) return;
    const float* x = inputs[0].fp32();  // [2, 16, 12, 12]
    const float* conv_weight = inputs[1].fp32();  // [64, 16, 3, 3]
    const float* conv_bias = inputs[2].fp32();  // [64]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 13200 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<50 * instances, 256, 0, stream>>>(
        x, conv_weight, conv_bias, convolution_out);

    // min
    float* min_out = scratch + 12800LL * instances;
    min_kernel<<<instances, 256, 0, stream>>>(convolution_out, min_out);

    // tanh
    float* tanh_out = scratch + 13000LL * instances;
    tanh_kernel<<<instances, 256, 0, stream>>>(min_out, tanh_out);

    // tanh
    float* out = output.fp32();
    output_kernel<<<instances, 256, 0, stream>>>(tanh_out, out);
    cudaFreeAsync(scratch, stream);
}
