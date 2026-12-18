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
    int64_t instance = blockIdx.x / 1521;
    int i = (blockIdx.x % 1521) * blockDim.x + threadIdx.x;
    if (i >= 389344) return;
    x += instance * 10368;
    conv_transpose_weight += instance * 1296;
    conv_transpose_bias += instance * 16;
    convolution_out += instance * 389344;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{12, 12, 12}, {23, 23, 23}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                3, 16, 1, true);
}

__global__ void batch_norm_kernel(
    const float* batch_norm_weight,
    const float* batch_norm_bias,
    const float* batch_norm_running_mean,
    const float* batch_norm_running_var,
    const float* convolution_out,
    float* batch_norm_out) {
    int64_t instance = blockIdx.x / 1521;
    int i = (blockIdx.x % 1521) * blockDim.x + threadIdx.x;
    if (i >= 389344) return;
    batch_norm_weight += instance * 16;
    batch_norm_bias += instance * 16;
    batch_norm_running_mean += instance * 16;
    batch_norm_running_var += instance * 16;
    convolution_out += instance * 389344;
    batch_norm_out += instance * 389344;

    int c = i / 12167 % 16;
    batch_norm_out[i] = (convolution_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
}

__global__ void avg_pool3d_kernel(const float* batch_norm_out, float* avg_pool3d_out) {
    int64_t instance = blockIdx.x / 167;
    int i = (blockIdx.x % 167) * blockDim.x + threadIdx.x;
    if (i >= 42592) return;
    batch_norm_out += instance * 389344;
    avg_pool3d_out += instance * 42592;

    avg_pool3d_out[i] = pool(i, batch_norm_out, Window{{23, 23, 23}, {11, 11, 11}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, true);
}

__global__ void output_kernel(const float* avg_pool3d_out, float* out) {
    int64_t instance = blockIdx.x / 16;
    int i = (blockIdx.x % 16) * blockDim.x + threadIdx.x;
    if (i >= 4000) return;
    avg_pool3d_out += instance * 42592;
    out += instance * 4000;

    out[i] = pool(i, avg_pool3d_out, Window{{11, 11, 11}, {5, 5, 5}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}}, true);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 4000 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1296 ||
        inputs[2].count != 16 ||
        inputs[3].count != 16 ||
        inputs[4].count != 16 ||
        inputs[5].count != 16 ||
        inputs[6].count != 16 ||
        inputs[7].count != 1) return;
    const float* x = inputs[0].fp32();  // [2, 3, 12, 12, 12]
    const float* conv_transpose_weight = inputs[1].fp32();  // [3, 16, 3, 3, 3]
    const float* conv_transpose_bias = inputs[2].fp32();  // [16]
    const float* batch_norm_weight = inputs[3].fp32();  // [16]
    const float* batch_norm_bias = inputs[4].fp32();  // [16]
    const float* batch_norm_running_mean = inputs[5].fp32();  // [16]
    const float* batch_norm_running_var = inputs[6].fp32();  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 821280 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<1521 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // Batch normalization with supplied statistics
    float* batch_norm_out = scratch + 389344LL * instances;
    batch_norm_kernel<<<1521 * instances, 256, 0, stream>>>(
        batch_norm_weight, batch_norm_bias, batch_norm_running_mean, batch_norm_running_var, convolution_out, batch_norm_out);

    // avg_pool3d
    float* avg_pool3d_out = scratch + 778688LL * instances;
    avg_pool3d_kernel<<<167 * instances, 256, 0, stream>>>(batch_norm_out, avg_pool3d_out);

    // avg_pool3d
    float* out = output.fp32();
    output_kernel<<<16 * instances, 256, 0, stream>>>(avg_pool3d_out, out);
    cudaFreeAsync(scratch, stream);
}
