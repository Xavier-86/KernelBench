#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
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
    const float* conv_transpose_weight,
    const float* conv_transpose_bias,
    float* convolution_out) {
    int64_t instance = blockIdx.x / 3042;
    int i = (blockIdx.x % 3042) * blockDim.x + threadIdx.x;
    if (i >= 778688) return;
    x += instance * 55296;
    conv_transpose_weight += instance * 13824;
    conv_transpose_bias += instance * 32;
    convolution_out += instance * 778688;

    convolution_out[i] = convolution(i, x, conv_transpose_weight, conv_transpose_bias,
                Window{{12, 12, 12}, {23, 23, 23}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
                16, 32, 1, true);
}

__global__ void batch_norm_kernel(
    const float* batch_norm_weight,
    const float* batch_norm_bias,
    const float* batch_norm_running_mean,
    const float* batch_norm_running_var,
    const float* convolution_out,
    float* batch_norm_out) {
    int64_t instance = blockIdx.x / 3042;
    int i = (blockIdx.x % 3042) * blockDim.x + threadIdx.x;
    if (i >= 778688) return;
    batch_norm_weight += instance * 32;
    batch_norm_bias += instance * 32;
    batch_norm_running_mean += instance * 32;
    batch_norm_running_var += instance * 32;
    convolution_out += instance * 778688;
    batch_norm_out += instance * 778688;

    int c = i / 12167 % 32;
    batch_norm_out[i] = (convolution_out[i] - batch_norm_running_mean[c]) * rsqrtf(batch_norm_running_var[c] + 1e-05f) * batch_norm_weight[c] + batch_norm_bias[c];
}

__global__ void mean_kernel(const float* batch_norm_out, float* mean_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 64) return;
    batch_norm_out += instance * 778688;
    mean_out += instance * 64;

    mean_out[i] = reduce_mean(batch_norm_out + i / 1 * 12167 + i % 1, 12167, 1);
}

__global__ void output_kernel(const float* batch_norm_out, const float* mean_out, float* out) {
    int64_t instance = blockIdx.x / 3042;
    int i = (blockIdx.x % 3042) * blockDim.x + threadIdx.x;
    if (i >= 778688) return;
    batch_norm_out += instance * 778688;
    mean_out += instance * 64;
    out += instance * 778688;

    out[i] = batch_norm_out[i] - mean_out[i / 12167 % 64];
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 778688 ||
        inputs[0].count != 55296 ||
        inputs[1].count != 13824 ||
        inputs[2].count != 32 ||
        inputs[3].count != 32 ||
        inputs[4].count != 32 ||
        inputs[5].count != 32 ||
        inputs[6].count != 32 ||
        inputs[7].count != 1) return;
    const float* x = inputs[0].fp32();  // [2, 16, 12, 12, 12]
    const float* conv_transpose_weight = inputs[1].fp32();  // [16, 32, 3, 3, 3]
    const float* conv_transpose_bias = inputs[2].fp32();  // [32]
    const float* batch_norm_weight = inputs[3].fp32();  // [32]
    const float* batch_norm_bias = inputs[4].fp32();  // [32]
    const float* batch_norm_running_mean = inputs[5].fp32();  // [32]
    const float* batch_norm_running_var = inputs[6].fp32();  // [32]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 1557440 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<3042 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // Batch normalization with supplied statistics
    float* batch_norm_out = scratch + 778688LL * instances;
    batch_norm_kernel<<<3042 * instances, 256, 0, stream>>>(
        batch_norm_weight, batch_norm_bias, batch_norm_running_mean, batch_norm_running_var, convolution_out, batch_norm_out);

    // mean
    float* mean_out = scratch + 1557376LL * instances;
    mean_kernel<<<instances, 128, 0, stream>>>(batch_norm_out, mean_out);

    // sub
    float* out = output.fp32();
    output_kernel<<<3042 * instances, 256, 0, stream>>>(batch_norm_out, mean_out, out);
    cudaFreeAsync(scratch, stream);
}
