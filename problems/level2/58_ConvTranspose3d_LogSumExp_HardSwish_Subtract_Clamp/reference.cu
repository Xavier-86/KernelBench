#include "problem.cuh"

__device__ double reduce_logsumexp(const float* x, int count, int stride) {
    int best = 0;
    for (int j = 1; j < count; ++j) {
        if (x[j * stride] > x[best * stride]) best = j;
    }
    double peak = x[best * stride];
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += exp(x[j * stride] - peak);
    return peak + log(sum);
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

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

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

__global__ void logsumexp_kernel(const float* convolution_out, float* logsumexp_out) {
    int64_t instance = blockIdx.x / 96;
    int i = (blockIdx.x % 96) * blockDim.x + threadIdx.x;
    if (i >= 24334) return;
    convolution_out += instance * 389344;
    logsumexp_out += instance * 24334;

    logsumexp_out[i] = reduce_logsumexp(convolution_out + i / 12167 * 194672 + i % 12167, 16, 12167);
}

__global__ void add_kernel(const float* logsumexp_out, float* add_out) {
    int64_t instance = blockIdx.x / 96;
    int i = (blockIdx.x % 96) * blockDim.x + threadIdx.x;
    if (i >= 24334) return;
    logsumexp_out += instance * 24334;
    add_out += instance * 24334;

    add_out[i] = logsumexp_out[i] + 3.0f;
}

__global__ void sigmoid_kernel(const float* add_out, float* sigmoid_out) {
    int64_t instance = blockIdx.x / 96;
    int i = (blockIdx.x % 96) * blockDim.x + threadIdx.x;
    if (i >= 24334) return;
    add_out += instance * 24334;
    sigmoid_out += instance * 24334;

    sigmoid_out[i] = sigmoid(add_out[i]);
}

__global__ void mul_kernel(const float* logsumexp_out, const float* sigmoid_out, float* mul_out) {
    int64_t instance = blockIdx.x / 96;
    int i = (blockIdx.x % 96) * blockDim.x + threadIdx.x;
    if (i >= 24334) return;
    logsumexp_out += instance * 24334;
    sigmoid_out += instance * 24334;
    mul_out += instance * 24334;

    mul_out[i] = logsumexp_out[i] * sigmoid_out[i];
}

__global__ void div_kernel(const float* mul_out, float* div_out) {
    int64_t instance = blockIdx.x / 96;
    int i = (blockIdx.x % 96) * blockDim.x + threadIdx.x;
    if (i >= 24334) return;
    mul_out += instance * 24334;
    div_out += instance * 24334;

    div_out[i] = mul_out[i] / 6.0f;
}

__global__ void sub_kernel(const float* bias, const float* div_out, float* sub_out) {
    int64_t instance = blockIdx.x / 96;
    int i = (blockIdx.x % 96) * blockDim.x + threadIdx.x;
    if (i >= 24334) return;
    bias += instance * 1;
    div_out += instance * 24334;
    sub_out += instance * 24334;

    sub_out[i] = div_out[i] - bias[0];
}

__global__ void output_kernel(const float* sub_out, float* out) {
    int64_t instance = blockIdx.x / 96;
    int i = (blockIdx.x % 96) * blockDim.x + threadIdx.x;
    if (i >= 24334) return;
    sub_out += instance * 24334;
    out += instance * 24334;

    out[i] = fminf(1.0f, fmaxf(-1.0f, sub_out[i]));
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 24334 ||
        inputs[0].count != 10368 ||
        inputs[1].count != 1 ||
        inputs[2].count != 1296 ||
        inputs[3].count != 16) return;
    const float* x = inputs[0].fp32();  // [2, 3, 12, 12, 12]
    const float* bias = inputs[1].fp32();  // [1, 1, 1, 1]
    const float* conv_transpose_weight = inputs[2].fp32();  // [3, 16, 3, 3, 3]
    const float* conv_transpose_bias = inputs[3].fp32();  // [16]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 535348 * instances, stream) != cudaSuccess)
        return;

    // convolution
    float* convolution_out = scratch;
    convolution_kernel<<<1521 * instances, 256, 0, stream>>>(
        x, conv_transpose_weight, conv_transpose_bias, convolution_out);

    // logsumexp
    float* logsumexp_out = scratch + 389344LL * instances;
    logsumexp_kernel<<<96 * instances, 256, 0, stream>>>(convolution_out, logsumexp_out);

    // add
    float* add_out = scratch + 413678LL * instances;
    add_kernel<<<96 * instances, 256, 0, stream>>>(logsumexp_out, add_out);

    // sigmoid
    float* sigmoid_out = scratch + 438012LL * instances;
    sigmoid_kernel<<<96 * instances, 256, 0, stream>>>(add_out, sigmoid_out);

    // mul
    float* mul_out = scratch + 462346LL * instances;
    mul_kernel<<<96 * instances, 256, 0, stream>>>(logsumexp_out, sigmoid_out, mul_out);

    // div
    float* div_out = scratch + 486680LL * instances;
    div_kernel<<<96 * instances, 256, 0, stream>>>(mul_out, div_out);

    // sub
    float* sub_out = scratch + 511014LL * instances;
    sub_kernel<<<96 * instances, 256, 0, stream>>>(bias, div_out, sub_out);

    // clamp
    float* out = output.fp32();
    output_kernel<<<96 * instances, 256, 0, stream>>>(sub_out, out);
    cudaFreeAsync(scratch, stream);
}
