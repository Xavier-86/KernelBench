#include "problem.cuh"

__device__ double reduce_mean(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += x[j * stride];
    return sum / count;
}

__device__ double reduce_norm(const float* x, int count, int stride) {
    double sum = 0;
    for (int j = 0; j < count; ++j) sum += double(x[j * stride]) * x[j * stride];
    return sqrt(sum);
}

__global__ void sub_kernel(const float* anchor, const float* positive, float* sub_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    anchor += instance * 256;
    positive += instance * 256;
    sub_out += instance * 256;

    sub_out[i] = anchor[i] - positive[i];
}

__global__ void add_kernel(const float* sub_out, float* add_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    sub_out += instance * 256;
    add_out += instance * 256;

    add_out[i] = sub_out[i] + 1e-06f;
}

__global__ void norm_kernel(const float* add_out, float* norm_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    add_out += instance * 256;
    norm_out += instance * 2;

    norm_out[i] = reduce_norm(add_out + i / 1 * 128 + i % 1, 128, 1);
}

__global__ void sub_out_2_kernel(const float* anchor, const float* negative, float* sub_out_2) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    anchor += instance * 256;
    negative += instance * 256;
    sub_out_2 += instance * 256;

    sub_out_2[i] = anchor[i] - negative[i];
}

__global__ void add_out_2_kernel(const float* sub_out_2, float* add_out_2) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    sub_out_2 += instance * 256;
    add_out_2 += instance * 256;

    add_out_2[i] = sub_out_2[i] + 1e-06f;
}

__global__ void norm_out_2_kernel(const float* add_out_2, float* norm_out_2) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    add_out_2 += instance * 256;
    norm_out_2 += instance * 2;

    norm_out_2[i] = reduce_norm(add_out_2 + i / 1 * 128 + i % 1, 128, 1);
}

__global__ void add_out_3_kernel(const float* norm_out, float* add_out_3) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    norm_out += instance * 2;
    add_out_3 += instance * 2;

    add_out_3[i] = norm_out[i] + 1.0f;
}

__global__ void sub_out_3_kernel(const float* norm_out_2, const float* add_out_3, float* sub_out_3) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    norm_out_2 += instance * 2;
    add_out_3 += instance * 2;
    sub_out_3 += instance * 2;

    sub_out_3[i] = add_out_3[i] - norm_out_2[i];
}

__global__ void clamp_min_kernel(const float* sub_out_3, float* clamp_min_out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 2) return;
    sub_out_3 += instance * 2;
    clamp_min_out += instance * 2;

    clamp_min_out[i] = fminf(3e+38f, fmaxf(0.0f, sub_out_3[i]));
}

__global__ void output_kernel(const float* clamp_min_out, float* out) {
    int64_t instance = blockIdx.x;
    int i = threadIdx.x;
    if (i >= 1) return;
    clamp_min_out += instance * 2;
    out += instance * 1;

    out[i] = reduce_mean(clamp_min_out + i / 1 * 2 + i % 1, 2, 1);
}

void solve(const Tensor* inputs, Tensor output, cudaStream_t stream) {
    const int instances = output.instances;
    if (instances == 0) return;
    if (output.count != 1 ||
        inputs[0].count != 256 ||
        inputs[1].count != 256 ||
        inputs[2].count != 256) return;
    const float* anchor = inputs[0].fp32();  // [2, 128]
    const float* positive = inputs[1].fp32();  // [2, 128]
    const float* negative = inputs[2].fp32();  // [2, 128]
    float* scratch = nullptr;
    if (cudaMallocAsync(&scratch, sizeof(float) * 1034 * instances, stream) != cudaSuccess)
        return;

    // sub
    float* sub_out = scratch;
    sub_kernel<<<instances, 256, 0, stream>>>(anchor, positive, sub_out);

    // add
    float* add_out = scratch + 256LL * instances;
    add_kernel<<<instances, 256, 0, stream>>>(sub_out, add_out);

    // norm
    float* norm_out = scratch + 512LL * instances;
    norm_kernel<<<instances, 32, 0, stream>>>(add_out, norm_out);

    // sub
    float* sub_out_2 = scratch + 514LL * instances;
    sub_out_2_kernel<<<instances, 256, 0, stream>>>(anchor, negative, sub_out_2);

    // add
    float* add_out_2 = scratch + 770LL * instances;
    add_out_2_kernel<<<instances, 256, 0, stream>>>(sub_out_2, add_out_2);

    // norm
    float* norm_out_2 = scratch + 1026LL * instances;
    norm_out_2_kernel<<<instances, 32, 0, stream>>>(add_out_2, norm_out_2);

    // add
    float* add_out_3 = scratch + 1028LL * instances;
    add_out_3_kernel<<<instances, 32, 0, stream>>>(norm_out, add_out_3);

    // sub
    float* sub_out_3 = scratch + 1030LL * instances;
    sub_out_3_kernel<<<instances, 32, 0, stream>>>(norm_out_2, add_out_3, sub_out_3);

    // clamp_min
    float* clamp_min_out = scratch + 1032LL * instances;
    clamp_min_kernel<<<instances, 32, 0, stream>>>(sub_out_3, clamp_min_out);

    // mean
    float* out = output.fp32();
    output_kernel<<<instances, 32, 0, stream>>>(clamp_min_out, out);
    cudaFreeAsync(scratch, stream);
}
