constexpr int block_size = 256;

struct Moments {
    float mean;
    float m2;
    int count;
};

__device__ Moments combine(Moments a, Moments b) {
    if (!a.count) return b;
    if (!b.count) return a;
    int count = a.count + b.count;
    float delta = b.mean - a.mean;
    float weight = float(b.count) / count;
    return {a.mean + delta * weight,
            a.m2 + b.m2 + delta * delta * a.count * weight,
            count};
}

__device__ Moments reduce_moments(Moments value) {
    __shared__ Moments scratch[block_size];
    int lane = threadIdx.x;
    scratch[lane] = value;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (lane < stride) scratch[lane] = combine(scratch[lane], scratch[lane + stride]);
        __syncthreads();
    }
    return scratch[0];
}

extern "C" __global__ void layernorm_partials(
    const float *input, float *partials, int width, int tile_size
) {
    int start = blockIdx.x * tile_size;
    int end = min(start + tile_size, width);
    const float *row = input + blockIdx.y * width;
    Moments value{0.f, 0.f, 0};
    for (int i = start + threadIdx.x; i < end; i += block_size) {
        float delta = row[i] - value.mean;
        value.mean += delta / ++value.count;
        value.m2 += delta * (row[i] - value.mean);
    }
    value = reduce_moments(value);
    if (!threadIdx.x) {
        float *tile = partials + (blockIdx.y * gridDim.x + blockIdx.x) * 3;
        tile[0] = value.mean;
        tile[1] = value.m2;
        tile[2] = float(value.count);
    }
}

extern "C" __global__ void layernorm_rows(
    const float *partials, float *stats, int tiles, float epsilon
) {
    Moments value{0.f, 0.f, 0};
    for (int i = threadIdx.x; i < tiles; i += block_size) {
        const float *tile = partials + (blockIdx.x * tiles + i) * 3;
        value = combine(value, {tile[0], tile[1], int(tile[2])});
    }
    value = reduce_moments(value);
    if (!threadIdx.x) {
        stats[blockIdx.x * 2] = value.mean;
        stats[blockIdx.x * 2 + 1] = rsqrtf(value.m2 / value.count + epsilon);
    }
}

extern "C" __global__ void layernorm_affine(
    const float *input, const float *weight, const float *bias,
    const float *stats, float *output, int width
) {
    int col = blockIdx.x * block_size + threadIdx.x;
    if (col >= width) return;
    int row = blockIdx.y;
    int offset = row * width + col;
    float normalized = (input[offset] - stats[row * 2]) * stats[row * 2 + 1];
    output[offset] = normalized * weight[col] + bias[col];
}

extern "C" __global__ void convmax_reduce(
    const float *pooled, float *output, int channels, int sites
) {
    int site = blockIdx.x * block_size + threadIdx.x;
    if (site >= sites) return;
    const float *input = pooled + blockIdx.y * channels * sites + site;
    float maximum = input[0];
    for (int c = 1; c < channels; ++c) {
        maximum = fmaxf(maximum, input[c * sites]);
    }
    float sum = 0.f;
    for (int c = 0; c < channels; ++c) {
        sum += expf(input[c * sites] - maximum);
    }
    output[blockIdx.y * sites + site] = fmaxf(maximum + logf(sum), 0.f);
}
