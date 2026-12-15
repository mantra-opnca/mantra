// The batch boundary's three operations (mantra_exec::backend) on a device. Sums are the fixed
// pairwise tree of mantra_exec::reduce: adjacent pairs, level by level, an unpaired last term
// carried up unchanged. Compiled with FMA contraction off.

extern "C" __global__ void item_status(const double* values, const double* weights, const int* offered,
                                       int has_weights, int has_offered, int width, int n, int* status) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (has_offered && !offered[i]) { status[i] = 1; return; }
    bool ok = !has_weights || isfinite(weights[i]);
    for (int c = 0; c < width; ++c) ok = ok && isfinite(values[(size_t)i * width + c]);
    status[i] = ok ? 0 : 2;
}

// Leaves of a column sum: `0 + x`, as the host's accumulator forms a term.
extern "C" __global__ void gather_column(const double* values, const int* index, int width, int m, double* out) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (size_t)m * width) return;
    size_t j = e / width, c = e % width;
    out[e] = 0.0 + values[(size_t)index[j] * width + c];
}

// Leaves of a weighted Gram: `0 + (w x[a]) x[b]`.
extern "C" __global__ void gather_gram(const double* values, const double* weights, const int* index,
                                       int has_weights, int width, int m, double* out) {
    size_t ww = (size_t)width * width;
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (size_t)m * ww) return;
    size_t j = e / ww, a = (e % ww) / width, b = e % width;
    size_t item = index[j];
    double left = values[item * width + a];
    if (has_weights) left = weights[item] * left;
    out[e] = 0.0 + left * values[item * width + b];
}

extern "C" __global__ void tree_level(const double* in, double* out, int m, int width) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t half = ((size_t)m + 1) / 2;
    if (e >= half * width) return;
    size_t j = e / width, c = e % width;
    double left = in[(2 * j) * width + c];
    out[e] = (2 * j + 1 < (size_t)m) ? left + in[(2 * j + 1) * width + c] : left;
}

extern "C" __global__ void tree_level_max(const double* in, double* out, int m) {
    size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ((size_t)m + 1) / 2) return;
    double left = in[2 * j];
    out[j] = (2 * j + 1 < (size_t)m) ? fmax(left, in[2 * j + 1]) : left;
}

extern "C" __global__ void gather_scalar(const double* values, const int* index, int m, double* out) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m) out[j] = values[index[j]];
}

extern "C" __global__ void shifted_exp(const double* gathered, double maximum, int m, double* out) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m) out[j] = 0.0 + exp(gathered[j] - maximum);
}

// normalized[j] = shifted[j] / total, its square as the leaf of the next sum, and the weight
// written to its item's slot.
extern "C" __global__ void normalize(const double* shifted, const int* index, double total, int m,
                                     double* squares, double* weights) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    double w = shifted[j] / total;
    squares[j] = 0.0 + w * w;
    weights[index[j]] = w;
}
