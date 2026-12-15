// One-compartment, first-order absorption, combined normal error: the observation term of one
// subject at one latent vector, per item. f64 throughout; compiled with FMA contraction off.
//
// Gradient coordinates, as mantra_engine::observation_nll_joint_gradient orders them:
//   [log CL, log V, log Ka; residual 0, residual 1; eta_CL, eta_V, eta_Ka]
#define NP 8
#define HALF_LOG_2PI 0.91893853320467274178

struct Dual { double v; double d[NP]; };

__device__ inline Dual operator+(const Dual& a, const Dual& b) { Dual r; r.v = a.v + b.v; for (int i = 0; i < NP; ++i) r.d[i] = a.d[i] + b.d[i]; return r; }
__device__ inline Dual operator-(const Dual& a, const Dual& b) { Dual r; r.v = a.v - b.v; for (int i = 0; i < NP; ++i) r.d[i] = a.d[i] - b.d[i]; return r; }
__device__ inline Dual operator*(const Dual& a, const Dual& b) { Dual r; r.v = a.v * b.v; for (int i = 0; i < NP; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i]; return r; }
__device__ inline Dual operator/(const Dual& a, const Dual& b) { Dual r; r.v = a.v / b.v; for (int i = 0; i < NP; ++i) r.d[i] = (a.d[i] - r.v * b.d[i]) / b.v; return r; }
__device__ inline Dual operator*(const Dual& a, double s) { Dual r; r.v = a.v * s; for (int i = 0; i < NP; ++i) r.d[i] = a.d[i] * s; return r; }
__device__ inline Dual operator+(const Dual& a, double s) { Dual r = a; r.v = a.v + s; return r; }
__device__ inline Dual t_exp(const Dual& a) { Dual r; r.v = exp(a.v); for (int i = 0; i < NP; ++i) r.d[i] = r.v * a.d[i]; return r; }
__device__ inline Dual t_log(const Dual& a) { Dual r; r.v = log(a.v); for (int i = 0; i < NP; ++i) r.d[i] = a.d[i] / a.v; return r; }
__device__ inline double t_exp(double a) { return exp(a); }
__device__ inline double t_log(double a) { return log(a); }
__device__ inline double value_of(const Dual& a) { return a.v; }
__device__ inline double value_of(double a) { return a; }


// Second order: value, gradient and the packed upper triangle of the Hessian.
#define NH (NP * (NP + 1) / 2)
struct Dual2 { double v; double g[NP]; double h[NH]; };
__device__ inline Dual2 unary(const Dual2& a, double f, double f1, double f2) {
    Dual2 r; r.v = f; int k = 0;
    for (int i = 0; i < NP; ++i) { r.g[i] = f1 * a.g[i]; for (int j = i; j < NP; ++j, ++k) r.h[k] = f1 * a.h[k] + f2 * a.g[i] * a.g[j]; }
    return r;
}
__device__ inline Dual2 operator+(const Dual2& a, const Dual2& b) { Dual2 r; r.v = a.v + b.v; for (int i = 0; i < NP; ++i) r.g[i] = a.g[i] + b.g[i]; for (int k = 0; k < NH; ++k) r.h[k] = a.h[k] + b.h[k]; return r; }
__device__ inline Dual2 operator-(const Dual2& a, const Dual2& b) { Dual2 r; r.v = a.v - b.v; for (int i = 0; i < NP; ++i) r.g[i] = a.g[i] - b.g[i]; for (int k = 0; k < NH; ++k) r.h[k] = a.h[k] - b.h[k]; return r; }
__device__ inline Dual2 operator*(const Dual2& a, const Dual2& b) {
    Dual2 r; r.v = a.v * b.v; int k = 0;
    for (int i = 0; i < NP; ++i) { r.g[i] = a.g[i] * b.v + a.v * b.g[i]; for (int j = i; j < NP; ++j, ++k) r.h[k] = a.h[k] * b.v + a.v * b.h[k] + a.g[i] * b.g[j] + a.g[j] * b.g[i]; }
    return r;
}
__device__ inline Dual2 operator/(const Dual2& a, const Dual2& b) { double inv = 1.0 / b.v; return a * unary(b, inv, -inv * inv, 2.0 * inv * inv * inv); }
__device__ inline Dual2 operator*(const Dual2& a, double s) { Dual2 r; r.v = a.v * s; for (int i = 0; i < NP; ++i) r.g[i] = a.g[i] * s; for (int k = 0; k < NH; ++k) r.h[k] = a.h[k] * s; return r; }
__device__ inline Dual2 operator+(const Dual2& a, double s) { Dual2 r = a; r.v = a.v + s; return r; }
__device__ inline Dual2 t_exp(const Dual2& a) { double e = exp(a.v); return unary(a, e, e, e); }
__device__ inline Dual2 t_log(const Dual2& a) { double inv = 1.0 / a.v; return unary(a, log(a.v), inv, -inv * inv); }

template <class T> __device__ inline T seed(double v, int, int, double);
template <> __device__ inline double seed<double>(double v, int, int, double) { return v; }
// A leaf with value v whose derivative is `scale` in coordinates a and b (b < 0 for none).
template <> __device__ inline Dual seed<Dual>(double v, int a, int b, double scale) {
    Dual r; r.v = v; for (int i = 0; i < NP; ++i) r.d[i] = 0.0;
    if (a >= 0) r.d[a] = scale;
    if (b >= 0) r.d[b] = scale;
    return r;
}
template <> __device__ inline Dual2 seed<Dual2>(double v, int a, int b, double scale) {
    Dual2 r; r.v = v; for (int i = 0; i < NP; ++i) r.g[i] = 0.0; for (int k = 0; k < NH; ++k) r.h[k] = 0.0;
    if (a >= 0) r.g[a] = scale;
    if (b >= 0) r.g[b] = scale;
    // a leaf differentiated in its own logarithm (the residual scales) curves in that coordinate
    if (a >= 0 && b < 0 && scale != 1.0) { int k = 0; for (int i = 0; i < a; ++i) k += NP - i; r.h[k] = scale; }
    return r;
}
template <class T> __device__ inline T zero() { return seed<T>(0.0, -1, -1, 0.0); }

template <class T>
__device__ inline T subject_nll(const double* time, const double* value, const int* kind,
                                int begin, int end, const double* eta, const double* par) {
    // log-normal individual parameters: P_i = P exp(eta), so d/d log P == d/d eta.
    T cl = t_exp(seed<T>(par[0] + eta[0], 0, 5, 1.0));
    T v = t_exp(seed<T>(par[1] + eta[1], 1, 6, 1.0));
    T ka = t_exp(seed<T>(par[2] + eta[2], 2, 7, 1.0));
    // residual scales, differentiated in their logarithm
    T sa = seed<T>(par[3], 3, -1, par[3]);
    T sp = seed<T>(par[4], 4, -1, par[4]);
    T k = cl / v;
    T gain = ka / (ka - k);
    T depot = zero<T>();
    T central = zero<T>();
    T nll = zero<T>();
    double t = 0.0;
    for (int r = begin; r < end; ++r) {
        double dt = time[r] - t;
        if (dt > 0.0) {
            T ed = t_exp(ka * (-dt));
            T ek = t_exp(k * (-dt));
            central = central * ek + depot * gain * (ek - ed);
            depot = depot * ed;
            t = time[r];
        }
        if (kind[r] == 1) {
            depot = depot + value[r];
        } else {
            T f = central / v;
            T sd_prop = sp * f;
            T var = sa * sa + sd_prop * sd_prop;
            T res = f * (-1.0) + value[r];
            nll = nll + (t_log(var) * 0.5 + (res * res) / var * 0.5 + HALF_LOG_2PI);
        }
    }
    return nll;
}

extern "C" __global__ void nll_value(const double* time, const double* value, const int* kind,
                                     const int* rec_off, const int* item_subject,
                                     const double* eta, const double* par,
                                     double* out, int* status, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int s = item_subject[i];
    double r = subject_nll<double>(time, value, kind, rec_off[s], rec_off[s + 1], eta + 3 * i, par);
    out[i] = r;
    status[i] = isfinite(r) ? 0 : 1;
}

extern "C" __global__ void nll_gradient(const double* time, const double* value, const int* kind,
                                        const int* rec_off, const int* item_subject,
                                        const double* eta, const double* par,
                                        double* out, double* grad, int* status, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int s = item_subject[i];
    Dual r = subject_nll<Dual>(time, value, kind, rec_off[s], rec_off[s + 1], eta + 3 * i, par);
    out[i] = r.v;
    bool ok = isfinite(r.v);
    for (int j = 0; j < NP; ++j) { grad[(size_t)i * NP + j] = r.d[j]; ok = ok && isfinite(r.d[j]); }
    status[i] = ok ? 0 : 1;
}

extern "C" __global__ void nll_hessian(const double* time, const double* value, const int* kind,
                                       const int* rec_off, const int* item_subject,
                                       const double* eta, const double* par,
                                       double* out, double* grad, double* hess, int* status, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int s = item_subject[i];
    Dual2 r = subject_nll<Dual2>(time, value, kind, rec_off[s], rec_off[s + 1], eta + 3 * i, par);
    out[i] = r.v;
    bool ok = isfinite(r.v);
    for (int j = 0; j < NP; ++j) { grad[(size_t)i * NP + j] = r.g[j]; ok = ok && isfinite(r.g[j]); }
    for (int k = 0; k < NH; ++k) { hess[(size_t)i * NH + k] = r.h[k]; ok = ok && isfinite(r.h[k]); }
    status[i] = ok ? 0 : 1;
}

// Simulation: individual predictions at each observation record and the simulated value under the
// combined normal error, the standard normal draws supplied by the host. `width` output slots
// per item; a subject with fewer observations leaves the rest untouched.
extern "C" __global__ void simulate(const double* time, const double* value, const int* kind,
                                    const int* rec_off, const int* item_subject,
                                    const double* eta, const double* eps, const double* par,
                                    double* pred, double* sim, int* status, int n, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int s = item_subject[i];
    const double* e = eta + 3 * i;
    double cl = exp(par[0] + e[0]), v = exp(par[1] + e[1]), ka = exp(par[2] + e[2]);
    double k = cl / v, gain = ka / (ka - k), depot = 0.0, central = 0.0, t = 0.0;
    int slot = 0; bool ok = true;
    for (int r = rec_off[s]; r < rec_off[s + 1]; ++r) {
        double dt = time[r] - t;
        if (dt > 0.0) {
            double ed = exp(ka * (-dt)), ek = exp(k * (-dt));
            central = central * ek + depot * gain * (ek - ed);
            depot = depot * ed;
            t = time[r];
        }
        if (kind[r] == 1) {
            depot = depot + value[r];
        } else {
            double f = central / v;
            double sd_prop = par[4] * f;
            double y = f + sqrt(par[3] * par[3] + sd_prop * sd_prop) * eps[(size_t)i * width + slot];
            pred[(size_t)i * width + slot] = f;
            sim[(size_t)i * width + slot] = y;
            ok = ok && isfinite(y);
            ++slot;
        }
    }
    status[i] = ok ? 0 : 1;
}

extern "C" __global__ void add_one(const double* x, double* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + 1.0;
}
