
// ---- Linear compartmental system by matrix exponential (two states), per (subject, draw). ----
// exp(K dt) by a Pade [6/6] approximant with scaling and squaring, written for this spike: the
// inverse of the 2x2 denominator is closed form (the engine uses LU with pivoting on a general n).
// Gradient coordinates: [log CL, log V1, log Q, log V2; sigma_add (log); eta_CL], slots 6-7 unused.

template <class T> struct M2 { T a, b, c, d; };
template <class T> __device__ inline M2<T> mmul(const M2<T>& x, const M2<T>& y) {
    M2<T> r; r.a = x.a * y.a + x.b * y.c; r.b = x.a * y.b + x.b * y.d;
    r.c = x.c * y.a + x.d * y.c; r.d = x.c * y.b + x.d * y.d; return r;
}
template <class T> __device__ inline M2<T> madd(const M2<T>& x, const M2<T>& y, double s) {
    M2<T> r; r.a = x.a + y.a * s; r.b = x.b + y.b * s; r.c = x.c + y.c * s; r.d = x.d + y.d * s; return r;
}
template <class T> __device__ inline M2<T> expm2(const M2<T>& k, double dt) {
    double n1 = fabs(value_of(k.a)) + fabs(value_of(k.c)), n2 = fabs(value_of(k.b)) + fabs(value_of(k.d));
    double norm = fmax(n1, n2) * dt;
    int s = 0; double scale = dt;
    while (norm > 0.25 && s < 60) { norm *= 0.5; scale *= 0.5; ++s; }
    M2<T> A; A.a = k.a * scale; A.b = k.b * scale; A.c = k.c * scale; A.d = k.d * scale;
    const double c[7] = {1.0, 1.0 / 2.0, 5.0 / 44.0, 1.0 / 66.0, 1.0 / 792.0, 1.0 / 15840.0, 1.0 / 665280.0};
    T one = seed<T>(1.0, -1, -1, 0.0), nil = zero<T>();
    M2<T> I; I.a = one; I.b = nil; I.c = nil; I.d = one;
    M2<T> even = I, odd; odd.a = nil; odd.b = nil; odd.c = nil; odd.d = nil;
    M2<T> P = I;
    for (int j = 1; j <= 6; ++j) {
        P = mmul(P, A);
        if (j & 1) odd = madd(odd, P, c[j]); else even = madd(even, P, c[j]);
    }
    M2<T> N = madd(even, odd, 1.0), D = madd(even, odd, -1.0);
    T det = D.a * D.d - D.b * D.c;
    M2<T> R;   // D^-1 N
    R.a = (D.d * N.a - D.b * N.c) / det; R.b = (D.d * N.b - D.b * N.d) / det;
    R.c = (D.a * N.c - D.c * N.a) / det; R.d = (D.a * N.d - D.c * N.b) / det;
    for (int j = 0; j < s; ++j) R = mmul(R, R);
    return R;
}

template <class T>
__device__ inline T mx_nll(const double* time, const double* value, const int* kind, int records,
                           const double* eta, const double* par) {
    T cl = t_exp(seed<T>(par[0] + eta[0], 0, 5, 1.0));
    T v1 = t_exp(seed<T>(par[1], 1, -1, 1.0));
    T q = t_exp(seed<T>(par[2], 2, -1, 1.0));
    T v2 = t_exp(seed<T>(par[3], 3, -1, 1.0));
    T sa = seed<T>(par[4], 4, -1, par[4]);
    T k12 = q / v1, k21 = q / v2;
    M2<T> K; K.a = zero<T>() - (cl / v1 + k12); K.b = k21; K.c = k12; K.d = zero<T>() - k21;
    T x1 = zero<T>(), x2 = zero<T>(), nll = zero<T>();
    double t = 0.0;
    for (int r = 0; r < records; ++r) {
        double dt = time[r] - t;
        if (dt > 0.0) {
            M2<T> phi = expm2(K, dt);
            T y1 = phi.a * x1 + phi.b * x2, y2 = phi.c * x1 + phi.d * x2;
            x1 = y1; x2 = y2; t = time[r];
        }
        if (kind[r] == 1) { x1 = x1 + value[r]; }
        else {
            T var = sa * sa;
            T res = x1 * -1.0 + value[r];
            nll = nll + (t_log(var) * 0.5 + res * res / var * 0.5 + HALF_LOG_2PI);
        }
    }
    return nll;
}

extern "C" __global__ void mx_gradient(const double* time, const double* value, const int* kind, int records,
                                       const double* eta, const double* par,
                                       double* out, double* grad, int* status, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Dual r = mx_nll<Dual>(time, value, kind, records, eta + i, par);
    out[i] = r.v;
    bool ok = isfinite(r.v);
    for (int j = 0; j < 6; ++j) { grad[(size_t)i * 6 + j] = r.d[j]; ok = ok && isfinite(r.d[j]); }
    status[i] = ok ? 0 : 1;
}

extern "C" __global__ void mx_value(const double* time, const double* value, const int* kind, int records,
                                    const double* eta, const double* par, double* out, int* status, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double r = mx_nll<double>(time, value, kind, records, eta + i, par);
    out[i] = r; status[i] = isfinite(r) ? 0 : 1;
}
