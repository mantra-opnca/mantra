/* `mantra-model`'s contracted jets (`tape_contracted.rs`, issue #455): the same sums in the same
 * order. JET_C entries: the value, the summed second derivative, then the directions. One entry is
 * the value alone, and its cotangents the gradient. Arrays held for a lane between launches are
 * strided by lanes; an array of jets keeps an entry's lanes together. */
typedef struct { double v[JET_C]; } Jet;

FN Jet jet_of(double value) {
    Jet out;
    int i;
    out.v[0] = value;
    for (i = 1; i < JET_C; i++) out.v[i] = 0.0;
    return out;
}
FN int jet_is_zero(Jet a) {
    int i;
    for (i = 0; i < JET_C; i++) if (a.v[i] != 0.0) return 0;
    return 1;
}
FN Jet jet_add(Jet a, Jet b) {
    int i;
    for (i = 0; i < JET_C; i++) a.v[i] += b.v[i];
    return a;
}
FN Jet jet_subtract(Jet a, Jet b) {
    int i;
    for (i = 0; i < JET_C; i++) a.v[i] -= b.v[i];
    return a;
}
FN Jet jet_scaled(double factor, Jet a) {
    int i;
    for (i = 0; i < JET_C; i++) a.v[i] = factor * a.v[i];
    return a;
}
FN Jet jet_load(const double *at, long long stride, long long index) {
    Jet out;
    int i;
    for (i = 0; i < JET_C; i++) out.v[i] = at[(index * JET_C + i) * stride];
    return out;
}
FN void jet_store(double *at, long long stride, long long index, Jet a) {
    int i;
    for (i = 0; i < JET_C; i++) at[(index * JET_C + i) * stride] = a.v[i];
}
FN void jet_store_add(double *at, long long stride, long long index, Jet a) {
    int i;
    for (i = 0; i < JET_C; i++) at[(index * JET_C + i) * stride] += a.v[i];
}
FN double jet_along(Jet a, Jet b) {
    double sum = 0.0;
    int j;
    for (j = 2; j < JET_C; j++) sum += a.v[j] * b.v[j];
    return sum;
}

FN Jet jet_multiply(Jet x, Jet y) {
    Jet out;
    int i;
    for (i = 0; i < JET_C; i++) out.v[i] = x.v[0] * y.v[i] + y.v[0] * x.v[i];
    out.v[0] = x.v[0] * y.v[0];
#if JET_C > 1
    out.v[1] += jet_along(x, y) * 2.0;
#endif
    return out;
}
/* `f` holds a function's derivatives from the first on. */
FN Jet jet_unary(Jet x, double value, const double *f) {
    Jet out;
    int i;
    for (i = 0; i < JET_C; i++) out.v[i] = f[0] * x.v[i];
    out.v[0] = value;
#if JET_C > 1
    out.v[1] += f[1] * jet_along(x, x);
#endif
    return out;
}
/* Of two arguments: d1, then the second derivatives 00, 01, 11, then the third 000, 001, 011, 111. */
FN Jet jet_binary(Jet x, Jet y, double value, const double *f) {
    Jet out;
    int i;
    for (i = 0; i < JET_C; i++) out.v[i] = f[0] * x.v[i] + f[1] * y.v[i];
    out.v[0] = value;
#if JET_C > 1
    out.v[1] += f[2] * jet_along(x, x) + f[3] * 2.0 * jet_along(x, y) + f[4] * jet_along(y, y);
#endif
    return out;
}

FN Jet jet_pull_factor(Jet y, Jet o) {
    Jet back;
    int i;
    for (i = 0; i < JET_C; i++) back.v[i] = y.v[0] * o.v[i];
#if JET_C > 1
    back.v[0] += jet_along(y, o) + y.v[1] * o.v[1];
    for (i = 2; i < JET_C; i++) back.v[i] += o.v[1] * 2.0 * y.v[i];
#endif
    return back;
}
FN Jet jet_pull_unary(Jet x, const double *f, Jet o) {
    Jet back;
    int i;
    for (i = 0; i < JET_C; i++) back.v[i] = f[0] * o.v[i];
#if JET_C > 1
    back.v[0] += f[1] * (jet_along(x, o) + o.v[1] * x.v[1]) + f[2] * o.v[1] * jet_along(x, x);
    for (i = 2; i < JET_C; i++) back.v[i] += f[1] * 2.0 * o.v[1] * x.v[i];
#endif
    return back;
}
/* The cotangent of argument `u`. */
FN Jet jet_pull_binary(int u, Jet x, Jet y, const double *f, Jet o) {
    Jet back;
    int i;
    for (i = 0; i < JET_C; i++) back.v[i] = f[u] * o.v[i];
#if JET_C > 1
    back.v[0] += f[2 + u] * (jet_along(x, o) + o.v[1] * x.v[1]);
    for (i = 2; i < JET_C; i++) back.v[i] += o.v[1] * 2.0 * f[2 + u] * x.v[i];
    back.v[0] += f[3 + u] * (jet_along(y, o) + o.v[1] * y.v[1]);
    for (i = 2; i < JET_C; i++) back.v[i] += o.v[1] * 2.0 * f[3 + u] * y.v[i];
    back.v[0] += o.v[1] * (f[5 + u] * jet_along(x, x) + f[6 + u] * 2.0 * jet_along(x, y) + f[7 + u] * jet_along(y, y));
#endif
    return back;
}

/* The derivatives of the named functions from what the walk left: the value, or for softplus its
 * slope. Three where a sweep has directions, else one. */
FN void m_exp_outer(double e, double *f) {
    f[0] = e;
#if JET_C > 1
    f[1] = e; f[2] = e;
#endif
}
FN void m_tanh_outer(double t, double *f) {
    f[0] = 1.0 - t * t;
#if JET_C > 1
    f[1] = -2.0 * t * f[0]; f[2] = f[0] * (6.0 * t * t - 2.0);
#endif
}
FN void m_expit_outer(double s, double *f) {
    f[0] = s * (1.0 - s);
#if JET_C > 1
    f[1] = f[0] * (1.0 - 2.0 * s); f[2] = f[0] * (1.0 - 6.0 * f[0]);
#endif
}
FN void m_softplus_outer(double s, double *f) {
    f[0] = s;
#if JET_C > 1
    f[1] = s * (1.0 - s); f[2] = f[1] * (1.0 - 2.0 * s);
#endif
}
FN void m_reciprocal_outer(double r, double *f) {
    f[0] = -r * r;
#if JET_C > 1
    f[1] = 2.0 * r * r * r; f[2] = -6.0 * r * r * r * r;
#endif
}
