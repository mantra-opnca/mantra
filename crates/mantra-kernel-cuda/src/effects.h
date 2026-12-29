/* `mantra-model`'s jets on the random effects (`tape_contracted.rs`'s `EtaJet`): the value, the
 * gradient over Q effects, then the Hessian's upper triangle by rows. The same sums in the same
 * order. The generator renames `Jet` and its functions around this text and a walk over it. */
typedef struct { double v[JET_C]; } Jet;

FN Jet jet_of(double value) {
    Jet out;
    int i;
    out.v[0] = value;
    for (i = 1; i < JET_C; i++) out.v[i] = 0.0;
    return out;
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
FN Jet jet_multiply(Jet x, Jet y) {
    Jet out;
    int i, a, b, at = 1 + Q;
    for (i = 0; i < JET_C; i++) out.v[i] = x.v[0] * y.v[i] + y.v[0] * x.v[i];
    out.v[0] = x.v[0] * y.v[0];
    for (a = 1; a <= Q; a++)
        for (b = a; b <= Q; b++) { out.v[at] += x.v[a] * y.v[b] + x.v[b] * y.v[a]; at++; }
    return out;
}
FN Jet jet_unary(Jet x, double value, const double *f) {
    Jet out;
    int i, a, b, at = 1 + Q;
    for (i = 0; i < JET_C; i++) out.v[i] = f[0] * x.v[i];
    out.v[0] = value;
    for (a = 1; a <= Q; a++)
        for (b = a; b <= Q; b++) { out.v[at] += f[1] * x.v[a] * x.v[b]; at++; }
    return out;
}
FN Jet jet_binary(Jet x, Jet y, double value, const double *f) {
    Jet out;
    int i, a, b, at = 1 + Q;
    for (i = 0; i < JET_C; i++) out.v[i] = f[0] * x.v[i] + f[1] * y.v[i];
    out.v[0] = value;
    for (a = 1; a <= Q; a++)
        for (b = a; b <= Q; b++) {
            out.v[at] += f[2] * x.v[a] * x.v[b] + f[3] * (x.v[a] * y.v[b] + x.v[b] * y.v[a])
                + f[4] * y.v[a] * y.v[b];
            at++;
        }
    return out;
}
