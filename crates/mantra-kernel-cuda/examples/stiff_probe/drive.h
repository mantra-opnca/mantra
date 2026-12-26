/* `rodas4_jet`'s value-only drive (`mantra-engine`'s `rodas4_jet.rs`, issue #425), one lane at a time:
 * the same decisions on the same numbers in the same order, over one solve of one run of targets.
 * The generated text before this defines
 *
 *   N states, FILLED entries of the factored stage matrix, BUDGET, RTOL;
 *   int rhs(leaf, stride, y, out)              the recorded right-hand side; 0 where no arm holds
 *   int jacobian(leaf, stride, y, f0, w)       -J over the pattern, zero where elimination fills in
 *   void add_diagonal(w, value)
 *   int factor(w)                              -1 once factored on the diagonal; else the column
 *                                              whose pivot is elsewhere, the columns before it done
 *   void solve(w, b)
 *   void spread(w, a)                          the filled entries as a dense matrix
 *   double atol_of(int i)
 *
 * The engine evaluates the slope at a step's start twice, for the differences and for the first
 * stage; it is one number and is evaluated once here.
 *
 * `real` is the step control's number. Where HOLLOW is defined, `double` is a stand-in whose
 * arithmetic is integer (`hollow.h`) and every solve takes HOLLOW steps of one length: the same
 * loads, stores, calls and branches with no floating-point work, for what the rest costs.
 */
enum { RUNNING = 0, DONE = 1, NO_ARM = 2, STEP_BUDGET = 3, STEP_SIZE = 4, REJECTIONS = 5, SINGULAR = 6 };
#define PIVOT_FLOOR 1e-300

typedef struct {
    real t, h;
    int next, accepted, rejected, rejects_left, status, started, in_step, exchanges;
    /* The row order last eliminated in, and the last that none of the written ones is. */
    int order, spare;
    /* The recorded path of the right-hand side that last held. */
    int arm, none;
    unsigned char rows[32];
} Lane;


FN double m_rms(const double *v, const double *y, const double *less) {
    double sum = 0.0;
    int i;
    for (i = 0; i < N; i++) {
        double x = less ? v[i] - less[i] : v[i];
        double q = x / (atol_of(i) + RTOL * m_abs(y[i]));
        sum += q * q;
    }
    return sqrt(sum / (double)N);
}

#ifndef HOLLOW
/* `rodas4::starting_step`. 0 where no arm holds, with the point in `y1`. */
FN_CALLED int starting_step(const double *leaf, int stride, int *arm, const double *y, double span, double *y1, double *h) {
    double k0[N], f1[N], d0, d1, h0, d2, largest, h1;
    int i;
    for (i = 0; i < N; i++) y1[i] = y[i];
    if (!rhs(leaf, stride, arm, y, k0)) return 0;
    d0 = m_rms(y, y, 0);
    d1 = m_rms(k0, y, 0);
    h0 = d0 < 1e-5 || d1 < 1e-5 || !m_finite(d1) ? 1e-6 : 0.01 * d0 / d1;
    h0 = m_min(h0, span);
    for (i = 0; i < N; i++) y1[i] = y[i] + k0[i] * h0;
    if (!rhs(leaf, stride, arm, y1, f1)) return 0;
    d2 = m_rms(f1, y, k0) / h0;
    largest = m_finite(d2) ? m_max(d1, d2) : m_double(0x7ff0000000000000ULL);
    if (largest <= 1e-15) h1 = m_max(h0 * 1e-3, 1e-6);
    else if (m_finite(largest)) h1 = m_pow(0.01 / largest, 0.25);
    else h1 = h0;
    *h = m_min(m_min(100.0 * h0, h1), span);
    return 1;
}
#endif

/* `JetLu::factor`: the row with the largest entry comes up. 0 if singular. */
FN_CALLED int factor_exchanging(double *a, int *rows) {
    int col, row, k;
    for (row = 0; row < N; row++) rows[row] = row;
    for (col = 0; col < N; col++) {
        int most = col;
        double largest = m_abs(a[col * N + col]);
        for (row = col + 1; row < N; row++) {
            double v = m_abs(a[row * N + col]);
            if (v > largest) { largest = v; most = row; }
        }
        if (largest <= PIVOT_FLOOR) return 0;
        if (most != col) {
            int at = rows[most];
            rows[most] = rows[col];
            rows[col] = at;
            for (k = 0; k < N; k++) {
                double v = a[most * N + k];
                a[most * N + k] = a[col * N + k];
                a[col * N + k] = v;
            }
        }
        for (row = col + 1; row < N; row++) {
            double f = a[row * N + col] / a[col * N + col];
            for (k = col + 1; k < N; k++) a[row * N + k] = a[row * N + k] - f * a[col * N + k];
            a[row * N + col] = f;
        }
    }
    return 1;
}
FN_CALLED void solve_exchanged(const double *a, const int *rows, double *b) {
    double x[N];
    int row, col;
    for (row = 0; row < N; row++) x[row] = b[rows[row]];
    for (row = 1; row < N; row++)
        for (col = 0; col < row; col++) x[row] = x[row] - a[row * N + col] * x[col];
    for (row = N - 1; row >= 0; row--) {
        for (col = row + 1; col < N; col++) x[row] = x[row] - a[row * N + col] * x[col];
        x[row] = x[row] / a[row * N + row];
    }
    for (row = 0; row < N; row++) b[row] = x[row];
}

/* Up to `attempts` step attempts of one lane. `state` holds the lane's state between launches and
 * `out` the state at every target, strided by lanes. */
FN void advance(Lane *lane, const real *times, int count, const double *leaf, int stride,
                double *state, double *out, int attempts, double *work, int ws) {
    static const real A[6][5] = A_ROWS;
    static const real C[6][5] = C_ROWS;
    static const real H[2][5] = H_ROWS;
    Lane s = *lane;
    const real stop = times[count - 1];
    double y[N], u[N], k[6][N];
#ifdef GLOBAL_WORK
    /* The stage matrix and its factors in the device's memory, an entry's lanes side by side. */
    double *base = work, *w = work + (long long)BASE * ws;
#else
    double base[BASE], w[FILLED];
#endif
#ifdef TWICE
    /* One phase done again into here, for what it costs: `TWICE` says which. */
    double again[N], again_w[BASE > FILLED ? BASE : FILLED];
#endif
    double dense[N * N];
    int rows[N];
    int i, j, stage;
    for (i = 0; i < N; i++) y[i] = state[i * stride];
    if (!s.started && s.status == RUNNING) {
#ifdef HOLLOW
        s.h = (stop - s.t) / (real)HOLLOW;
#else
        if (!starting_step(leaf, stride, &s.arm, y, stop - s.t, u, &s.h)) {
            for (i = 0; i < N; i++) y[i] = u[i];
            s.status = NO_ARM;
        }
#endif
        s.started = 1;
        s.in_step = 0;
    }
    while (s.status == RUNNING && attempts > 0) {
        double sum, norm, factor_by;
        real end;
        int order;
        if (!s.in_step) {
            if (!(s.t < stop)) { s.status = DONE; break; }
            s.accepted++;
            if (s.accepted > BUDGET) { s.status = STEP_BUDGET; break; }
            s.rejects_left = BUDGET;
#ifndef HOLLOW
            s.h = m_min(s.h, stop - s.t);
#endif
            s.in_step = 1;
        }
        attempts--;
        if (s.h < (stop - s.t) * 1e-12) { s.status = STEP_SIZE; break; }
        /* The differences, the stage matrix and its factors. `u` holds the point no arm held at. */
        for (i = 0; i < N; i++) u[i] = y[i];
        if (!rhs(leaf, stride, &s.arm, y, k[0]) || !jacobian(leaf, stride, &s.arm, u, k[0], base, ws)) {
            for (i = 0; i < N; i++) y[i] = u[i];
            s.status = NO_ARM;
            break;
        }
        add_diagonal(base, 1.0 / (0.25 * s.h), ws);
        order = factor(base, w, s.order, ws);
#if defined(TWICE) && TWICE == 2
        jacobian(leaf, stride, &s.arm, u, k[0], again_w, ws);
        if (again_w[0] == 1.2345e300) s.spare++;
#elif defined(TWICE) && TWICE == 3
        factor(base, again_w, s.order, ws);
        if (again_w[0] == 1.2345e300) s.spare++;
#endif
#ifndef HOLLOW
        if (order < 0) {
            s.exchanges++;
            spread(base, dense, ws);
            if (!factor_exchanging(dense, rows)) { s.status = SINGULAR; break; }
            for (i = 0; i < N; i++) s.rows[i] = (unsigned char)rows[i];
        } else s.order = order;
#else
        s.exchanges += order;
        order = 0;
#endif
        ROLLED for (stage = 0; stage < 6; stage++) {
            double *r = k[stage];
#ifdef FUSED
            /* The same sums, a state at a time: `u` is written once and never read back. No entry
             * of A or C left of the diagonal is zero. */
            if (stage > 0) ROLLED for (i = 0; i < N; i++) {
                double v = y[i];
                ROLLED for (j = 0; j < stage; j++) v = v + k[j][i] * A[stage][j];
                u[i] = v;
            }
#else
            for (i = 0; i < N; i++) u[i] = y[i];
            for (j = 0; j < stage; j++) {
                const double a = A[stage][j];
                if (a != 0.0) for (i = 0; i < N; i++) u[i] = u[i] + k[j][i] * a;
            }
#endif
            if (stage > 0 && !rhs(leaf, stride, &s.arm, u, r)) {
                for (i = 0; i < N; i++) y[i] = u[i];
                s.status = NO_ARM;
                break;
            }
#if defined(TWICE) && TWICE == 1
            rhs(leaf, stride, &s.arm, u, again);
            if (again[0] == 1.2345e300) s.spare++;
#endif
#ifdef FUSED
            if (stage > 0) {
                double scale[5];
                ROLLED for (j = 0; j < stage; j++) scale[j] = C[stage][j] / s.h;
                ROLLED for (i = 0; i < N; i++) {
                    double v = r[i];
                    ROLLED for (j = 0; j < stage; j++) v = v + k[j][i] * scale[j];
                    r[i] = v;
                }
            }
#else
            for (j = 0; j < stage; j++) {
                const double c = C[stage][j];
                if (c != 0.0) {
                    const double scale = c / s.h;
                    for (i = 0; i < N; i++) r[i] = r[i] + k[j][i] * scale;
                }
            }
#endif
            if (order < 0) solve_exchanged(dense, rows, r);
            else {
#if defined(TWICE) && TWICE == 4
                for (i = 0; i < N; i++) again[i] = r[i];
                solve(w, again, order, ws);
                if (again[0] == 1.2345e300) s.spare++;
#endif
                solve(w, r, order, ws);
            }
        }
        if (s.status != RUNNING) break;
        sum = 0.0;
        ROLLED for (i = 0; i < N; i++) {
            double scale, e;
            u[i] = u[i] + k[5][i];
            scale = atol_of(i) + RTOL * m_max(m_abs(y[i]), m_abs(u[i]));
            e = k[5][i] / scale;
            sum += e * e;
        }
        norm = sqrt(sum / (double)N);
#ifndef HOLLOW
        if (!m_finite(norm)) factor_by = 0.1;
        else if (norm == 0.0) factor_by = 6.0;
        else {
            factor_by = 0.9 * m_pow(norm, -0.25);
            if (factor_by < 0.1) factor_by = 0.1;
            if (factor_by > 6.0) factor_by = 6.0;
        }
        if (!(norm <= 1.0)) {
            s.rejected++;
            if (s.rejects_left == 0) { s.status = REJECTIONS; break; }
            s.rejects_left--;
            s.h *= factor_by;
            continue;
        }
#else
        if (norm == sum) s.exchanges++;
#endif
#ifdef HOLLOW
        end = s.accepted >= HOLLOW ? stop : s.t + s.h;
#else
        end = s.t + s.h;
#endif
        while (s.next < count && times[s.next] <= end) {
            double *into = out + (long long)s.next * N * stride;
            if (times[s.next] == end) {
                for (i = 0; i < N; i++) into[(long long)i * stride] = u[i];
            } else {
                const double theta = (times[s.next] - s.t) / s.h;
                for (i = 0; i < N; i++) {
                    double kappa0 = 0.0, kappa1 = 0.0, tail;
                    for (j = 0; j < 5; j++) {
                        kappa0 = kappa0 + k[j][i] * H[0][j];
                        kappa1 = kappa1 + k[j][i] * H[1][j];
                    }
                    tail = u[i] + (kappa0 + kappa1 * theta) * (1.0 - theta);
                    into[(long long)i * stride] = y[i] * (1.0 - theta) + tail * theta;
                }
            }
            s.next++;
        }
        for (i = 0; i < N; i++) y[i] = u[i];
        s.t = end;
#ifndef HOLLOW
        s.h = s.h * factor_by;
#endif
        s.in_step = 0;
        if (!(s.t < stop)) { s.status = DONE; break; }
    }
    for (i = 0; i < N; i++) state[i * stride] = y[i];
    *lane = s;
}
