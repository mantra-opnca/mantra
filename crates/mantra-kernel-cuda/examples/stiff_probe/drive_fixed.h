/* A research variant of `drive.h`'s drive, another numerical method: `RODAS4`'s formulas and step
 * control with the stage matrix eliminated in one fixed order without pivoting, in place. `num` is
 * the number the matrix, the right-hand sides and the increments are held in; where that is
 * `float` the state, the slopes, the error norm and the step control stay `double`. A lane whose
 * pivot `factor` refuses, too many digits being lost, ends in SINGULAR, for the engine to solve. */
FN void advance(Lane *lane, const real *times, int count, const double *leaf, int stride,
                double *state, double *out, int attempts, double *work, int ws) {
    static const real A[6][5] = A_ROWS;
    static const real C[6][5] = C_ROWS;
    static const real H[2][5] = H_ROWS;
    Lane s = *lane;
    const real stop = times[count - 1];
    double y[N], u[N], f[N];
    num k[6][N], w[FILLED];
    int i, j, stage;
    for (i = 0; i < N; i++) y[i] = state[i * stride];
    if (!s.started && s.status == RUNNING) {
        if (!starting_step(leaf, stride, &s.arm, y, stop - s.t, u, &s.h)) {
            for (i = 0; i < N; i++) y[i] = u[i];
            s.status = NO_ARM;
        }
        s.started = 1;
        s.in_step = 0;
    }
    while (s.status == RUNNING && attempts > 0) {
        double sum, norm, factor_by;
        real end;
        if (!s.in_step) {
            if (!(s.t < stop)) { s.status = DONE; break; }
            s.accepted++;
            if (s.accepted > BUDGET) { s.status = STEP_BUDGET; break; }
            s.rejects_left = BUDGET;
            s.h = m_min(s.h, stop - s.t);
            s.in_step = 1;
        }
        attempts--;
        if (s.h < (stop - s.t) * 1e-12) { s.status = STEP_SIZE; break; }
        for (i = 0; i < N; i++) u[i] = y[i];
        if (!rhs(leaf, stride, &s.arm, y, f) || !jacobian(leaf, stride, &s.arm, u, f, w)) {
            for (i = 0; i < N; i++) y[i] = u[i];
            s.status = NO_ARM;
            break;
        }
        if (!factor(w, 1.0 / (0.25 * s.h))) { s.status = SINGULAR; break; }
        for (stage = 0; stage < 6; stage++) {
            num *r = k[stage];
            if (stage > 0) {
                for (i = 0; i < N; i++) {
                    double v = y[i];
                    for (j = 0; j < stage; j++) v = v + (double)k[j][i] * A[stage][j];
                    u[i] = v;
                }
                if (!rhs(leaf, stride, &s.arm, u, f)) {
                    for (i = 0; i < N; i++) y[i] = u[i];
                    s.status = NO_ARM;
                    break;
                }
            }
            for (i = 0; i < N; i++) {
                double v = f[i];
                for (j = 0; j < stage; j++) v = v + (double)k[j][i] * (C[stage][j] / s.h);
                r[i] = (num)v;
            }
            solve(w, r);
        }
        if (s.status != RUNNING) break;
        sum = 0.0;
        for (i = 0; i < N; i++) {
            double scale, e;
            u[i] = u[i] + (double)k[5][i];
            scale = atol_of(i) + RTOL * m_max(m_abs(y[i]), m_abs(u[i]));
            e = (double)k[5][i] / scale;
            sum += e * e;
        }
        norm = sqrt(sum / (double)N);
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
        end = s.t + s.h;
        while (s.next < count && times[s.next] <= end) {
            double *into = out + (long long)s.next * N * stride;
            const double theta = times[s.next] == end ? 1.0 : (times[s.next] - s.t) / s.h;
            for (i = 0; i < N; i++) {
                double kappa0 = 0.0, kappa1 = 0.0, tail;
                for (j = 0; j < 5; j++) {
                    kappa0 = kappa0 + (double)k[j][i] * H[0][j];
                    kappa1 = kappa1 + (double)k[j][i] * H[1][j];
                }
                tail = u[i] + (kappa0 + kappa1 * theta) * (1.0 - theta);
                into[(long long)i * stride] = theta == 1.0 ? u[i] : y[i] * (1.0 - theta) + tail * theta;
            }
            s.next++;
        }
        for (i = 0; i < N; i++) y[i] = u[i];
        s.t = end;
        s.h = s.h * factor_by;
        s.in_step = 0;
        if (!(s.t < stop)) { s.status = DONE; break; }
    }
    for (i = 0; i < N; i++) state[i * stride] = y[i];
    *lane = s;
}
