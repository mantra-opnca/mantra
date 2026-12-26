/* The engine's explicit drive (`mantra-engine`'s `explicit_flat::drive`, issue #437), one lane at a
 * time, over the operations of its subject: the same decisions on the same numbers in the same
 * order. The generated text before this defines
 *
 *   N compartments, E entries of each, W = N * E, S stages, BUDGET, RTOL, SAME_AS_LAST,
 *   CONTINUOUS, EXPONENT;
 *   int rhs(leaf, stride, y, out)            the recorded right-hand side; 0 where no arm holds
 *   void stage_point(int s, h, y, k, out)    y + sum_j (h a_sj) k_j
 *   void new_state(h, y, k, out)             y + sum_j (h b_j) k_j
 *   double stage_time(int s)                 c_s, unused by a right-hand side without time
 *   double estimate(h, k, int at)            sum_j (h d_j) k_j[at]
 *   void interpolate(theta, h, y, k, out)    the continuous extension
 *   double atol_of(int i)
 *
 * A lane that ends in anything but DONE has no result here: the engine runs it and says why.
 *
 * With SCORE defined, a lane's records are scored where it reaches them (`records.h`) and no state is
 * written.
 *
 * With SWEEP defined, each accepted step is handed to `gradient_drive.h`, which walks it again and
 * keeps it; the states at the targets are then its own and none is written here.
 */
enum { RUNNING = 0, DONE = 1, NO_ARM = 2, STEP_BUDGET = 3, STEP_SIZE = 4, REJECTIONS = 5, NOT_FINITE = 6,
       NO_READ = 7, NO_TERM = 8 };
enum { SOLVE = 0, JUMP = 1, RATE = 2, LEAF = 3 };

/* A subject's operations: `kind`, the compartment, leaf or first target, the target count, the
 * amount, rate or leaf's value. `times[target]` holds the time of each. */
typedef struct { int kind; int at; int count; int pad; double value; } Op;

/* One record: its place's kind, the target or operation, the endpoint, and whether its number
 * is none (0), an observation (1) or the limit it lies below (2). */
typedef struct { int kind; int at; int endpoint; int scored; double number; } Read;

/* What a lane carries from one launch to the next. */
typedef struct {
    double t, h, proposed;
    int op, next_target, accepted, rejected, rejects_left, status;
    char started, first_stage_held, in_step, rejected_here;
} LaneState;

#ifdef SCORE
#include_records
#define SCORE_ARGUMENT , const Records *records
#else
#define SCORE_ARGUMENT
#endif

#ifdef SWEEP
typedef struct Sweep_ Sweep;
FN int sweep_operation(Sweep *l, const Op *op, int at, double *y, int *status);
FN int sweep_enter(Sweep *l, const double *y);
FN int sweep_accept(Sweep *l, const Op *op, double start, double end, const double *rates, int *next_target);
FN void sweep_leave(Sweep *l, int at, double *y);
#define SWEEP_ARGUMENT , Sweep *sweep
#else
#define SWEEP_ARGUMENT
#endif

FN double m_max(double a, double b) { return a > b ? a : (b == b ? b : a); }
FN double m_min(double a, double b) { return a < b ? a : (b == b ? b : a); }

FN double m_rms(const double *v, const double *y, const double *less) {
    double sum = 0.0;
    int i;
    for (i = 0; i < N; i++) {
        double x = less ? v[i * E] - less[i * E] : v[i * E];
        double q = x / (atol_of(i) + RTOL * m_abs(y[i * E]));
        sum += q * q;
    }
    return sqrt(sum / (double)N);
}

FN int m_rates(const double *rates, double *out) {
    int i, e;
    for (i = 0; i < N; i++)
        if (rates[i] != 0.0) {
            out[i * E] += rates[i];
            for (e = 1; e < E; e++) out[i * E + e] += 0.0;
        }
    return 1;
}
FN int slope(const double *leaf, int stride, const double *rates, const double *y, double *out) {
    return rhs(leaf, stride, y, out) && m_rates(rates, out);
}

/* `rodas4::starting_step_of_order`; `k0` is the derivative at the start. 0 where no arm holds. */
FN int starting_step(const double *leaf, int stride, const double *rates, const double *y, const double *k0,
                     double *y1, double *f1, double span, double *h) {
    double d0 = m_rms(y, y, 0), d1 = m_rms(k0, y, 0), h0, d2, largest, h1;
    int i;
    h0 = d0 < 1e-5 || d1 < 1e-5 || !m_finite(d1) ? 1e-6 : 0.01 * d0 / d1;
    h0 = m_min(h0, span);
    for (i = 0; i < W; i++) y1[i] = y[i] + k0[i] * h0;
    if (!slope(leaf, stride, rates, y1, f1)) return 0;
    d2 = m_rms(f1, y, k0) / h0;
    largest = m_finite(d2) ? m_max(d1, d2) : m_double(0x7ff0000000000000ULL);
    if (largest <= 1e-15) h1 = m_max(h0 * 1e-3, 1e-6);
    else if (m_finite(largest)) h1 = m_pow(0.01 / largest, EXPONENT);
    else h1 = h0;
    *h = m_min(m_min(100.0 * h0, h1), span);
    return 1;
}

/* Up to `attempts` step attempts of one lane. `saved` holds the lane's state, first stage and
 * inflow rates between launches (2 W + N numbers), `out` the state at every target; all strided by
 * lanes. */
FN void advance(LaneState *lane, const Op *ops, int op_count, const double *times, double *leaf,
                int stride, double *saved, double *out, int attempts SCORE_ARGUMENT SWEEP_ARGUMENT) {
    LaneState s = *lane;
    double y[W], point[W], k[S][W], rates[N];
    int i, stage;
    for (i = 0; i < W; i++) { y[i] = saved[i * stride]; k[0][i] = saved[(W + i) * stride]; }
    for (i = 0; i < N; i++) rates[i] = saved[(2 * W + i) * stride];
    while (s.status == RUNNING) {
        Op op;
        double stop, landing, min_h, norm, factor, sum, next, end;
#ifdef SCORE
        if (!s.started) {
            s.status = score_reads(records, BEFORE, s.op, y);
            if (s.status != RUNNING) break;
        }
#endif
        if (s.op == op_count) { s.status = DONE; break; }
        op = ops[s.op];
#ifdef SWEEP
        if (sweep_operation(sweep, &op, s.op, y, &s.status)) { s.op++; continue; }
#endif
        if (op.kind == JUMP) {
            y[op.at * E] += op.value;
            for (i = 1; i < E; i++) y[op.at * E + i] += 0.0;
            s.op++;
            continue;
        }
        if (op.kind == RATE) { rates[op.at] = op.value; s.op++; continue; }
        if (op.kind == LEAF) { leaf[op.at * stride] = op.value; s.op++; continue; }
        stop = times[op.at + op.count - 1];
        if (!s.started) {
            for (i = 0; i < N; i++) if (!m_finite(y[i * E])) s.status = NOT_FINITE;
#ifdef SWEEP
            if (s.status == RUNNING) s.status = sweep_enter(sweep, y);
#endif
            if (s.status != RUNNING) break;
            if (!slope(leaf, stride, rates, y, k[0])) { s.status = NO_ARM; break; }
            if (!starting_step(leaf, stride, rates, y, k[0], point, k[1], stop - s.t, &s.h)) {
                for (i = 0; i < W; i++) y[i] = point[i];
                s.status = NO_ARM;
                break;
            }
            s.started = 1;
            s.first_stage_held = 1;
            s.in_step = 0;
            s.next_target = 0;
            s.accepted = 0;
            attempts--;
        }
        if (attempts <= 0) break;
        attempts--;
        if (!s.in_step) {
            s.accepted++;
            if (s.accepted > BUDGET) { s.status = STEP_BUDGET; break; }
            if (!s.first_stage_held) {
                if (!slope(leaf, stride, rates, y, k[0])) { s.status = NO_ARM; break; }
                s.first_stage_held = 1;
            }
        }
        min_h = (stop - s.t) * 1e-12;
        landing = CONTINUOUS ? stop : times[op.at + s.next_target];
        if (!s.in_step) {
            s.rejects_left = BUDGET;
            s.rejected_here = 0;
            s.proposed = s.h;
            s.h = m_min(s.h, landing - s.t);
            s.in_step = 1;
        }
        if (s.h < min_h) { s.status = STEP_SIZE; break; }
        for (stage = 1; stage < S; stage++) {
            stage_point(stage, s.h, y, k, point);
            if (!slope(leaf, stride, rates, point, k[stage])) {
                for (i = 0; i < W; i++) y[i] = point[i];
                s.status = NO_ARM;
                break;
            }
        }
        if (s.status != RUNNING) break;
        if (!SAME_AS_LAST) new_state(s.h, y, k, point);
        sum = 0.0;
        for (i = 0; i < N; i++) {
            double scale = atol_of(i) + RTOL * m_max(m_abs(y[i * E]), m_abs(point[i * E]));
            double e = estimate(s.h, k, i * E) / scale;
            sum += e * e;
        }
        norm = sqrt(sum / (double)N);
        if (!m_finite(norm)) factor = 0.2;
        else if (norm == 0.0) factor = 10.0;
        else {
            factor = 0.9 * m_pow(norm, -EXPONENT);
            if (factor < 0.2) factor = 0.2;
            if (factor > 10.0) factor = 10.0;
        }
        if (!(norm <= 1.0)) {
            s.rejected++;
            s.rejected_here = 1;
            if (s.rejects_left == 0) { s.status = REJECTIONS; break; }
            s.rejects_left--;
            s.h *= factor;
            continue;
        }
        if (s.rejected_here) factor = m_min(factor, 1.0);
        next = !CONTINUOUS && !s.rejected_here && s.h < s.proposed ? m_max(s.h * factor, s.proposed) : s.h * factor;
        end = s.h == landing - s.t ? landing : s.t + s.h;
#ifdef SWEEP
        s.status = sweep_accept(sweep, &op, s.t, end, rates, &s.next_target);
        if (s.status != RUNNING) break;
#else
        while (s.next_target < op.count && times[op.at + s.next_target] <= end) {
            double target = times[op.at + s.next_target];
#ifdef SCORE
            double inside[W];
            const double *reached = point;
            if (CONTINUOUS && target != end) {
                interpolate((target - s.t) / s.h, s.h, y, k, inside);
                reached = inside;
            }
            s.status = score_reads(records, TARGET, op.at + s.next_target, reached);
            if (s.status != RUNNING) {
                for (i = 0; i < W; i++) y[i] = reached[i];
                break;
            }
#else
            double *into = out + (long long)(op.at + s.next_target) * W * stride;
            if (CONTINUOUS && target != end) {
                double inside[W];
                interpolate((target - s.t) / s.h, s.h, y, k, inside);
                for (i = 0; i < W; i++) into[(long long)i * stride] = inside[i];
            } else {
                for (i = 0; i < W; i++) into[(long long)i * stride] = point[i];
            }
#endif
            s.next_target++;
        }
        if (s.status != RUNNING) break;
#endif
        for (i = 0; i < W; i++) {
            y[i] = point[i];
            if (SAME_AS_LAST) k[0][i] = k[S - 1][i];
        }
        if (!SAME_AS_LAST) s.first_stage_held = 0;
        s.t = end;
        s.h = next;
        s.in_step = 0;
        if (!(s.t < stop)) {
#ifdef SWEEP
            sweep_leave(sweep, s.op, y);
#endif
            s.op++;
            s.started = 0;
        }
    }
    for (i = 0; i < W; i++) { saved[i * stride] = y[i]; saved[(W + i) * stride] = k[0][i]; }
    for (i = 0; i < N; i++) saved[(2 * W + i) * stride] = rates[i];
    *lane = s;
}

#ifndef SWEEP
/* The arrays of a launch: `solve_lane` is one lane's part of it. `ranges` holds a schedule's first
 * operation, operation count and first time. */
#ifndef SCORE
FN void solve_lane(int lane, LaneState *states, const Op *ops, const int *ranges, const double *times,
                   const int *schedule, double *leaf, double *saved, double *out, int stride,
                   int attempts) {
    const int *range = ranges + 3 * schedule[lane];
    advance(states + lane, ops + range[0], range[1], times + range[2], leaf + lane, stride, saved + lane,
            out + lane, attempts);
}
#else
/* The same with the lanes' records: `read_ranges` holds a table's first record and record count. */
FN void score_lane(int lane, LaneState *states, const Op *ops, const int *ranges, const double *times,
                   const int *schedule, double *leaf, double *saved, const Read *reads,
                   const int *read_ranges, const int *table, const double *read_leaf,
                   const double *scales, double *sums, int *next, int stride, int attempts) {
    const int *range = ranges + 3 * schedule[lane], *of = read_ranges + 2 * table[lane];
    Records records;
    records.reads = reads + of[0];
    records.count = of[1];
    records.stride = stride;
    records.leaf = read_leaf + lane;
    records.scales = scales + lane;
    records.sum = sums + lane;
    records.next = next + lane;
    advance(states + lane, ops + range[0], range[1], times + range[2], leaf + lane, stride, saved + lane,
            0, attempts, &records);
}
#endif
#endif
