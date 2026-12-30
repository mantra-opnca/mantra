/* Prototype (issue #480): the contracted adjoint of `mantra-engine`'s `contracted_adjoint.rs`, one
 * lane at a time. Forward, `advance` (`ode_drive.h`) chooses the accepted steps on the values and each
 * is walked again on the random effects' jets (Eta); back, a step's stages are walked once more on
 * those jets, contracted with the lane's directions, and swept in the contracted jets (Jet).
 * The host scores the records between the halves. The generated text before this defines what
 * `gradient_drive.h` names, `eta_` before the forms over Eta, and
 *
 *   EFFECT_LEAVES     the random leaves
 *   KEEP_STAGES       1 where a step's stages are kept beside its state, 0 where they are walked again
 */
enum { RESET = 4, READ = 5 };
/* CLOSE: the lane stands at a reset whose amounts' transpose is the host's. */
enum { KEPT_FULL = 9, WALK = 10, CLOSE = 11 };
/* `gradient_drive.h`'s. */
typedef struct { double before; int place; int start; } Back;
typedef struct {
    int kept, run;
    int op, step, target;
    char entered, handed, turned, pad;
} SweepState;

/* The parts of a lane's row in the pool, in the order `effects.rs` lays them out. */
enum { P_LEAF, P_SAVED, P_STATE, P_RANDOM_ETA, P_RESTORED,
       P_GIVEN, P_SCORED, P_RANDOM, P_DIRECTIONS, P_SQUARE, P_HANDED, P_BAR, P_TOTAL,
       P_PREDICTION, P_LAST, P_HELD_ETA, P_HELD, P_BACK, P_REACHED, P_REPLACED, P_KEPT, PARTS };

struct Sweep_ {
    const Back *backs;
    const double *times;
    const int *reads;
    double *pool;
    const int *parts;
    int *steps;
    long long stride;
    int capacity;
    double d[Q * Q], square[Q * Q];
    SweepState g;
};
#define PART(l, part) ((l)->pool + (long long)(l)->parts[part] * (l)->stride)
/* A step's numbers: its state, its start and end, and its stages where they are kept. */
#define KEPT (N * ETA_C + 2 + KEEP_STAGES * S * N * ETA_C)

FN void eta_loads(const double *at, long long stride, int count, Eta *out) {
    int i;
    for (i = 0; i < count; i++) out[i] = eta_load(at, stride, i);
}
FN void eta_stores(double *at, long long stride, int count, const Eta *from) {
    int i;
    for (i = 0; i < count; i++) eta_store(at, stride, i, from[i]);
}
FN void jets_load(const double *at, long long stride, int count, Jet *out) {
    int i;
    for (i = 0; i < count; i++) out[i] = jet_load(at, stride, i);
}
FN void jets_store(double *at, long long stride, int count, const Jet *from) {
    int i;
    for (i = 0; i < count; i++) jet_store(at, stride, i, from[i]);
}
FN int jets_zero(const Jet *a) {
    int i;
    for (i = 0; i < N; i++) if (!jet_is_zero(a[i])) return 0;
    return 1;
}
FN Jet contracted(const Sweep *l, Eta x) {
    Jet out = jet_of(x.v[0]);
    int a, b, j, at = 1 + Q;
    for (a = 0; a < Q; a++)
        for (j = 0; j < Q; j++) out.v[2 + j] += x.v[1 + a] * l->d[a * Q + j];
    for (a = 0; a < Q; a++)
        for (b = a; b < Q; b++) out.v[1] += l->square[a * Q + b] * (a == b ? 1.0 : 2.0) * x.v[at++];
    return out;
}

FN int eta_walk(const Sweep *l, const double *rates, const Eta *point, Eta *out) {
    Eta in[DYN_STATES + 1], s[DYN_JETS + 1];
    double d[DYN_NUMBERS + 1];
    int i;
    for (i = 0; i < DYN_STATES; i++) in[i] = point[order_of(i)];
    if (!eta_dyn_stage(PART(l, P_HELD_ETA), (int)l->stride, in, s, d, out)) return 0;
    for (i = 0; i < N; i++) out[i] = eta_add(out[i], eta_of(rates[i]));
    return 1;
}
FN void eta_by(const double *w, double h, const Eta *y, Eta k[S][N], Eta *out) {
    int i, j;
    for (i = 0; i < N; i++) out[i] = y[i];
    for (j = 0; j < S; j++)
        if (w[j] != 0.0) {
            const double f = h * w[j];
            for (i = 0; i < N; i++) out[i] = eta_plus(out[i], f, k[j][i]);
        }
}
FN void sweep_pull_by(const double *w, double h, const Jet *bar, Jet *y, Jet k[S][N]) {
    int i, j;
    for (i = 0; i < N; i++) y[i] = jet_add(y[i], bar[i]);
    for (j = 0; j < S; j++)
        if (w[j] != 0.0) {
            const double f = h * w[j];
            for (i = 0; i < N; i++) k[j][i] = jet_plus(k[j][i], f, bar[i]);
        }
}
FN int sweep_reached(Sweep *l, int target, const Eta *state) {
    Eta prediction;
    if (l->reads[target] < 0) return 1;
    eta_stores(PART(l, P_REACHED) + (long long)target * N * ETA_C * l->stride, l->stride, N, state);
    if (!eta_read_out(l->reads[target], PART(l, P_LEAF), (int)l->stride, PART(l, P_RANDOM_ETA), state, &prediction)) return 0;
    eta_store(PART(l, P_PREDICTION), l->stride, target, prediction);
    return 1;
}

/* `advance`'s hooks. */
FN int sweep_operation(Sweep *l, const Op *op, int at, double *y, int *status) {
    int i;
    double *states = PART(l, P_STATE);
    if (op->kind == LEAF) {
        PART(l, P_REPLACED)[(long long)l->backs[at].place * l->stride] = PART(l, P_LEAF)[(long long)op->at * l->stride];
        return 0;
    }
    if (op->kind == JUMP) {
        const Eta z = eta_plus(eta_load(states, l->stride, op->at), 1.0, eta_of(op->value));
        eta_store(states, l->stride, op->at, z);
        y[op->at] = z.v[0];
        return 1;
    }
    if (op->kind == RESET) {
        /* The amounts follow the compartments' own at the start. */
        const Eta z = eta_load(PART(l, P_RESTORED), l->stride, l->backs[at].place - N);
        eta_store(states, l->stride, op->at, z);
        y[op->at] = z.v[0];
        return 1;
    }
    if (op->kind == READ) {
        Eta state[N];
        eta_loads(states, l->stride, N, state);
        for (i = 0; i < op->count; i++)
            if (!sweep_reached(l, op->at + i, state)) *status = WALK;
        return 1;
    }
    return 0;
}
FN int sweep_enter(Sweep *l, const double *y) {
    (void)y;
    l->g.run = l->g.kept;
    return eta_dyn_begin(PART(l, P_LEAF), (int)l->stride, PART(l, P_RANDOM_ETA), (int)l->stride,
                         PART(l, P_HELD_ETA), (int)l->stride) ? RUNNING : WALK;
}
FN int sweep_accept(Sweep *l, const Op *op, double start, double end, const double *rates, int *next_target) {
    Eta z[N], k[S][N], point[N];
    const double h = end - start;
    double *kept = PART(l, P_KEPT) + (long long)l->g.kept * KEPT * l->stride;
    int stage = 0;
    if (l->g.kept == l->capacity) return KEPT_FULL;
    eta_loads(PART(l, P_STATE), l->stride, N, z);
    eta_stores(kept, l->stride, N, z);
    kept[(long long)(N * ETA_C) * l->stride] = start;
    kept[(long long)(N * ETA_C + 1) * l->stride] = end;
    if (SAME_AS_LAST && l->g.kept > l->g.run) { eta_loads(PART(l, P_LAST), l->stride, N, k[0]); stage = 1; }
    for (; stage < S; stage++) {
        eta_point(stage, h, z, k, point);
        if (!eta_walk(l, rates, point, k[stage])) return WALK;
    }
    if (KEEP_STAGES)
        for (stage = 0; stage < S; stage++)
            eta_stores(kept + (long long)(N * ETA_C + 2 + stage * N * ETA_C) * l->stride, l->stride, N, k[stage]);
    eta_point(S, h, z, k, point);
    while (*next_target < op->count && l->times[op->at + *next_target] <= end) {
        const int target = op->at + *next_target;
        if (CONTINUOUS && l->times[target] != end) {
            double w[S];
            Eta inside[N];
            sweep_weights((l->times[target] - start) / h, w);
            eta_by(w, h, z, k, inside);
            if (!sweep_reached(l, target, inside)) return WALK;
        } else if (!sweep_reached(l, target, point)) return WALK;
        ++*next_target;
    }
    eta_stores(PART(l, P_STATE), l->stride, N, point);
    eta_stores(PART(l, P_LAST), l->stride, N, k[S - 1]);
    l->g.kept++;
    return RUNNING;
}
FN void sweep_leave(Sweep *l, int at, double *y) {
    int i;
    for (i = 0; i < N; i++) y[i] = PART(l, P_STATE)[(long long)i * ETA_C * l->stride];
    l->steps[(long long)l->backs[at].place * l->stride] = l->g.kept - l->g.run;
}

/* The records of targets `first .. first + count` in turn: what reaches the leaves is added, and the
 * state's cotangent takes the state's place. */
FN int sweep_records(Sweep *l, int first, int count) {
    int t, i;
    for (t = first; t < first + count; t++) {
        Eta reached[N];
        Jet state[N], bar[N];
        double *place = PART(l, P_REACHED) + (long long)t * N * ETA_C * l->stride;
        if (l->reads[t] < 0 || PART(l, P_SCORED)[(long long)t * l->stride] == 0.0) continue;
        eta_loads(place, l->stride, N, reached);
        for (i = 0; i < N; i++) { state[i] = contracted(l, reached[i]); bar[i] = jet_of(0.0); }
        if (!read_back(l->reads[t], PART(l, P_LEAF), (int)l->stride, PART(l, P_RANDOM), state,
                       jet_load(PART(l, P_GIVEN), l->stride, t), PART(l, P_TOTAL), bar)) return 0;
        jets_store(place, l->stride, N, bar);
    }
    return 1;
}
FN int sweep_given(const Sweep *l, int target, Jet *given) {
    if (l->reads[target] < 0 || PART(l, P_SCORED)[(long long)target * l->stride] == 0.0) return 0;
    jets_load(PART(l, P_REACHED) + (long long)target * N * ETA_C * l->stride, l->stride, N, given);
    return 1;
}

/* One accepted step back: `bar` is its end's cotangent before it and its start's after. */
FN int sweep_step(Sweep *l, const Op *op, const double *rates, int index, Jet *bar, Jet *handed) {
    Jet z[N], k[S][N], y[N], stages[S][N], point[N], given[N];
    const double *kept = PART(l, P_KEPT) + (long long)(l->g.run + index) * KEPT * l->stride;
    const double start = kept[(long long)(N * ETA_C) * l->stride], end = kept[(long long)(N * ETA_C + 1) * l->stride];
    const double h = end - start;
    int i, stage;
    {
        /* No stage reads the last one. */
        Eta held[N], walked[S][N], at[N];
        eta_loads(kept, l->stride, N, held);
        for (stage = 0; stage < S - 1; stage++) {
            if (KEEP_STAGES)
                eta_loads(kept + (long long)(N * ETA_C + 2 + stage * N * ETA_C) * l->stride, l->stride, N, walked[stage]);
            else {
                eta_point(stage, h, held, walked, at);
                if (!eta_walk(l, rates, at, walked[stage])) return 0;
            }
            for (i = 0; i < N; i++) k[stage][i] = contracted(l, walked[stage][i]);
        }
        for (i = 0; i < N; i++) z[i] = contracted(l, held[i]);
    }
    for (i = 0; i < N; i++) {
        y[i] = jet_of(0.0);
        for (stage = 0; stage < S; stage++) stages[stage][i] = jet_of(0.0);
        if (l->g.handed) stages[S - 1][i] = handed[i];
    }
    l->g.handed = 0;
    while (l->g.target > 0 && l->times[op->at + l->g.target - 1] > start) {
        const int target = op->at + --l->g.target;
        if (!sweep_given(l, target, given)) continue;
        if (CONTINUOUS && l->times[target] != end) {
            double w[S];
            sweep_weights((l->times[target] - start) / h, w);
            sweep_pull_by(w, h, given, y, stages);
        } else for (i = 0; i < N; i++) bar[i] = jet_add(bar[i], given[i]);
    }
    sweep_pull(S, h, bar, y, stages);
    for (stage = S - 1; stage >= 0; stage--) {
        Jet in[DYN_STATES + 1], s[DYN_JETS + 1], t[DYN_JETS + 1], out[N];
        double d[DYN_NUMBERS + 1];
        if (stage == 0 && SAME_AS_LAST && index > 0) {
            for (i = 0; i < N; i++) handed[i] = stages[0][i];
            l->g.handed = 1;
            continue;
        }
        if (jets_zero(stages[stage])) continue;
        sweep_point(stage, h, z, k, point);
        for (i = 0; i < DYN_STATES; i++) in[i] = point[order_of(i)];
        if (!dyn_stage(PART(l, P_HELD), (int)l->stride, in, s, d, out)) return 0;
        for (i = 0; i < DYN_STATES; i++) in[i] = jet_of(0.0);
        dyn_pull(PART(l, P_HELD), (int)l->stride, s, d, stages[stage], t, PART(l, P_BACK), (int)l->stride, in);
        for (i = 0; i < N; i++) point[i] = jet_of(0.0);
        for (i = 0; i < DYN_STATES; i++) point[order_of(i)] = jet_add(point[order_of(i)], in[i]);
        sweep_pull(stage, h, point, y, stages);
    }
    for (i = 0; i < N; i++) bar[i] = y[i];
    return 1;
}

/* Up to `attempts` steps of one lane's sweep back; `rate` holds its rates as `advance` left them. */
FN void sweep_back(LaneState *lane, Sweep *l, const Op *ops, double *rate, int attempts) {
    Jet bar[N], handed[N];
    double rates[N];
    int i;
    for (i = 0; i < N; i++) rates[i] = rate[(long long)i * l->stride];
    for (i = 0; i < Q * Q; i++) {
        l->d[i] = PART(l, P_DIRECTIONS)[(long long)i * l->stride];
        l->square[i] = PART(l, P_SQUARE)[(long long)i * l->stride];
    }
    jets_load(PART(l, P_BAR), l->stride, N, bar);
    jets_load(PART(l, P_HANDED), l->stride, N, handed);
    while (lane->status == RUNNING && attempts > 0) {
        const Op *op = ops + l->g.op - 1;
        const Back *b = l->backs + l->g.op - 1;
        if (l->g.op == 0) { lane->status = DONE; break; }
        if (op->kind == SOLVE) {
            if (!l->g.entered) {
                if (!sweep_records(l, op->at - b->start, b->start + op->count)
                    || !dyn_begin(PART(l, P_LEAF), (int)l->stride, PART(l, P_RANDOM), (int)l->stride, PART(l, P_HELD), (int)l->stride)
                    || (!KEEP_STAGES && !eta_dyn_begin(PART(l, P_LEAF), (int)l->stride, PART(l, P_RANDOM_ETA), (int)l->stride,
                                                       PART(l, P_HELD_ETA), (int)l->stride))) {
                    lane->status = WALK;
                    break;
                }
                for (i = 0; i < DYN_HELD * JET_C; i++) PART(l, P_BACK)[(long long)i * l->stride] = 0.0;
                l->g.step = l->steps[(long long)b->place * l->stride];
                l->g.run -= l->g.step;
                l->g.target = op->count;
                l->g.entered = 1;
                l->g.handed = 0;
            }
            if (l->g.step > 0) {
                attempts--;
                if (!sweep_step(l, op, rates, --l->g.step, bar, handed)) { lane->status = WALK; break; }
                continue;
            }
            dyn_end(PART(l, P_HELD), (int)l->stride, PART(l, P_BACK), (int)l->stride, PART(l, P_TOTAL), (int)l->stride,
                    PART(l, P_TOTAL) + (long long)FIXED * JET_C * l->stride, (int)l->stride);
            l->g.entered = 0;
        } else if (op->kind == READ) {
            if (!b->start && !sweep_records(l, op->at, op->count)) { lane->status = WALK; break; }
            for (i = 0; i < op->count; i++) {
                Jet given[N];
                int c;
                if (sweep_given(l, op->at + i, given))
                    for (c = 0; c < N; c++) bar[c] = jet_add(bar[c], given[c]);
            }
        } else if (op->kind == RESET) {
            /* Outside a solve `step` counts the resets the host has closed, where it closes any
             * (the number after the parts' places). */
            if (l->g.step > 0) l->g.step--;
            else if (l->parts[PARTS + 1]) { lane->status = CLOSE; break; }
            bar[op->at] = jet_of(0.0);
        } else if (op->kind == LEAF) {
            PART(l, P_LEAF)[(long long)op->at * l->stride] = PART(l, P_REPLACED)[(long long)b->place * l->stride];
        } else if (op->kind == RATE) rates[op->at] = b->before;
        l->g.op--;
    }
    for (i = 0; i < N; i++) rate[(long long)i * l->stride] = rates[i];
    jets_store(PART(l, P_BAR), l->stride, N, bar);
    jets_store(PART(l, P_HANDED), l->stride, N, handed);
}

/* One lane's part of a launch: up to `attempts` steps forward, or back. */
FN void effects_lane(int lane, const Op *ops, const Back *backs, const int *ranges, const double *times,
                     const int *reads, const int *schedule, LaneState *states, SweepState *sweeps,
                     int *steps, double *pool, const int *parts, int lanes, int capacity, int back,
                     int attempts) {
    const int *range = ranges + 4 * schedule[lane];
    Sweep l;
    double *saved;
    l.backs = backs + range[0];
    l.times = times + range[2];
    l.reads = reads + range[2];
    l.pool = pool + lane;
    l.parts = parts;
    l.steps = steps + lane;
    l.stride = lanes;
    l.capacity = capacity;
    l.g = sweeps[lane];
    saved = PART(&l, P_SAVED);
    if (back) sweep_back(states + lane, &l, ops + range[0], saved + (long long)2 * N * l.stride, attempts);
    else advance(states + lane, ops + range[0], range[1], l.times, PART(&l, P_LEAF), lanes, saved, 0, attempts, &l);
    sweeps[lane] = l.g;
}
