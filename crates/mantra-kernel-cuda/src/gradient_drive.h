/* The checkpointed adjoint on an explicit pair (`mantra-engine`'s `contracted_adjoint.rs`, issues
 * #455, #484), one lane at a time. `advance` (`ode_drive.h`) chooses the accepted steps on the
 * values; each is walked again in the sweep's own arithmetic, and only the state it starts from is
 * kept. The sweep goes back over the steps, walking each once more. The same operations on the same
 * numbers in the same order as the engine's, with its tests for a zero cotangent at its places.
 * The generated text before this defines, beside what `ode_drive.h` names (E is one),
 *
 *   ENDPOINTS, FIXED of the lane's leaves are fixed effects and covariates, the rest random;
 *   DYN_STATES, DYN_JETS, DYN_NUMBERS                 the room of a stage of the right-hand side
 *   int dyn_begin, dyn_stage; void dyn_pull, dyn_end  its walk and transpose (`sweep.rs`)
 *   int order_of(int i)                               the compartment its state leaf i is
 *   int read_out(endpoint, leaf, stride, state, Jet *prediction)
 *   int read_back(endpoint, leaf, stride, state, given, total, bar)
 *   void sweep_point(s, h, y, k, out)                 the state a stage is at; S for the new state
 *   void sweep_pull(s, h, bar, y, k)                  its transpose
 *   void sweep_weights(theta, w)                      the continuous extension's weights
 *   Jet jet_plus(a, f, b)                             a + b f
 *   RESIDUAL parameters; int parameter_of(endpoint, scale)   the one a scale is, or -1
 *   int term(endpoint, below, number, prediction, scales, out)
 *                    the likelihood, its slopes in the prediction and two scales, 1 where undefined
 */
enum { RESET = 4, READ = 5 };
/* Beside `ode_drive.h`'s; a record with no term ends its lane as NO_TERM there. */
enum { KEPT_FULL = 9, WALK = 10 };

/* What the sweep reads of an operation beside its `Op`: the rate a RATE replaces; the place of a
 * LEAF's old value, of a RESET's amount or of a SOLVE's steps; the targets at a SOLVE's start, or
 * for a READ whether the SOLVE after it pulls them. A SOLVE's or READ's targets are its `Op`'s. */
typedef struct { double before; int place; int start; } Back;

typedef struct {
    /* Steps kept, and where the run being solved began among them. */
    int kept, run;
    /* The sweep back: the operations left, the steps and targets left of the run it is in. */
    int op, step, target;
    char entered, handed, turned, pad;
} SweepState;

/* One lane's arrays, strided by the lanes of the launch. */
struct Sweep_ {
    const Back *backs;
    const double *times;
    const int *reads;
    double *leaf, *kept, *held, *back, *reached, *prediction, *total, *closed, *replaced;
    const double *amounts;
    double *given, *scored;
    /* Where the lane scores its own records (`laws`): their table, each at its target, the scales,
     * the slopes in them by target, and the likelihood's sum with that of each residual parameter
     * after it. */
    const Read *record;
    const double *scales;
    double *partial, *sums;
    int records, laws;
    int *steps;
    double *z, *last;
    int capacity, stride;
    SweepState g;
};

FN void jets_load(const double *at, long long stride, long long first, int count, Jet *out) {
    int i;
    for (i = 0; i < count; i++) out[i] = jet_load(at, stride, first + i);
}
FN void jets_store(double *at, long long stride, long long first, int count, const Jet *from) {
    int i;
    for (i = 0; i < count; i++) jet_store(at, stride, first + i, from[i]);
}
FN int jets_zero(const Jet *a) {
    int i;
    for (i = 0; i < N; i++) if (!jet_is_zero(a[i])) return 0;
    return 1;
}
/* A step's numbers: its state, then its start and end. */
#define KEPT (N * JET_C + 2)

FN int sweep_walk(const Sweep *l, const double *rates, const Jet *point, Jet *s, double *d, Jet *out) {
    Jet in[DYN_STATES + 1];
    int i;
    for (i = 0; i < DYN_STATES; i++) in[i] = point[order_of(i)];
    if (!dyn_stage(l->held, l->stride, in, s, d, out)) return 0;
    for (i = 0; i < N; i++) out[i] = jet_add(out[i], jet_of(rates[i]));
    return 1;
}
FN void sweep_by(const double *w, double h, const Jet *y, Jet k[S][N], Jet *out) {
    int i, j;
    for (i = 0; i < N; i++) out[i] = y[i];
    for (j = 0; j < S; j++)
        if (w[j] != 0.0) {
            const double f = h * w[j];
            for (i = 0; i < N; i++) out[i] = jet_plus(out[i], f, k[j][i]);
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
FN int sweep_reached(Sweep *l, int target, const Jet *state) {
    Jet prediction;
    if (l->reads[target] < 0) return 1;
    jets_store(l->reached, l->stride, (long long)target * N, N, state);
    if (!read_out(l->reads[target], l->leaf, l->stride, state, &prediction)) return 0;
    jet_store(l->prediction, l->stride, target, prediction);
    return 1;
}

/* `advance`'s hooks. An operation before it is taken: 1 where it was the sweep's own. */
FN int sweep_operation(Sweep *l, const Op *op, int at, double *y, int *status) {
    int i;
    if (op->kind == LEAF) {
        l->replaced[(long long)l->backs[at].place * l->stride] = l->leaf[(long long)op->at * l->stride];
        return 0;
    }
    if (op->kind == RESET) {
        y[op->at] = l->amounts[(long long)l->backs[at].place * l->stride];
        return 1;
    }
    if (op->kind == READ) {
        Jet state[N];
        for (i = 0; i < N; i++) state[i] = jet_of(y[i]);
        for (i = 0; i < op->count; i++)
            if (!sweep_reached(l, op->at + i, state)) *status = WALK;
        return 1;
    }
    return 0;
}
FN int sweep_enter(Sweep *l, const double *y) {
    int i;
    for (i = 0; i < N; i++) jet_store(l->z, l->stride, i, jet_of(y[i]));
    l->g.run = l->g.kept;
    return dyn_begin(l->leaf, l->stride, l->leaf + (long long)FIXED * l->stride, l->stride, l->held, l->stride)
        ? RUNNING : WALK;
}
FN int sweep_accept(Sweep *l, const Op *op, double start, double end, const double *rates, int *next_target) {
    Jet z[N], k[S][N], point[N], s[DYN_JETS + 1];
    double d[DYN_NUMBERS + 1];
    const double h = end - start;
    double *kept = l->kept + (long long)l->g.kept * KEPT * l->stride;
    int stage = 0;
    if (l->g.kept == l->capacity) return KEPT_FULL;
    jets_load(l->z, l->stride, 0, N, z);
    jets_store(kept, l->stride, 0, N, z);
    kept[(long long)(KEPT - 2) * l->stride] = start;
    kept[(long long)(KEPT - 1) * l->stride] = end;
    if (SAME_AS_LAST && l->g.kept > l->g.run) { jets_load(l->last, l->stride, 0, N, k[0]); stage = 1; }
    for (; stage < S; stage++) {
        sweep_point(stage, h, z, k, point);
        if (!sweep_walk(l, rates, point, s, d, k[stage])) return WALK;
    }
    sweep_point(S, h, z, k, point);
    while (*next_target < op->count && l->times[op->at + *next_target] <= end) {
        const int target = op->at + *next_target;
        if (CONTINUOUS && l->times[target] != end) {
            double w[S];
            Jet inside[N];
            sweep_weights((l->times[target] - start) / h, w);
            sweep_by(w, h, z, k, inside);
            if (!sweep_reached(l, target, inside)) return WALK;
        } else if (!sweep_reached(l, target, point)) return WALK;
        ++*next_target;
    }
    jets_store(l->z, l->stride, 0, N, point);
    jets_store(l->last, l->stride, 0, N, k[S - 1]);
    l->g.kept++;
    return RUNNING;
}
/* The next solve starts from the sweep's state. */
FN void sweep_leave(Sweep *l, int at, double *y) {
    int i;
    for (i = 0; i < N; i++) y[i] = l->z[(long long)i * JET_C * l->stride];
    l->steps[(long long)l->backs[at].place * l->stride] = l->g.kept - l->g.run;
}

/* The likelihood and slopes of the table's records at their predictions; 0 where one has none. */
FN int sweep_score(Sweep *l, int targets) {
    double sum = 0.0;
    int t, i, at;
    for (t = 0; t < targets; t++) l->scored[(long long)t * l->stride] = 0.0;
    for (at = 0; at < l->records; at++) {
        const Read *read = l->record + at;
        double scales[2], found[5];
        t = read->at;
        for (i = 0; i < 2; i++) scales[i] = l->scales[(2LL * read->endpoint + i) * l->stride];
        if (!term(read->endpoint, read->scored == 2, read->number, l->prediction[(long long)t * JET_C * l->stride], scales, found)
            || found[4] != 0.0) return 0;
        sum += found[0];
        jet_store(l->given, l->stride, t, jet_of(found[1]));
        for (i = 0; i < 2; i++) l->partial[(2LL * t + i) * l->stride] = found[2 + i];
        l->scored[(long long)t * l->stride] = 1.0;
    }
    l->sums[0] = sum;
    return m_finite(sum);
}

/* The records of targets `first .. first + count` in turn: what reaches the leaves is added, and the
 * state's cotangent takes the state's place. */
FN int sweep_records(Sweep *l, int first, int count) {
    int t, i;
    for (t = first; t < first + count; t++) {
        Jet state[N], bar[N];
        if (l->reads[t] < 0 || l->scored[(long long)t * l->stride] == 0.0) continue;
        for (i = 0; l->laws && i < 2; i++) {
            const int at = parameter_of(l->reads[t], i);
            if (at >= 0) l->sums[(long long)(1 + at) * l->stride] += l->partial[(2LL * t + i) * l->stride];
        }
        jets_load(l->reached, l->stride, (long long)t * N, N, state);
        for (i = 0; i < N; i++) bar[i] = jet_of(0.0);
        if (!read_back(l->reads[t], l->leaf, l->stride, state, jet_load(l->given, l->stride, t), l->total, bar)) return 0;
        jets_store(l->reached, l->stride, (long long)t * N, N, bar);
    }
    return 1;
}
FN int sweep_given(const Sweep *l, int target, Jet *given) {
    if (l->reads[target] < 0 || l->scored[(long long)target * l->stride] == 0.0) return 0;
    jets_load(l->reached, l->stride, (long long)target * N, N, given);
    return 1;
}

/* One accepted step back: `bar` is its end's cotangent before it and its start's after. */
FN int sweep_step(Sweep *l, const Op *op, const double *rates, int index, Jet *bar, Jet *handed) {
    Jet z[N], k[S][N], y[N], stages[S][N], point[N], given[N], t[DYN_JETS + 1], in[DYN_STATES + 1];
    Jet s[S][DYN_JETS + 1];
    double d[S][DYN_NUMBERS + 1];
    const double *kept = l->kept + (long long)(l->g.run + index) * KEPT * l->stride;
    const double start = kept[(long long)(KEPT - 2) * l->stride], end = kept[(long long)(KEPT - 1) * l->stride];
    const double h = end - start;
    int i, stage;
    jets_load(kept, l->stride, 0, N, z);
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
    /* The last stage's slope reaches no other stage: it is walked where its cotangent is not zero. */
    for (stage = 0; stage < S; stage++) {
        if (stage == S - 1 && jets_zero(stages[stage])) break;
        sweep_point(stage, h, z, k, point);
        if (!sweep_walk(l, rates, point, s[stage], d[stage], k[stage])) return 0;
    }
    for (stage = S - 1; stage >= 0; stage--) {
        if (stage == 0 && SAME_AS_LAST && index > 0) {
            for (i = 0; i < N; i++) handed[i] = stages[0][i];
            l->g.handed = 1;
            continue;
        }
        if (jets_zero(stages[stage])) continue;
        for (i = 0; i < DYN_STATES; i++) in[i] = jet_of(0.0);
        dyn_pull(l->held, l->stride, s[stage], d[stage], stages[stage], t, l->back, l->stride, in);
        for (i = 0; i < N; i++) point[i] = jet_of(0.0);
        for (i = 0; i < DYN_STATES; i++) point[order_of(i)] = jet_add(point[order_of(i)], in[i]);
        sweep_pull(stage, h, point, y, stages);
    }
    for (i = 0; i < N; i++) bar[i] = y[i];
    return 1;
}

/* Up to `attempts` steps of one lane's sweep back. `saved` holds its rates as `advance` left them,
 * and `z` and `last` the state's cotangent and what the next step hands back; all zero at first
 * but the rates. */
FN void sweep_back(LaneState *lane, Sweep *l, const Op *ops, double *rate, int attempts) {
    Jet bar[N], handed[N];
    double rates[N];
    int i;
    for (i = 0; i < N; i++) rates[i] = rate[(long long)i * l->stride];
    jets_load(l->z, l->stride, 0, N, bar);
    jets_load(l->last, l->stride, 0, N, handed);
    while (lane->status == RUNNING && attempts > 0) {
        const Op *op = ops + l->g.op - 1;
        const Back *b = l->backs + l->g.op - 1;
        if (l->g.op == 0) {
            jets_store(l->closed, l->stride, 0, N, bar);
            lane->status = DONE;
            break;
        }
        if (op->kind == SOLVE) {
            if (!l->g.entered) {
                if (!sweep_records(l, op->at - b->start, b->start + op->count)
                    || !dyn_begin(l->leaf, l->stride, l->leaf + (long long)FIXED * l->stride, l->stride, l->held, l->stride)) {
                    lane->status = WALK;
                    break;
                }
                for (i = 0; i < DYN_HELD * JET_C; i++) l->back[(long long)i * l->stride] = 0.0;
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
            dyn_end(l->held, l->stride, l->back, l->stride, l->total, l->stride,
                    l->total + (long long)FIXED * JET_C * l->stride, l->stride);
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
            jet_store(l->closed, l->stride, b->place, bar[op->at]);
            bar[op->at] = jet_of(0.0);
        } else if (op->kind == LEAF) {
            l->leaf[(long long)op->at * l->stride] = l->replaced[(long long)b->place * l->stride];
        } else if (op->kind == RATE) rates[op->at] = b->before;
        l->g.op--;
    }
    for (i = 0; i < N; i++) rate[(long long)i * l->stride] = rates[i];
    jets_store(l->z, l->stride, 0, N, bar);
    jets_store(l->last, l->stride, 0, N, handed);
}

/* The arrays of a launch (`gradient_lanes.rs`'s `Arrays`). `ranges` holds a schedule's first
 * operation, operation count, first time and count of times; `record_ranges` a table's first record
 * and record count. */
typedef struct {
    const Op *ops;
    const Back *backs;
    const int *ranges;
    const double *times;
    const int *reads;
    const int *schedule;
    LaneState *states;
    SweepState *sweeps;
    int *steps;
    double *leaf, *saved, *z, *last, *held, *back, *reached, *prediction, *total, *closed, *replaced, *kept;
    const double *amounts;
    double *given, *scored;
    const Read *records;
    const int *record_ranges, *table;
    const double *scales;
    double *partial, *sums;
    int lanes, capacity;
} SweepArrays;

FN Sweep sweep_of(const SweepArrays *a, int lane, int laws) {
    const int *range = a->ranges + 4 * a->schedule[lane];
    Sweep l;
    l.backs = a->backs + range[0];
    l.times = a->times + range[2];
    l.reads = a->reads + range[2];
    l.leaf = a->leaf + lane;
    l.kept = a->kept + lane;
    l.held = a->held + lane;
    l.back = a->back + lane;
    l.reached = a->reached + lane;
    l.prediction = a->prediction + lane;
    l.total = a->total + lane;
    l.closed = a->closed + lane;
    l.replaced = a->replaced + lane;
    l.amounts = a->amounts + lane;
    l.given = a->given + lane;
    l.scored = a->scored + lane;
    l.laws = laws;
    if (laws) {
        l.record = a->records + a->record_ranges[2 * a->table[lane]];
        l.records = a->record_ranges[2 * a->table[lane] + 1];
        l.scales = a->scales + lane;
        l.partial = a->partial + lane;
        l.sums = a->sums + lane;
    }
    l.steps = a->steps + lane;
    l.z = a->z + lane;
    l.last = a->last + lane;
    l.capacity = a->capacity;
    l.stride = a->lanes;
    l.g = a->sweeps[lane];
    return l;
}
/* What a launch does: the pass forward; the sweep back, from `sweeps[lane]` with `run` its steps in
 * all and `op` its operations; or both, the lane scoring its own records between them. */
enum { FORWARD = 0, BACKWARD = 1, WHOLE = 2 };

FN void run_lane(const SweepArrays *a, int lane, int mode, int forward, int back) {
    const int *range = a->ranges + 4 * a->schedule[lane];
    LaneState *state = a->states + lane;
    Sweep l = sweep_of(a, lane, mode == WHOLE);
    int i;
    if (mode == BACKWARD || l.g.turned)
        sweep_back(state, &l, a->ops + range[0], a->saved + lane + (long long)2 * N * l.stride, back);
    else {
        advance(state, a->ops + range[0], range[1], l.times, l.leaf, l.stride, a->saved + lane, 0, forward, &l);
        if (mode == WHOLE && state->status == DONE) {
            if (sweep_score(&l, range[3])) {
                state->status = RUNNING;
                l.g.turned = 1;
                l.g.run = l.g.kept;
                l.g.op = range[1];
                for (i = 0; i < N; i++) {
                    jet_store(l.z, l.stride, i, jet_of(0.0));
                    jet_store(l.last, l.stride, i, jet_of(0.0));
                }
            } else state->status = NO_TERM;
        }
    }
    a->sweeps[lane] = l.g;
}
