/* The records of a lane, scored where its solves reach them (issue #480). `ode_drive.h` includes
 * the calls below under SCORE; the generated text before this defines
 *
 *   int read_out(int endpoint, leaf, stride, y, out)    the prediction; 0 where no path holds
 *   int term(int endpoint, below, number, prediction, scales, out)
 *                                                       the term of an observation, or of one below
 *                                                       a limit, and a one where there is none
 *
 * A lane adds its terms in the table's order, the engine's row order. */
enum { TARGET = 1, BEFORE = 2 };

/* One record: its place's kind, the target or operation, the endpoint, and whether its number
 * is none (0), an observation (1) or the limit it lies below (2). */
typedef struct { int kind; int at; int endpoint; int scored; double number; } Read;

/* A lane's records. The leaves, scales, sum and next record are strided by lanes. */
typedef struct {
    const Read *reads;
    int count, stride;
    const double *leaf, *scales;
    double *sum;
    int *next;
} Records;

/* Scores every record due at this place, at the state `y`; the lane's status after it. A record
 * whose output has no path is left due, so that the caller can keep the state it lacks one at. */
FN int score_reads(const Records *r, int kind, int at, const double *y) {
    while (*r->next < r->count) {
        const Read *read = r->reads + *r->next;
        double prediction, found[2], scales[2];
        if (read->kind != kind || read->at != at) break;
        if (!read_out(read->endpoint, r->leaf, r->stride, y, &prediction)) return NO_READ;
        if (read->scored) {
            scales[0] = r->scales[(2 * read->endpoint) * r->stride];
            scales[1] = r->scales[(2 * read->endpoint + 1) * r->stride];
            if (!term(read->endpoint, read->scored == 2, read->number, prediction, scales, found) || found[1] != 0.0)
                return NO_TERM;
            *r->sum += found[0];
        }
        ++*r->next;
    }
    return RUNNING;
}
