/* One item of `mantra_engine::value_batch`: a lane's numbers and an item's in, the observation
   term out. The recorded programs (`seed`, `advance`, `dose`, `read_out`, `term`) are written
   before this text; what is here is the event loop alone, in the engine's step order. K is the
   kernel's carriers, F the fixed leaves of a lane, ARMS the step's arms, CARRIED the numbers
   their early parts hand on, and INFLOW, where it is defined, the carrier of the constant
   rate. */

typedef struct {
  double interval, inflow, number;
  int action, endpoint;
} Step;

/* `at` is the kernel's carriers and then a step's interval. */
FN int value_item(const Step *steps, int first, int last, const double *fixed,
                  const double *item, double *value) {
  double at[K + 1], kept[CARRIED + 1], end[2], sum = 0.0;
  const double *scales = fixed + F;
  int known[ARMS], i, arm, set = 0;
  i = seed(fixed, item, at);
  if (i != VALUE) return i;
  for (i = first; i < last; i++) {
    const Step *step = steps + i;
    const double interval = step->interval;
    if (interval != 0.0) {
      /* An interval that recurs at once keeps its factors, as the engine's own step does. */
      if (!set || interval != at[K]) {
        at[K] = interval;
        for (arm = 0; arm < ARMS; arm++) known[arm] = 0;
        set = 1;
      }
#ifdef INFLOW
      at[INFLOW] = step->inflow;
#else
      if (step->inflow != 0.0) return UNFINISHED;
#endif
      if (!advance(at, kept, known)) return UNFINISHED;
    }
    if (step->action == 3 || step->action == 4) {
      double prediction;
      if (!read_out(step->endpoint, at, &prediction)) return UNFINISHED;
      if (!term(step->endpoint, step->action == 4, step->number, prediction,
                scales + 2 * step->endpoint, end))
        return UNFINISHED;
      if (end[1] != 0.0) return UNFINISHED;
      sum += end[0];
    } else if (step->action != 0) {
      if (!dose(step->action, at, step->number)) return UNFINISHED;
    }
  }
  *value = sum;
  return VALUE;
}
