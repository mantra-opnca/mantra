/* One item of `mantra_engine::value_batch`: a lane's numbers and an item's in, the observation
   term out. The recorded programs (`seed`, `advance`, `dose`, `read_out`, `term`) are written
   before this text; what is here is the event loop alone, in the engine's step order. K is the
   kernel's carriers, F the fixed leaves of a lane, ARMS the step's arms, CARRIED the numbers
   their early parts hand on, and INFLOW, where it is defined, the carrier of the constant
   rate (DEPOT_INFLOW an extravascular one held apart). */

typedef struct {
  double interval, inflow, depot_inflow, number;
  int action, endpoint;
} Step;

/* `at` is the kernel's carriers and then a step's interval. */
FN int value_item(const Step *steps, int first, int last, const double *fixed,
                  const double *item, double *value) {
  double at[K + 1], kept[CARRIED + 1], end[2], sum = 0.0, inflow = 0.0, depot = 0.0;
  const double *scales = fixed + F;
  int known[ARMS], i, arm, set = 0, reads = 0;
  i = seed(fixed, item, at);
  if (i != VALUE) return i;
  for (i = first; i < last; i++) {
    const Step *step = steps + i;
    const double interval = step->interval;
    if (interval != 0.0) {
      /* An arm's early part reads the interval and the inflows: what it made is kept while
         they recur. */
      if (!set || interval != at[K] || step->inflow != inflow || step->depot_inflow != depot) {
        at[K] = interval;
        inflow = step->inflow;
        depot = step->depot_inflow;
        for (arm = 0; arm < ARMS; arm++) known[arm] = 0;
        set = 1;
      }
#ifdef INFLOW
      at[INFLOW] = inflow;
#else
      if (inflow != 0.0) return UNFINISHED;
#endif
#ifdef DEPOT_INFLOW
      at[DEPOT_INFLOW] = depot;
#else
      if (depot != 0.0) return UNFINISHED;
#endif
      arm = advance(at, kept, known);
      if (arm < 0) return NO_STEP;
      if (!arm) return UNFINISHED;
    }
    if (step->action == 3 || step->action == 4) {
      double prediction;
      if (!read_out(step->endpoint, at, &prediction)) return UNFINISHED;
#ifdef PREDICT
      /* A simulation's item: the prediction of each record that has one, in their order. */
      value[reads++] = prediction;
#else
      if (!term(step->endpoint, step->action == 4, step->number, prediction,
                scales + 2 * step->endpoint, end))
        return UNFINISHED;
      if (end[1] != 0.0) return UNFINISHED;
      sum += end[0];
#endif
    } else if (step->action != 0) {
      if (!dose(step->action, at, step->number)) return UNFINISHED;
    }
  }
#ifndef PREDICT
  *value = sum;
#endif
  (void)scales; (void)end; (void)sum; (void)reads;
  return VALUE;
}
