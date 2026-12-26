/* One item of `mantra_engine::value_batch`: a parameter set's fixed leaves and the random effects
   in, the observation term out. The recorded programs (`path`, `rates`, `early`, `late`,
   `read_out`, `term`) are written before this text; what is here is the event loop alone, in the
   engine's step order. P is the individual parameters' count, R the rates', C the numbers a step
   keeps from its interval, F the fixed leaves'. */

typedef struct {
  double interval, inflow, number;
  int action, endpoint;
} Step;

enum { VALUE = 0, NO_PATH = 1, UNFINISHED = 2 };

/* `at` is a step's inputs: the rates, the interval, the central and depot amounts, the inflow. */
FN int value_item(const Step *steps, int first, int last, const double *fixed,
                  const double *effects, double *value) {
  double values[P], at[R + 4], kept[C + 1], end[2], sum = 0.0;
  const double *scales = fixed + F;
  int i, known = 0;
  if (!path(fixed, effects, values)) return NO_PATH;
  for (i = 0; i < P; i++)
    if (!(values[i] > 0.0) || !m_finite(values[i])) return UNFINISHED;
  if (!rates(values, 1, at, 1)) return UNFINISHED;
  at[R] = at[R + 1] = at[R + 2] = at[R + 3] = 0.0;
  for (i = first; i < last; i++) {
    const Step *step = steps + i;
    const double interval = step->interval;
    if (interval != 0.0) {
      /* An interval that recurs at once keeps its factors, as the engine's own step does. */
      if (!known || interval != at[R]) {
        at[R] = interval;
        if (!early(at, 1, kept, 1)) return UNFINISHED;
        known = 1;
      }
      at[R + 3] = step->inflow;
      if (!late(at, kept, end)) return UNFINISHED;
      at[R + 1] = end[0];
      at[R + 2] = end[1];
    }
    if (step->action == 1) {
      at[R + 1] += step->number;
    } else if (step->action == 2) {
      at[R + 2] += step->number;
    } else if (step->action == 3 || step->action == 4) {
      double prediction;
      if (!read_out(at, 1, &prediction, 1)) return UNFINISHED;
      if (!term(step->endpoint, step->action == 4, step->number, prediction,
                scales + 2 * step->endpoint, end))
        return UNFINISHED;
      if (end[1] != 0.0) return UNFINISHED;
      sum += end[0];
    }
  }
  *value = sum;
  return VALUE;
}
