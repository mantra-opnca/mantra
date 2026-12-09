// The exported full structure of validation/covariates_bayesian under its regularized horseshoe,
// written by hand as Stan users write it (issue #379): two-compartment infusion in closed form,
// four log-normal parameters with a diagonal Omega, a proportional error, forty coefficients
// beta = z * s (non-centred), s^2 = c^2 tau^2 lambda^2 / (c^2 + tau^2 lambda^2).
// The other parameters carry MANTRA's exported priors: flat in the logs of the typical values and
// of sigma, flat in each variance unless the data declare an inverse-gamma on it.
data {
  int<lower=1> N;
  int<lower=1> T;
  int<lower=1> K;
  vector[T] times;
  real dose;
  real duration;
  matrix[N, T] y;
  matrix[N, K] x;
  real tau0;
  real slab_df;
  real slab_scale;
  real<lower=0> omega_shape;   // 0: each variance flat; otherwise InvGamma(omega_shape, omega_scale)
  real<lower=0> omega_scale;
}
parameters {
  vector[4] log_tv;
  real log_sigma;
  vector<lower=0>[4] omega_var;
  matrix[N, 4] w;
  matrix[4, K] z;
  real<lower=0> tau;
  matrix<lower=0>[4, K] lambda;
  real<lower=0> c2;
}
transformed parameters {
  matrix[4, K] beta;
  {
    matrix[4, K] t2l2 = square(tau) * square(lambda);
    beta = z .* sqrt(c2 * t2l2 ./ (c2 + t2l2));
  }
}
model {
  tau ~ cauchy(0, tau0);
  to_vector(lambda) ~ cauchy(0, 1);
  c2 ~ inv_gamma(0.5 * slab_df, 0.5 * slab_df * square(slab_scale));
  to_vector(z) ~ std_normal();
  to_vector(w) ~ std_normal();
  if (omega_shape > 0) {
    omega_var ~ inv_gamma(omega_shape, omega_scale);
  }
  {
    real sigma = exp(log_sigma);
    real rate = dose / duration;
    matrix[N, 4] logs = rep_matrix(log_tv', N) + w .* rep_matrix(sqrt(omega_var)', N) + x * beta';
    for (i in 1:N) {
      real cl = exp(logs[i, 1]);
      real v1 = exp(logs[i, 2]);
      real q = exp(logs[i, 3]);
      real v2 = exp(logs[i, 4]);
      real k10 = cl / v1;
      real k12 = q / v1;
      real k21 = q / v2;
      real total = k10 + k12 + k21;
      real root = sqrt(square(total) - 4 * k10 * k21);
      real alpha = 0.5 * (total + root);
      real bet = 0.5 * (total - root);
      real a = (alpha - k21) / (v1 * (alpha - bet));
      real b = (k21 - bet) / (v1 * (alpha - bet));
      for (j in 1:T) {
        real t = times[j];
        real c;
        if (t <= duration) {
          c = rate * (a / alpha * (1 - exp(-alpha * t)) + b / bet * (1 - exp(-bet * t)));
        } else {
          c = rate * (a / alpha * (1 - exp(-alpha * duration)) * exp(-alpha * (t - duration))
                      + b / bet * (1 - exp(-bet * duration)) * exp(-bet * (t - duration)));
        }
        y[i, j] ~ normal(c, sigma * c);
      }
    }
  }
}
