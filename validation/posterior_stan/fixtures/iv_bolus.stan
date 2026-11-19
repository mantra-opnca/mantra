// MANTRA's BayesianJointContinuous target for validation/posterior_sbc/fixtures/iv_bolus.model.json
// under the calibration study's prior, written by hand on MANTRA's chart (issue #304):
//   - log CL, log V, log sigma_prop;
//   - Omega's row-major log-Cholesky coordinates (ln L00, L10, ln L11);
//   - each subject's non-centred effects w_i ~ N(0, I), eta_i = L w_i (what MANTRA's NUTS samples).
// Every constant is kept (`target +=` with full lpdfs, never `~`), so the log density differs from
// MANTRA's potential only by the normal constant MANTRA leaves out of the latent term.
data {
  int<lower=1> N;
  int<lower=1> T;
  vector[T] times;
  real dose;
  matrix[N, T] y;
  vector[3] mu;          // lognormal locations of CL, V and sigma_prop
  vector[3] sd;          // their scales
  real df;               // inverse-Wishart degrees of freedom
  matrix[2, 2] psi;      // its scale matrix, (df + q + 1) M under the `mode` reading
}
parameters {
  real log_cl;
  real log_v;
  real log_sigma;
  real c00;
  real c10;
  real c11;
  matrix[N, 2] w;
}
transformed parameters {
  cov_matrix[2] omega;
  {
    matrix[2, 2] L = [[exp(c00), 0], [c10, exp(c11)]];
    omega = multiply_lower_tri_self_transpose(L);
  }
}
model {
  matrix[2, 2] L = [[exp(c00), 0], [c10, exp(c11)]];
  // Lognormal priors on the natural measure, read on the log chart: normal densities of the logs.
  target += normal_lpdf(log_cl | mu[1], sd[1]);
  target += normal_lpdf(log_v | mu[2], sd[2]);
  target += normal_lpdf(log_sigma | mu[3], sd[3]);
  // The inverse-Wishart on Omega and the Jacobian of Omega(c): 2^q prod L_jj^(q - j + 2), q = 2.
  target += inv_wishart_lpdf(omega | df, psi);
  target += 2 * log(2) + 3 * c00 + 2 * c11;
  target += std_normal_lpdf(to_vector(w));
  {
    real sigma = exp(log_sigma);
    for (i in 1:N) {
      row_vector[2] eta = w[i] * L';
      real cl = exp(log_cl + eta[1]);
      real v = exp(log_v + eta[2]);
      for (j in 1:T) {
        real c = dose / v * exp(-cl / v * times[j]);
        target += normal_lpdf(y[i, j] | c, sigma * c);
      }
    }
  }
}
