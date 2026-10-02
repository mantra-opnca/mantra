"""Closed-form quantities for the issue #23 Tier 0 random-slope control (stdlib only).

y_ij = 1 + (mu + eta_i) t_j + eps_ij; eta_i ~ N(0, omega); eps ~ N(0, sigma^2).
Q_i(eta) = -log p(y_i | eta) - log p(eta) including every 2*pi constant, so the Laplace term
Q_i(eta_hat) + log(H_i)/2 - log(2*pi)/2 is exactly -log of the Gaussian marginal.
"""
import math


def subject(ts, ys, mu, omega, sigma):
    r = [y - 1.0 - mu * t for t, y in zip(ts, ys)]
    stt = sum(t * t for t in ts)
    h = stt / sigma**2 + 1.0 / omega
    eta_hat = sum(ri * t for ri, t in zip(r, ts)) / sigma**2 / h

    def q(eta):
        data = sum((ri - eta * t) ** 2 for ri, t in zip(r, ts)) / sigma**2
        return 0.5 * (data + eta**2 / omega + len(ts) * math.log(2 * math.pi * sigma**2)
                      + math.log(2 * math.pi * omega))

    def score(eta):
        return -sum((ri - eta * t) * t for ri, t in zip(r, ts)) / sigma**2 + eta / omega

    laplace = q(eta_hat) + 0.5 * math.log(h) - 0.5 * math.log(2 * math.pi)
    # Exact marginal: y ~ N(1 + mu t, sigma^2 I + omega t t^T); matrix determinant lemma.
    n = len(ts)
    logdet = n * math.log(sigma**2) + math.log(1.0 + omega * stt / sigma**2)
    # Sherman-Morrison quadratic form r' (sigma^2 I + omega t t')^-1 r.
    rt = sum(ri * t for ri, t in zip(r, ts))
    quad = sum(ri * ri for ri in r) / sigma**2 - omega * rt**2 / (sigma**4 * (1 + omega * stt / sigma**2))
    marginal = 0.5 * (n * math.log(2 * math.pi) + logdet + quad)
    return {"eta_hat": eta_hat, "hessian": h, "q": q, "score": score, "laplace": laplace,
            "marginal_nll": marginal, "q_hat": q(eta_hat), "log_h": math.log(h)}
