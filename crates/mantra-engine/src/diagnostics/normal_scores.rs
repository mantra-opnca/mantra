//! The standard normal quantile.

use mantra_types::math;

/// The standard normal quantile to full double precision: Acklam's approximation
/// ([`standard_normal_quantile`]) and one Halley step on `Phi`, in the lower tail where
/// `Phi(x) - p` keeps its digits. The one full-precision normal quantile (issue #348: the chain
/// diagnostics' normal scores and a population prior's elicited interval).
pub fn refined_standard_normal_quantile(p: f64) -> f64 {
    if p > 0.5 {
        return -refined_standard_normal_quantile(1.0 - p);
    }
    let x = standard_normal_quantile(p);
    let phi = mantra_types::math::exp(mantra_model::special::ln_ndtr(x));
    let e = phi - p;
    let u = e * (2.0 * std::f64::consts::PI).sqrt() * mantra_types::math::exp(0.5 * x * x);
    x - u / (1.0 + 0.5 * x * u)
}

/// Computes inverse standard normal cumulative distribution function (Acklam's algorithm).
pub fn standard_normal_quantile(p: f64) -> f64 {
    let p_clamped = p.clamp(1e-15, 1.0 - 1e-15);

    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];

    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];

    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];

    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p_clamped < P_LOW {
        let q = (-2.0 * math::ln(p_clamped)).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        num / den
    } else if p_clamped <= P_HIGH {
        let q = p_clamped - 0.5;
        let r = q * q;
        let num = ((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5];
        let den = (((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4];
        let num_full = num * q;
        let den_full = den * r + 1.0;
        num_full / den_full
    } else {
        let q = (-2.0 * math::ln(1.0 - p_clamped)).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        -num / den
    }
}
