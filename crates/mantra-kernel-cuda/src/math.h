/* The engine's elementary functions, for a device (issue #425).
 *
 * `mantra_types::math` is the pure-Rust `libm` crate, version 0.2.16: IEEE-754 additions,
 * multiplications, divisions and bit operations, nothing fused. These are the same functions, operation for
 * operation, in the subset of C that is also CUDA C++, so that a compiler told not to contract
 * (`fmad=false`, `-ffp-contract=off`) returns the engine's bits. A change to the pinned `libm` is a
 * change here; `tests/host_bits.rs` and the `gate` example hold the two together.
 *
 * What is not ported sets `*stop`: the item is then the engine's to compute.
 * `m_powi` is the integer power of the toolchain's runtime (compiler-rt's `__powidf2`).
 *
 * The functions derive from FreeBSD's msun:
 *
 * ====================================================
 * Copyright (C) 1993, 2004 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */
#ifdef __CUDACC__
#define FN static __device__
/* A function kept as one: its body written out at every call is what most of a compilation was. */
#define FN_CALLED static __device__ __noinline__
#else
#include <math.h>
#include <string.h>
#define FN static
#define FN_CALLED static
#endif

typedef unsigned long long m_u64;
typedef unsigned int m_u32;

#ifdef __CUDACC__
FN __forceinline__ m_u64 m_bits(double x) { return (m_u64)__double_as_longlong(x); }
FN __forceinline__ double m_double(m_u64 u) { return __longlong_as_double((long long)u); }
#else
FN m_u64 m_bits(double x) { m_u64 u; memcpy(&u, &x, 8); return u; }
FN double m_double(m_u64 u) { double x; memcpy(&x, &u, 8); return x; }
#endif
FN m_u32 m_high(double x) { return (m_u32)(m_bits(x) >> 32); }
FN double m_with_high(double x, m_u32 h) { return m_double((m_bits(x) & 0xffffffffULL) | ((m_u64)h << 32)); }
FN double m_with_low(double x, m_u32 l) { return m_double((m_bits(x) & 0xffffffff00000000ULL) | l); }
FN double m_abs(double x) { return m_double(m_bits(x) & 0x7fffffffffffffffULL); }
FN int m_finite(double x) { return (m_bits(x) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL; }
FN int m_positive_zero(double x) { return m_bits(x) == 0; }

FN double m_scalbn(double x, int n) {
    const double most = m_double(0x7fe0000000000000ULL);                      /* 2^1023 */
    const double lift = m_double(0x0010000000000000ULL) * m_double(0x4340000000000000ULL); /* 2^-1022 2^53 */
    if (n > 1023) {
        x *= most;
        n -= 1023;
        if (n > 1023) {
            x *= most;
            n -= 1023;
            if (n > 1023) n = 1023;
        }
    } else if (n < -1022) {
        x *= lift;
        n += 1022 - 53;
        if (n < -1022) {
            x *= lift;
            n += 1022 - 53;
            if (n < -1022) n = -1022;
        }
    }
    return x * m_double((m_u64)(1023 + n) << 52);
}

FN_CALLED double m_exp(double x) {
    const double LN2HI = 6.93147180369123816490e-01, LN2LO = 1.90821492927058770002e-10,
                 INVLN2 = 1.44269504088896338700e+00, P1 = 1.66666666666666019037e-01,
                 P2 = -2.77777777770155933842e-03, P3 = 6.61375632143793436117e-05,
                 P4 = -1.65339022054652515390e-06, P5 = 4.13813679705723846039e-08;
    double hi, lo, c, xx, y;
    int k;
    m_u32 hx = m_high(x);
    int sign = (int)(hx >> 31);
    hx &= 0x7fffffff;
    if (hx >= 0x4086232b) {
        if (x != x) return x;
        if (x > 709.782712893383973096) return x * m_double(0x7fe0000000000000ULL);
        if (x < -745.13321910194110842) return 0.0;
    }
    if (hx > 0x3fd62e42) {
        if (hx >= 0x3ff0a2b2) k = (int)(INVLN2 * x + (sign ? -0.5 : 0.5));
        else k = 1 - sign - sign;
        hi = x - (double)k * LN2HI;
        lo = (double)k * LN2LO;
        x = hi - lo;
    } else if (hx > 0x3e300000) {
        k = 0;
        hi = x;
        lo = 0.0;
    } else {
        return 1.0 + x;
    }
    xx = x * x;
    c = x - xx * (P1 + xx * (P2 + xx * (P3 + xx * (P4 + xx * P5))));
    y = 1.0 + (x * c / (2.0 - c) - lo + hi);
    return k == 0 ? y : m_scalbn(y, k);
}

FN_CALLED double m_ln(double x) {
    const double LN2_HI = 6.93147180369123816490e-01, LN2_LO = 1.90821492927058770002e-10,
                 LG1 = 6.666666666666735130e-01, LG2 = 3.999999999940941908e-01,
                 LG3 = 2.857142874366239149e-01, LG4 = 2.222219843214978396e-01,
                 LG5 = 1.818357216161805012e-01, LG6 = 1.531383769920937332e-01,
                 LG7 = 1.479819860511658591e-01;
    m_u64 ui = m_bits(x);
    m_u32 hx = (m_u32)(ui >> 32);
    int k = 0;
    double f, hfsq, s, z, w, t1, t2, r, dk;
    if (hx < 0x00100000 || (hx >> 31) != 0) {
        if ((ui << 1) == 0) return -1.0 / (x * x);
        if ((hx >> 31) != 0) return (x - x) / 0.0;
        k -= 54;
        x *= m_double(0x4350000000000000ULL);
        ui = m_bits(x);
        hx = (m_u32)(ui >> 32);
    } else if (hx >= 0x7ff00000) {
        return x;
    } else if (hx == 0x3ff00000 && (ui << 32) == 0) {
        return 0.0;
    }
    hx += 0x3ff00000 - 0x3fe6a09e;
    k += (int)(hx >> 20) - 0x3ff;
    hx = (hx & 0x000fffff) + 0x3fe6a09e;
    x = m_double(((m_u64)hx << 32) | (ui & 0xffffffffULL));
    f = x - 1.0;
    hfsq = 0.5 * f * f;
    s = f / (2.0 + f);
    z = s * s;
    w = z * z;
    t1 = w * (LG2 + w * (LG4 + w * LG6));
    t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
    r = t2 + t1;
    dk = (double)k;
    return s * (hfsq + r) + dk * LN2_LO - hfsq + f + dk * LN2_HI;
}

FN_CALLED double m_expm1(double x) {
    const double LN2_HI = 6.93147180369123816490e-01, LN2_LO = 1.90821492927058770002e-10,
                 INVLN2 = 1.44269504088896338700e+00, Q1 = -3.33333333333331316428e-02,
                 Q2 = 1.58730158725481460165e-03, Q3 = -7.93650757867487942473e-05,
                 Q4 = 4.00821782732936239552e-06, Q5 = -2.01099218183624371326e-07;
    double hi, lo, c, t, y, hfx, hxs, r1, e, twopk, uf;
    int k;
    m_u64 ui = m_bits(x);
    m_u32 hx = (m_u32)(ui >> 32) & 0x7fffffff;
    int sign = (int)(ui >> 63);
    if (hx >= 0x4043687A) {
        if (x != x) return x;
        if (sign) return -1.0;
        if (x > 7.09782712893383973096e+02) return x * m_double(0x7fe0000000000000ULL);
    }
    if (hx > 0x3fd62e42) {
        if (hx < 0x3FF0A2B2) {
            if (!sign) { hi = x - LN2_HI; lo = LN2_LO; k = 1; }
            else { hi = x + LN2_HI; lo = -LN2_LO; k = -1; }
        } else {
            k = (int)(INVLN2 * x + (sign ? -0.5 : 0.5));
            t = (double)k;
            hi = x - t * LN2_HI;
            lo = t * LN2_LO;
        }
        x = hi - lo;
        c = (hi - x) - lo;
    } else if (hx < 0x3c900000) {
        return x;
    } else {
        c = 0.0;
        k = 0;
    }
    hfx = 0.5 * x;
    hxs = x * hfx;
    r1 = 1.0 + hxs * (Q1 + hxs * (Q2 + hxs * (Q3 + hxs * (Q4 + hxs * Q5))));
    t = 3.0 - r1 * hfx;
    e = hxs * ((r1 - t) / (6.0 - x * t));
    if (k == 0) return x - (x * e - hxs);
    e = x * (e - c) - c;
    e -= hxs;
    if (k == -1) return 0.5 * (x - e) - 0.5;
    if (k == 1) {
        if (x < -0.25) return -2.0 * (e - (x + 0.5));
        return 1.0 + 2.0 * (x - e);
    }
    twopk = m_double((m_u64)(0x3ff + k) << 52);
    if (k < 0 || k > 56) {
        y = x - e + 1.0;
        if (k == 1024) y = y * 2.0 * m_double(0x7fe0000000000000ULL);
        else y = y * twopk;
        return y - 1.0;
    }
    uf = m_double((m_u64)(0x3ff - k) << 52);
    if (k < 20) y = (x - e + (1.0 - uf)) * twopk;
    else y = (x - (e + uf) + 1.0) * twopk;
    return y;
}

FN_CALLED double m_log1p(double x) {
    const double LN2_HI = 6.93147180369123816490e-01, LN2_LO = 1.90821492927058770002e-10,
                 LG1 = 6.666666666666735130e-01, LG2 = 3.999999999940941908e-01,
                 LG3 = 2.857142874366239149e-01, LG4 = 2.222219843214978396e-01,
                 LG5 = 1.818357216161805012e-01, LG6 = 1.531383769920937332e-01,
                 LG7 = 1.479819860511658591e-01;
    m_u64 ui = m_bits(x);
    double f = 0.0, c = 0.0, hfsq, s, z, r, w, t1, t2, dk;
    m_u32 hx = (m_u32)(ui >> 32), hu;
    int k = 1;
    if (hx < 0x3fda827a || (hx >> 31) > 0) {
        if (hx >= 0xbff00000) {
            if (x == -1.0) return x / 0.0;
            return (x - x) / 0.0;
        }
        if ((hx << 1) < (0x3ca00000u << 1)) return x;
        if (hx <= 0xbfd2bec4) { k = 0; c = 0.0; f = x; }
    } else if (hx >= 0x7ff00000) {
        return x;
    }
    if (k > 0) {
        ui = m_bits(1.0 + x);
        hu = (m_u32)(ui >> 32);
        hu += 0x3ff00000 - 0x3fe6a09e;
        k = (int)(hu >> 20) - 0x3ff;
        if (k < 54) {
            c = k >= 2 ? 1.0 - (m_double(ui) - x) : x - (m_double(ui) - 1.0);
            c /= m_double(ui);
        } else {
            c = 0.0;
        }
        hu = (hu & 0x000fffff) + 0x3fe6a09e;
        ui = ((m_u64)hu << 32) | (ui & 0xffffffffULL);
        f = m_double(ui) - 1.0;
    }
    hfsq = 0.5 * f * f;
    s = f / (2.0 + f);
    z = s * s;
    w = z * z;
    t1 = w * (LG2 + w * (LG4 + w * LG6));
    t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
    r = t2 + t1;
    dk = (double)k;
    return s * (hfsq + r) + (dk * LN2_LO + c) - hfsq + f + dk * LN2_HI;
}

FN_CALLED double m_tanh(double x) {
    m_u64 ui = m_bits(x);
    int sign = (int)(ui >> 63);
    m_u32 w;
    double t;
    ui &= 0x7fffffffffffffffULL;
    x = m_double(ui);
    w = (m_u32)(ui >> 32);
    if (w > 0x3fe193ea) {
        if (w > 0x40340000) {
            t = 1.0 - 0.0 / x;
        } else {
            t = m_expm1(2.0 * x);
            t = 1.0 - 2.0 / (t + 2.0);
        }
    } else if (w > 0x3fd058ae) {
        t = m_expm1(2.0 * x);
        t = t / (t + 2.0);
    } else if (w >= 0x00100000) {
        t = m_expm1(-2.0 * x);
        t = -t / (t + 2.0);
    } else {
        t = x;
    }
    return sign ? -t : t;
}

FN_CALLED double m_pow(double x, double y) {
    const double TWO53 = 9007199254740992.0, HUGE_ = 1.0e300, TINY_ = 1.0e-300,
                 L1 = 5.99999999999994648725e-01, L2 = 4.28571428578550184252e-01,
                 L3 = 3.33333329818377432918e-01, L4 = 2.72728123808534006489e-01,
                 L5 = 2.30660745775561754067e-01, L6 = 2.06975017800338417784e-01,
                 P1 = 1.66666666666666019037e-01, P2 = -2.77777777770155933842e-03,
                 P3 = 6.61375632143793436117e-05, P4 = -1.65339022054652515390e-06,
                 P5 = 4.13813679705723846039e-08, LG2 = 6.93147180559945286227e-01,
                 LG2_H = 6.93147182464599609375e-01, LG2_L = -1.90465429995776804525e-09,
                 OVT = 8.0085662595372944372e-017, CP = 9.61796693925975554329e-01,
                 CP_H = 9.61796700954437255859e-01, CP_L = -7.02846165095275826516e-09,
                 IVLN2 = 1.44269504088896338700e+00, IVLN2_H = 1.44269502162933349609e+00,
                 IVLN2_L = 1.92596299112661746887e-08;
    double t1, t2, ax, s, y1, p_l, p_h, z, t, u, v, w, r;
    int hx = (int)m_high(x), hy = (int)m_high(y), ix, iy, yisint = 0, k, j, i, n;
    m_u32 lx = (m_u32)m_bits(x), ly = (m_u32)m_bits(y);
    ix = hx & 0x7fffffff;
    iy = hy & 0x7fffffff;
    if (((m_u32)iy | ly) == 0) return 1.0;
    if (hx == 0x3ff00000 && lx == 0) return 1.0;
    if (ix > 0x7ff00000 || (ix == 0x7ff00000 && lx != 0) || iy > 0x7ff00000 || (iy == 0x7ff00000 && ly != 0))
        return x + y;
    if (hx < 0) {
        if (iy >= 0x43400000) {
            yisint = 2;
        } else if (iy >= 0x3ff00000) {
            k = (iy >> 20) - 0x3ff;
            if (k > 20) {
                j = (int)(ly >> (52 - k));
                if (((m_u32)j << (52 - k)) == ly) yisint = 2 - (j & 1);
            } else if (ly == 0) {
                j = iy >> (20 - k);
                if ((j << (20 - k)) == iy) yisint = 2 - (j & 1);
            }
        }
    }
    if (ly == 0) {
        if (iy == 0x7ff00000) {
            if (((ix - 0x3ff00000) | (int)lx) == 0) return 1.0;
            if (ix >= 0x3ff00000) return hy >= 0 ? y : 0.0;
            return hy >= 0 ? 0.0 : -y;
        }
        if (iy == 0x3ff00000) return hy >= 0 ? x : 1.0 / x;
        if (hy == 0x40000000) return x * x;
        if (hy == 0x3fe00000 && hx >= 0) return sqrt(x);
    }
    ax = m_abs(x);
    if (lx == 0 && (ix == 0x7ff00000 || ix == 0 || ix == 0x3ff00000)) {
        z = ax;
        if (hy < 0) z = 1.0 / z;
        if (hx < 0) {
            if (((ix - 0x3ff00000) | yisint) == 0) z = (z - z) / (z - z);
            else if (yisint == 1) z = -z;
        }
        return z;
    }
    s = 1.0;
    if (hx < 0) {
        if (yisint == 0) return (x - x) / (x - x);
        if (yisint == 1) s = -1.0;
    }
    if (iy > 0x41e00000) {
        if (iy > 0x43f00000) {
            if (ix <= 0x3fefffff) return hy < 0 ? HUGE_ * HUGE_ : TINY_ * TINY_;
            if (ix >= 0x3ff00000) return hy > 0 ? HUGE_ * HUGE_ : TINY_ * TINY_;
        }
        if (ix < 0x3fefffff) return hy < 0 ? s * HUGE_ * HUGE_ : s * TINY_ * TINY_;
        if (ix > 0x3ff00000) return hy > 0 ? s * HUGE_ * HUGE_ : s * TINY_ * TINY_;
        t = ax - 1.0;
        w = (t * t) * (0.5 - t * (0.3333333333333333333333 - t * 0.25));
        u = IVLN2_H * t;
        v = t * IVLN2_L - w * IVLN2;
        t1 = m_with_low(u + v, 0);
        t2 = v - (t1 - u);
    } else {
        double bp, dp_h, dp_l, ss, s_h, s_l, t_h, t_l, s2, z_h, z_l;
        n = 0;
        if (ix < 0x00100000) {
            ax *= TWO53;
            n -= 53;
            ix = (int)m_high(ax);
        }
        n += (ix >> 20) - 0x3ff;
        j = ix & 0x000fffff;
        ix = j | 0x3ff00000;
        if (j <= 0x3988E) k = 0;
        else if (j < 0xBB67A) k = 1;
        else { k = 0; n += 1; ix -= 0x00100000; }
        ax = m_with_high(ax, (m_u32)ix);
        bp = k ? 1.5 : 1.0;
        dp_h = k ? 5.84962487220764160156e-01 : 0.0;
        dp_l = k ? 1.35003920212974897128e-08 : 0.0;
        u = ax - bp;
        v = 1.0 / (ax + bp);
        ss = u * v;
        s_h = m_with_low(ss, 0);
        t_h = m_with_high(0.0, (((m_u32)ix >> 1) | 0x20000000u) + 0x00080000u + ((m_u32)k << 18));
        t_l = ax - (t_h - bp);
        s_l = v * ((u - s_h * t_h) - s_h * t_l);
        s2 = ss * ss;
        r = s2 * s2 * (L1 + s2 * (L2 + s2 * (L3 + s2 * (L4 + s2 * (L5 + s2 * L6)))));
        r += s_l * (s_h + ss);
        s2 = s_h * s_h;
        t_h = m_with_low(3.0 + s2 + r, 0);
        t_l = r - ((t_h - 3.0) - s2);
        u = s_h * t_h;
        v = s_l * t_h + t_l * ss;
        p_h = m_with_low(u + v, 0);
        p_l = v - (p_h - u);
        z_h = CP_H * p_h;
        z_l = CP_L * p_h + p_l * CP + dp_l;
        t = (double)n;
        t1 = m_with_low(((z_h + z_l) + dp_h) + t, 0);
        t2 = z_l - (((t1 - t) - dp_h) - z_h);
    }
    y1 = m_with_low(y, 0);
    p_l = (y - y1) * t1 + y * t2;
    p_h = y1 * t1;
    z = p_l + p_h;
    j = (int)m_high(z);
    i = (int)(m_u32)m_bits(z);
    if (j >= 0x40900000) {
        if (((j - 0x40900000) | i) != 0) return s * HUGE_ * HUGE_;
        if (p_l + OVT > z - p_h) return s * HUGE_ * HUGE_;
    } else if ((j & 0x7fffffff) >= 0x4090cc00) {
        if ((((m_u32)j - 0xc090cc00u) | (m_u32)i) != 0) return s * TINY_ * TINY_;
        if (p_l <= z - p_h) return s * TINY_ * TINY_;
    }
    i = j & 0x7fffffff;
    k = (i >> 20) - 0x3ff;
    n = 0;
    if (i > 0x3fe00000) {
        n = j + (0x00100000 >> (k + 1));
        k = ((n & 0x7fffffff) >> 20) - 0x3ff;
        t = m_with_high(0.0, (m_u32)(n & ~(0x000fffff >> k)));
        n = ((n & 0x000fffff) | 0x00100000) >> (20 - k);
        if (j < 0) n = -n;
        p_h -= t;
    }
    t = m_with_low(p_l + p_h, 0);
    u = t * LG2_H;
    v = (p_l - (t - p_h)) * LG2 + t * LG2_L;
    z = u + v;
    w = v - (z - u);
    t = z * z;
    t1 = z - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    r = (z * t1) / (t1 - 2.0) - (w + z * w);
    z = 1.0 - (r - z);
    j = (int)(m_high(z) + ((m_u32)n << 20));
    if ((j >> 20) <= 0) z = m_scalbn(z, n);
    else z = m_with_high(z, (m_u32)j);
    return s * z;
}

FN double m_k_sin(double x, double y, int iy) {
    const double S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03,
                 S3 = -1.98412698298579493134e-04, S4 = 2.75573137070700676789e-06,
                 S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
    double z = x * x, w = z * z;
    double r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6);
    double v = z * x;
    if (iy == 0) return x + v * (S1 + z * r);
    return x - ((z * (0.5 * y - v * r) - y) - v * S1);
}

FN double m_k_cos(double x, double y) {
    const double C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03,
                 C3 = 2.48015872894767294178e-05, C4 = -2.75573143513906633035e-07,
                 C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;
    double z = x * x, w = z * z, hz;
    double r = z * (C1 + z * (C2 + z * C3)) + w * w * (C4 + z * (C5 + z * C6));
    hz = 0.5 * z;
    w = 1.0 - hz;
    return w + (((1.0 - w) - hz) + (z * r - x * y));
}

/* Below 2^20 pi/2; the caller stops the item past it. */
FN int m_rem_pio2(double x, double *y0, double *y1) {
    const double INV_PIO2 = 6.36619772367581382433e-01, PIO2_1 = 1.57079632673412561417e+00,
                 PIO2_1T = 6.07710050650619224932e-11, PIO2_2 = 6.07710050630396597660e-11,
                 PIO2_2T = 2.02226624879595063154e-21, PIO2_3 = 2.02226624871116645580e-21,
                 PIO2_3T = 8.47842766036889956997e-32, TO_INT = 1.5 / 2.2204460492503131e-16;
    int sign = (int)(m_bits(x) >> 63), n, ex, ey;
    m_u32 ix = m_high(x) & 0x7fffffff;
    double z, f_n, r, w, t, m = 0.0;
    int near = 0;
    if (ix <= 0x400f6a7a) {
        if ((ix & 0xfffff) != 0x921fb) { near = 1; m = ix <= 0x4002d97c ? 1.0 : 2.0; }
    } else if (ix <= 0x401c463b) {
        if (ix <= 0x4015fdbc) {
            if (ix != 0x4012d97c) { near = 1; m = 3.0; }
        } else if (ix != 0x401921fb) { near = 1; m = 4.0; }
    }
    if (near) {
        if (!sign) {
            z = x - m * PIO2_1;
            *y0 = z - m * PIO2_1T;
            *y1 = (z - *y0) - m * PIO2_1T;
            return (int)m;
        }
        z = x + m * PIO2_1;
        *y0 = z + m * PIO2_1T;
        *y1 = (z - *y0) + m * PIO2_1T;
        return -(int)m;
    }
    f_n = x * INV_PIO2 + TO_INT;
    f_n = f_n - TO_INT;
    n = (int)f_n;
    r = x - f_n * PIO2_1;
    w = f_n * PIO2_1T;
    *y0 = r - w;
    ey = (int)(m_bits(*y0) >> 52) & 0x7ff;
    ex = (int)(ix >> 20);
    if (ex - ey > 16) {
        t = r;
        w = f_n * PIO2_2;
        r = t - w;
        w = f_n * PIO2_2T - ((t - r) - w);
        *y0 = r - w;
        ey = (int)(m_bits(*y0) >> 52) & 0x7ff;
        if (ex - ey > 49) {
            t = r;
            w = f_n * PIO2_3;
            r = t - w;
            w = f_n * PIO2_3T - ((t - r) - w);
            *y0 = r - w;
        }
    }
    *y1 = (r - *y0) - w;
    return n;
}

FN double m_sin(double x, int *stop) {
    m_u32 ix = m_high(x) & 0x7fffffff;
    double y0, y1;
    int n;
    if (ix <= 0x3fe921fb) return ix < 0x3e500000 ? x : m_k_sin(x, 0.0, 0);
    if (ix >= 0x7ff00000) return x - x;
    if (ix >= 0x413921fb) { *stop = 1; return 0.0; }
    n = m_rem_pio2(x, &y0, &y1) & 3;
    if (n == 0) return m_k_sin(y0, y1, 1);
    if (n == 1) return m_k_cos(y0, y1);
    if (n == 2) return -m_k_sin(y0, y1, 1);
    return -m_k_cos(y0, y1);
}

FN double m_cos(double x, int *stop) {
    m_u32 ix = m_high(x) & 0x7fffffff;
    double y0, y1;
    int n;
    if (ix <= 0x3fe921fb) return ix < 0x3e46a09e ? 1.0 : m_k_cos(x, 0.0);
    if (ix >= 0x7ff00000) return x - x;
    if (ix >= 0x413921fb) { *stop = 1; return 0.0; }
    n = m_rem_pio2(x, &y0, &y1) & 3;
    if (n == 0) return m_k_cos(y0, y1);
    if (n == 1) return -m_k_sin(y0, y1, 1);
    if (n == 2) return -m_k_cos(y0, y1);
    return m_k_sin(y0, y1, 1);
}

/* mantra_model::binary_scale */
FN double m_binary_scale(double x) {
    double a = m_abs(x);
    int e;
    if (!m_finite(a) || a == 0.0 ||
        (a >= m_double((m_u64)(1023 - 128) << 52) && a <= m_double((m_u64)(1023 + 128) << 52)))
        return 1.0;
    if (a < m_double(0x0010000000000000ULL))
        e = (int)((m_bits(a * m_double((m_u64)(1023 + 64) << 52)) >> 52) & 0x7ff) - 1023 - 64;
    else
        e = (int)((m_bits(a) >> 52) & 0x7ff) - 1023;
    if (e < -1022) e = -1022;
    if (e > 1022) e = 1022;
    return m_double((m_u64)(e + 1023) << 52);
}
/* A power of four is one exactly where the power of two below it is one or two; two is within
 * the margin, so the scale itself decides. */
FN int m_even_scale_is_one(double x) { return m_binary_scale(x) == 1.0; }
FN int m_below_margin(double x) { return x > 0.0 && x < 1.0 && m_binary_scale(x) != 1.0; }

/* The engine's outer rules at orders zero and one. */
FN double m_sign(double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }
FN_CALLED double m_expit(double x) {
    double e = m_exp(-m_abs(x));
    return x >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}
FN double m_expit_slope(double x) {
    double e = m_exp(-m_abs(x));
    double large = 1.0 / (1.0 + e), small_ = e / (1.0 + e);
    return x >= 0.0 ? large * small_ : small_ * large;
}
FN_CALLED double m_softplus(double x) {
    /* f64::max returns the number beside a NaN; the sum is a NaN either way. */
    return (x > 0.0 ? x : 0.0) + m_log1p(m_exp(-m_abs(x)));
}
FN double m_sech_squared(double x) {
    double e = m_exp(-2.0 * m_abs(x));
    return 4.0 * e / ((1.0 + e) * (1.0 + e));
}
/* `mantra-model`'s special_functions: erf_series, erfcx_continued_fraction, erf, erfc, ln_ndtr and
 * the inverse Mills ratio, which is the slope of ln_ndtr. */
FN double m_pi(void) { return 3.141592653589793; }
FN_CALLED double m_erf_series(double x) {
    double x2 = x * x, term = x, sum = x, n = 0.0;
    for (;;) {
        n += 1.0;
        term *= 2.0 * x2 / (2.0 * n + 1.0);
        sum += term;
        if (m_abs(term) < 1e-18 * m_abs(sum) || n > 200.0) break;
    }
    return 2.0 / sqrt(m_pi()) * m_exp(-x2) * sum;
}
FN_CALLED double m_erfcx(double u) {
    double t = u;
    int k;
    for (k = 400; k >= 1; k--) t = u + 0.5 * (double)k / t;
    return 1.0 / (sqrt(m_pi()) * t);
}
FN double m_erf(double x) {
    double a = m_abs(x), value;
    if (a < 1.0) return m_erf_series(x);
    value = m_abs(1.0 - m_exp(-a * a) * m_erfcx(a));
    return m_bits(x) >> 63 ? -value : value;
}
FN double m_erf_slope(double x) { return 2.0 / sqrt(m_pi()) * m_exp(-x * x); }
FN double m_erfc(double x) {
    if (x >= 1.0) return m_exp(-x * x) * m_erfcx(x);
    if (x <= -1.0) {
        double y = -x;
        return 2.0 - m_exp(-y * y) * m_erfcx(y);
    }
    return 1.0 - m_erf_series(x);
}
FN_CALLED double m_ln_ndtr(double x) {
    const double LN_2 = 0.693147180559945309417232121458, ROOT_2 = 1.41421356237309504880168872420969808;
    double u = -x / ROOT_2;
    if (u >= 1.0) return -LN_2 - u * u + m_ln(m_erfcx(u));
    if (u > -1.0) return m_ln(0.5 * (1.0 - m_erf_series(u)));
    return m_log1p(-0.5 * m_erfc(-u));
}
FN_CALLED double m_ln_ndtr_slope(double x) {
    const double ROOT_2 = 1.41421356237309504880168872420969808;
    double u = -x / ROOT_2;
    if (u >= 1.0) return sqrt(2.0 / m_pi()) / m_erfcx(u);
    return m_exp(-0.5 * x * x - 0.5 * m_ln(2.0 * m_pi()) - m_ln_ndtr(x));
}
/* Outside its domain a rule has no value and no slope, whatever libm would return there. */
FN double m_no_value(void) { return m_double(0x7ff8000000000000ULL); }

/* libm's asin and atan (issue #480). */
FN double m_asin_r(double z) {
    const double p = z * (1.66666666666666657415e-01 + z * (-3.25565818622400915405e-01 + z * (2.01212532134862925881e-01
        + z * (-4.00555345006794114027e-02 + z * (7.91534994289814532176e-04 + z * 3.47933107596021167570e-05)))));
    const double q = 1.0 + z * (-2.40339491173441421878e+00 + z * (2.02094576023350569471e+00
        + z * (-6.88283971605453293030e-01 + z * 7.70381505559019352791e-02)));
    return p / q;
}
FN_CALLED double m_asin(double x) {
    const double pio2_hi = 1.57079632679489655800e+00, pio2_lo = 6.12323399573676603587e-17;
    const m_u32 hx = m_high(x), ix = hx & 0x7fffffff;
    double z, s, r;
    if (ix >= 0x3ff00000) {
        const m_u32 lx = (m_u32)m_bits(x);
        if (((ix - 0x3ff00000) | lx) == 0) return x * pio2_hi + m_double(0x3870000000000000ULL);
        return 0.0 / (x - x);
    }
    if (ix < 0x3fe00000) {
        if (ix >= 0x00100000 && ix < 0x3e500000) return x;
        return x + x * m_asin_r(x * x);
    }
    z = (1.0 - m_abs(x)) * 0.5;
    s = sqrt(z);
    r = m_asin_r(z);
    if (ix >= 0x3fef3333) x = pio2_hi - (2. * (s + s * r) - pio2_lo);
    else {
        const double f = m_with_low(s, 0);
        const double c = (z - f * f) / (s + f);
        x = 0.5 * pio2_hi - (2.0 * s * r - (pio2_lo - 2.0 * c) - (0.5 * pio2_hi - 2.0 * f));
    }
    return (hx >> 31) != 0 ? -x : x;
}
FN double m_atan_hi(int id) {
    switch (id) {
    case 0: return 4.63647609000806093515e-01;
    case 1: return 7.85398163397448278999e-01;
    case 2: return 9.82793723247329054082e-01;
    default: return 1.57079632679489655800e+00;
    }
}
FN double m_atan_lo(int id) {
    switch (id) {
    case 0: return 2.26987774529616870924e-17;
    case 1: return 3.06161699786838301793e-17;
    case 2: return 1.39033110312309984516e-17;
    default: return 6.12323399573676603587e-17;
    }
}
FN_CALLED double m_atan(double x) {
    m_u32 ix = m_high(x);
    const m_u32 sign = ix >> 31;
    int id;
    double z, w, s1, s2;
    ix &= 0x7fffffff;
    if (ix >= 0x44100000) {
        if (x != x) return x;
        z = m_atan_hi(3) + m_double(0x03800000ULL);
        return sign != 0 ? -z : z;
    }
    if (ix < 0x3fdc0000) {
        if (ix < 0x3e400000) return x;
        id = -1;
    } else {
        x = m_abs(x);
        if (ix < 0x3ff30000) {
            if (ix < 0x3fe60000) { x = (2. * x - 1.) / (2. + x); id = 0; }
            else { x = (x - 1.) / (x + 1.); id = 1; }
        } else if (ix < 0x40038000) { x = (x - 1.5) / (1. + 1.5 * x); id = 2; }
        else { x = -1. / x; id = 3; }
    }
    z = x * x;
    w = z * z;
    s1 = z * (3.33333333333329318027e-01 + w * (1.42857142725034663711e-01 + w * (9.09088713343650656196e-02
        + w * (6.66107313738753120669e-02 + w * (4.97687799461593236017e-02 + w * 1.62858201153657823623e-02)))));
    s2 = w * (-1.99999999998764832476e-01 + w * (-1.11111104054623557880e-01 + w * (-7.69187620504482999495e-02
        + w * (-5.83357013379057348645e-02 + w * -3.65315727442169155270e-02))));
    if (id < 0) return x - x * (s1 + s2);
    z = m_atan_hi(id) - (x * (s1 + s2) - m_atan_lo(id) - x);
    return sign != 0 ? -z : z;
}
/* `mantra-model`'s asin_outer and atan_outer at orders zero and one. */
FN double m_asin_rule(double x) { return m_abs(x) > 1.0 ? m_no_value() : m_asin(x); }
FN double m_asin_slope(double x) { return m_abs(x) > 1.0 ? m_no_value() : m_pow(1.0 - x * x, -0.5); }
FN double m_atan_slope(double x) { return 1.0 / (1.0 + x * x); }

/* An integer power as the engine's `powi` takes it: by squares, the reciprocal last. */
FN double m_powi(double a, int b) {
    const int recip = b < 0;
    unsigned int n = recip ? 0u - (unsigned int)b : (unsigned int)b;
    double r = 1.0;
    for (;;) {
        if (n & 1u) r *= a;
        n /= 2u;
        if (n == 0u) break;
        a *= a;
    }
    return recip ? 1.0 / r : r;
}
/* `mantra-model`'s special_functions: ln_gamma and polygamma, for a positive argument. */
FN_CALLED double m_lanczos(double x) {
    const double xm1 = x - 1.0;
    double a = 0.9999999999998099, t;
    a += 676.5203681218851 / (xm1 + 1.0);
    a += -1259.1392167224028 / (xm1 + 2.0);
    a += 771.3234287776531 / (xm1 + 3.0);
    a += -176.6150291621406 / (xm1 + 4.0);
    a += 12.507343278686905 / (xm1 + 5.0);
    a += -0.13857109526572012 / (xm1 + 6.0);
    a += 9.984369578019572e-6 / (xm1 + 7.0);
    a += 1.505632735149312e-7 / (xm1 + 8.0);
    t = xm1 + 7.0 + 0.5;
    return 0.5 * m_ln(2.0 * 3.141592653589793) + (xm1 + 0.5) * m_ln(t) - t + m_ln(a);
}
FN double m_ln_gamma(double x) {
    if (x > 0.0 && x < 1.0 / 256.0) return m_lanczos(1.0 + x) - m_ln(x);
    return m_lanczos(x);
}
FN double m_factorial(int n) {
    double f = 1.0;
    int i;
    for (i = 1; i <= n; i++) f *= (double)i;
    return f;
}
FN double m_bernoulli(int k) {
    switch (k) {
    case 0: return 1.0 / 6.0;
    case 1: return -1.0 / 30.0;
    case 2: return 1.0 / 42.0;
    case 3: return -1.0 / 30.0;
    case 4: return 5.0 / 66.0;
    case 5: return -691.0 / 2730.0;
    case 6: return 7.0 / 6.0;
    default: return -3617.0 / 510.0;
    }
}
FN_CALLED double m_polygamma(int n, double x) {
    const double fact_n = m_factorial(n);
    const double sign_shift = n % 2 == 0 ? -1.0 : 1.0;
    double correction = 0.0, series;
    int k;
    while (x < 20.0) {
        correction += sign_shift * fact_n / m_powi(x, n + 1);
        x += 1.0;
    }
    if (n == 0) {
        series = m_ln(x) - 1.0 / (2.0 * x);
        for (k = 0; k < 8; k++) {
            const int order = 2 * k + 2;
            series -= m_bernoulli(k) / ((double)order * m_powi(x, order));
        }
    } else {
        const double sign = (n - 1) % 2 == 0 ? 1.0 : -1.0;
        series = sign * (m_factorial(n - 1) / m_powi(x, n) + fact_n / (2.0 * m_powi(x, n + 1)));
        for (k = 0; k < 8; k++) {
            const int order = 2 * k + 2;
            series += sign * m_bernoulli(k) / m_factorial(order) * m_factorial(order + n - 1) * m_powi(x, -(order + n));
        }
    }
    return series + correction;
}
/* lgamma_outer, digamma_outer and the trigamma rule: no value at or below zero. */
FN double m_lgamma_rule(double x) { return x <= 0.0 ? m_no_value() : m_ln_gamma(x); }
FN double m_polygamma_rule(int n, double x) { return x <= 0.0 ? m_no_value() : m_polygamma(n, x); }
FN double m_sqrt_slope(double x) { return x < 0.0 ? m_no_value() : 0.5 * m_pow(x, -0.5); }
FN double m_log1p_rule(double x) { return x <= -1.0 ? m_no_value() : m_log1p(x); }
FN double m_log1p_slope(double x) { return x <= -1.0 ? m_no_value() : 1.0 / (1.0 + x); }
