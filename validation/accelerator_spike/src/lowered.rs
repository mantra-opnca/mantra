//! The device kernel's arithmetic, operation for operation, on the host: what lowering the plan to
//! one monomorphic loop buys without a device. `kernel.cu` is the other copy.

pub const NP: usize = 8;
const HALF_LOG_2PI: f64 = 0.918_938_533_204_672_8;

pub trait Scalar: Copy {
    fn leaf(v: f64, a: Option<usize>, b: Option<usize>, scale: f64) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    fn scale(self, s: f64) -> Self;
    fn shift(self, s: f64) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
}

impl Scalar for f64 {
    fn leaf(v: f64, _: Option<usize>, _: Option<usize>, _: f64) -> Self { v }
    fn add(self, o: Self) -> Self { self + o }
    fn sub(self, o: Self) -> Self { self - o }
    fn mul(self, o: Self) -> Self { self * o }
    fn div(self, o: Self) -> Self { self / o }
    fn scale(self, s: f64) -> Self { self * s }
    fn shift(self, s: f64) -> Self { self + s }
    fn exp(self) -> Self { f64::exp(self) }
    fn ln(self) -> Self { f64::ln(self) }
}

#[derive(Clone, Copy)]
pub struct Dual { pub v: f64, pub d: [f64; NP] }

impl Scalar for Dual {
    fn leaf(v: f64, a: Option<usize>, b: Option<usize>, scale: f64) -> Self {
        let mut d = [0.0; NP];
        if let Some(a) = a { d[a] = scale; }
        if let Some(b) = b { d[b] = scale; }
        Dual { v, d }
    }
    fn add(self, o: Self) -> Self { Dual { v: self.v + o.v, d: std::array::from_fn(|i| self.d[i] + o.d[i]) } }
    fn sub(self, o: Self) -> Self { Dual { v: self.v - o.v, d: std::array::from_fn(|i| self.d[i] - o.d[i]) } }
    fn mul(self, o: Self) -> Self { Dual { v: self.v * o.v, d: std::array::from_fn(|i| self.d[i] * o.v + self.v * o.d[i]) } }
    fn div(self, o: Self) -> Self { let v = self.v / o.v; Dual { v, d: std::array::from_fn(|i| (self.d[i] - v * o.d[i]) / o.v) } }
    fn scale(self, s: f64) -> Self { Dual { v: self.v * s, d: std::array::from_fn(|i| self.d[i] * s) } }
    fn shift(self, s: f64) -> Self { Dual { v: self.v + s, d: self.d } }
    fn exp(self) -> Self { let v = self.v.exp(); Dual { v, d: std::array::from_fn(|i| v * self.d[i]) } }
    fn ln(self) -> Self { Dual { v: self.v.ln(), d: std::array::from_fn(|i| self.d[i] / self.v) } }
}

pub fn subject_nll<T: Scalar>(time: &[f64], value: &[f64], kind: &[i32], eta: &[f64], par: &[f64]) -> T {
    let cl = T::leaf(par[0] + eta[0], Some(0), Some(5), 1.0).exp();
    let v = T::leaf(par[1] + eta[1], Some(1), Some(6), 1.0).exp();
    let ka = T::leaf(par[2] + eta[2], Some(2), Some(7), 1.0).exp();
    let sa = T::leaf(par[3], Some(3), None, par[3]);
    let sp = T::leaf(par[4], Some(4), None, par[4]);
    let k = cl.div(v);
    let gain = ka.div(ka.sub(k));
    let zero = T::leaf(0.0, None, None, 0.0);
    let (mut depot, mut central, mut nll) = (zero, zero, zero);
    let mut t = 0.0;
    for r in 0..time.len() {
        let dt = time[r] - t;
        if dt > 0.0 {
            let ed = ka.scale(-dt).exp();
            let ek = k.scale(-dt).exp();
            central = central.mul(ek).add(depot.mul(gain).mul(ek.sub(ed)));
            depot = depot.mul(ed);
            t = time[r];
        }
        if kind[r] == 1 {
            depot = depot.shift(value[r]);
        } else {
            let f = central.div(v);
            let sd_prop = sp.mul(f);
            let var = sa.mul(sa).add(sd_prop.mul(sd_prop));
            let res = f.scale(-1.0).shift(value[r]);
            nll = nll.add(var.ln().scale(0.5).add(res.mul(res).div(var).scale(0.5)).shift(HALF_LOG_2PI));
        }
    }
    nll
}

pub const NH: usize = NP * (NP + 1) / 2;

#[derive(Clone, Copy)]
pub struct Dual2 { pub v: f64, pub g: [f64; NP], pub h: [f64; NH] }

impl Dual2 {
    fn unary(self, f: f64, f1: f64, f2: f64) -> Self {
        let mut r = Dual2 { v: f, g: [0.0; NP], h: [0.0; NH] };
        let mut k = 0;
        for i in 0..NP {
            r.g[i] = f1 * self.g[i];
            for j in i..NP { r.h[k] = f1 * self.h[k] + f2 * self.g[i] * self.g[j]; k += 1; }
        }
        r
    }
}

impl Scalar for Dual2 {
    fn leaf(v: f64, a: Option<usize>, b: Option<usize>, scale: f64) -> Self {
        let mut r = Dual2 { v, g: [0.0; NP], h: [0.0; NH] };
        if let Some(a) = a { r.g[a] = scale; }
        if let Some(b) = b { r.g[b] = scale; }
        if let (Some(a), None) = (a, b) {
            if scale != 1.0 { let k: usize = (0..a).map(|i| NP - i).sum(); r.h[k] = scale; }
        }
        r
    }
    fn add(self, o: Self) -> Self { Dual2 { v: self.v + o.v, g: std::array::from_fn(|i| self.g[i] + o.g[i]), h: std::array::from_fn(|k| self.h[k] + o.h[k]) } }
    fn sub(self, o: Self) -> Self { Dual2 { v: self.v - o.v, g: std::array::from_fn(|i| self.g[i] - o.g[i]), h: std::array::from_fn(|k| self.h[k] - o.h[k]) } }
    fn mul(self, o: Self) -> Self {
        let mut r = Dual2 { v: self.v * o.v, g: [0.0; NP], h: [0.0; NH] };
        let mut k = 0;
        for i in 0..NP {
            r.g[i] = self.g[i] * o.v + self.v * o.g[i];
            for j in i..NP { r.h[k] = self.h[k] * o.v + self.v * o.h[k] + self.g[i] * o.g[j] + self.g[j] * o.g[i]; k += 1; }
        }
        r
    }
    fn div(self, o: Self) -> Self { let inv = 1.0 / o.v; self.mul(o.unary(inv, -inv * inv, 2.0 * inv * inv * inv)) }
    fn scale(self, s: f64) -> Self { Dual2 { v: self.v * s, g: std::array::from_fn(|i| self.g[i] * s), h: std::array::from_fn(|k| self.h[k] * s) } }
    fn shift(self, s: f64) -> Self { Dual2 { v: self.v + s, ..self } }
    fn exp(self) -> Self { let e = self.v.exp(); self.unary(e, e, e) }
    fn ln(self) -> Self { let inv = 1.0 / self.v; self.unary(self.v.ln(), inv, -inv * inv) }
}

/// `kernel.cu`'s `simulate`, operation for operation.
pub fn simulate(time: &[f64], value: &[f64], kind: &[i32], eta: &[f64], par: &[f64], eps: &[f64], pred: &mut [f64], sim: &mut [f64]) {
    let (cl, v, ka) = ((par[0] + eta[0]).exp(), (par[1] + eta[1]).exp(), (par[2] + eta[2]).exp());
    let k = cl / v;
    let gain = ka / (ka - k);
    let (mut depot, mut central, mut t, mut slot) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for r in 0..time.len() {
        let dt = time[r] - t;
        if dt > 0.0 {
            let (ed, ek) = ((ka * (-dt)).exp(), (k * (-dt)).exp());
            central = central * ek + depot * gain * (ek - ed);
            depot *= ed;
            t = time[r];
        }
        if kind[r] == 1 {
            depot += value[r];
        } else {
            let f = central / v;
            let sd_prop = par[4] * f;
            pred[slot] = f;
            sim[slot] = f + (par[3] * par[3] + sd_prop * sd_prop).sqrt() * eps[slot];
            slot += 1;
        }
    }
}
