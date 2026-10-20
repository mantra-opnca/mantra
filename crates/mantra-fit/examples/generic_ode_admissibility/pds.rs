//! The production-destruction structure of each issue #14 fixture, declared by hand (issue #14,
//! phase 1). Nothing here is inferred from a model: `generic_ode`'s grammar declares no
//! decomposition, so each fixture's is written out and checked against the compiled model's own
//! right-hand side (`twin` in `prototype.rs`) at random admissible states. A decomposition that
//! agrees there is a declared twin of the model, not a second model.
//!
//! A system is `y_i' = sum_j p_ij(y) - sum_j p_ji(y) + q_i`: `p_ij >= 0` is the flow from `j` into
//! `i` and vanishes where `y_j = 0`, and `q_i >= 0` a production that depends on no state (a
//! synthesis rate or an infusion). Every eliminated amount flows into a declared accumulator
//! state, so the flows conserve the total exactly and each fixture's mass balance is a linear
//! invariant.

use mantra_types::math;
use serde_json::Value;

/// One fixture's flows at its individual parameter values.
#[derive(Debug, Clone)]
pub enum Pds {
    /// Two-compartment linear disposition `[Central, Peripheral, Eliminated]`.
    Linear2 { k10: f64, k12: f64, k21: f64 },
    /// Michaelis-Menten elimination `[Central, Eliminated]`.
    MichaelisMenten { vmax: f64, km: f64 },
    /// Hill elimination `Vmax C^h / (Km^h + C^h)`, `[Central, Eliminated]`.
    Hill { vmax: f64, km: f64, h: f64 },
    /// Power-law elimination `k C^gamma`, `[Central, Eliminated]`.
    Power { k: f64, gamma: f64 },
    /// Target-mediated disposition. The model's states are
    /// `[L, R, RL, L_eliminated, R_degraded, RL_internalized]`. Binding `L + R -> RL` takes one
    /// of each and is no pairwise flow, so the twin carries the complex twice: `RL_L`, the ligand
    /// it holds (fed by `L`, returned to `L`, internalized into `Int_L`), and `RL_R`, the target it
    /// holds (fed by `R`). The lifted state is
    /// `[L, R, RL_L, RL_R, L_eliminated, R_degraded, Int_L, Int_R]`; the flow keeps
    /// `RL_L = RL_R` and `Int_L = Int_R`, and a discretization keeps them equal only to its error.
    /// Each pairwise half conserves its own total exactly: ligand `L + RL_L + L_el + Int_L` and
    /// target `R + RL_R + R_deg + Int_R - ksyn t`.
    Tmdd {
        kel: f64,
        kon: f64,
        koff: f64,
        kint: f64,
        ksyn: f64,
        kdeg: f64,
    },
}

fn param(params: &Value, name: &str) -> f64 {
    params[name]
        .as_f64()
        .unwrap_or_else(|| panic!("parameter {name}"))
}

impl Pds {
    pub fn from_request(fixture: &str, params: &Value) -> Pds {
        match fixture {
            "linear2" | "linear2_stiff" => Pds::Linear2 {
                k10: param(params, "k10"),
                k12: param(params, "k12"),
                k21: param(params, "k21"),
            },
            "mm" => Pds::MichaelisMenten {
                vmax: param(params, "vmax"),
                km: param(params, "km"),
            },
            "hill" => Pds::Hill {
                vmax: param(params, "vmax"),
                km: param(params, "km"),
                h: param(params, "h"),
            },
            "power" => Pds::Power {
                k: param(params, "k"),
                gamma: param(params, "gamma"),
            },
            "tmdd" => Pds::Tmdd {
                kel: param(params, "kel"),
                kon: param(params, "kon"),
                koff: param(params, "koff"),
                kint: param(params, "kint"),
                ksyn: param(params, "ksyn"),
                kdeg: param(params, "kdeg"),
            },
            other => panic!("unknown fixture {other}"),
        }
    }

    /// Width of the twin's state.
    pub fn len(&self) -> usize {
        match self {
            Pds::Linear2 { .. } => 3,
            Pds::MichaelisMenten { .. } | Pds::Hill { .. } | Pds::Power { .. } => 2,
            Pds::Tmdd { .. } => 8,
        }
    }

    /// The model's compartment count.
    pub fn model_len(&self) -> usize {
        match self {
            Pds::Tmdd { .. } => 6,
            other => other.len(),
        }
    }

    /// The twin's state at a model state (the complex and the internalized amount duplicated).
    pub fn lift(&self, model: &[f64]) -> Vec<f64> {
        match self {
            Pds::Tmdd { .. } => vec![
                model[0], model[1], model[2], model[2], model[3], model[4], model[5], model[5],
            ],
            _ => model.to_vec(),
        }
    }

    /// The model state a twin state reports (`RL_L`, `Int_L` for the complex and internalized
    /// amount: the ligand side, the side an observed ligand concentration reads).
    pub fn project(&self, twin: &[f64]) -> Vec<f64> {
        match self {
            Pds::Tmdd { .. } => vec![twin[0], twin[1], twin[2], twin[4], twin[5], twin[6]],
            _ => twin.to_vec(),
        }
    }

    /// Where the twin's duplicated amounts disagree: `max(|RL_L - RL_R|, |Int_L - Int_R|)`.
    pub fn lift_gap(&self, twin: &[f64]) -> f64 {
        match self {
            Pds::Tmdd { .. } => (twin[2] - twin[3]).abs().max((twin[6] - twin[7]).abs()),
            _ => 0.0,
        }
    }

    /// Calls `flow(i, j, p_ij)` for every flow from `j` into `i` at `y` (amounts `<= 0` give none).
    pub fn flows(&self, y: &[f64], mut flow: impl FnMut(usize, usize, f64)) {
        let pos = |v: f64| v.max(0.0);
        match *self {
            Pds::Linear2 { k10, k12, k21 } => {
                flow(1, 0, k12 * pos(y[0]));
                flow(0, 1, k21 * pos(y[1]));
                flow(2, 0, k10 * pos(y[0]));
            }
            Pds::MichaelisMenten { vmax, km } => {
                let c = pos(y[0]);
                flow(1, 0, vmax * c / (km + c));
            }
            Pds::Hill { vmax, km, h } => {
                let c = pos(y[0]);
                let ch = math::powf(c, h);
                flow(1, 0, vmax * ch / (math::powf(km, h) + ch));
            }
            Pds::Power { k, gamma } => {
                flow(1, 0, k * math::powf(pos(y[0]), gamma));
            }
            Pds::Tmdd {
                kel,
                kon,
                koff,
                kint,
                kdeg,
                ..
            } => {
                let (l, r) = (pos(y[0]), pos(y[1]));
                let binding = kon * l * r;
                flow(2, 0, binding); // L -> RL_L
                flow(3, 1, binding); // R -> RL_R
                flow(0, 2, koff * pos(y[2])); // RL_L -> L
                flow(1, 3, koff * pos(y[3])); // RL_R -> R
                flow(4, 0, kel * l); // L -> L_eliminated
                flow(5, 1, kdeg * r); // R -> R_degraded
                flow(6, 2, kint * pos(y[2])); // RL_L -> Int_L
                flow(7, 3, kint * pos(y[3])); // RL_R -> Int_R
            }
        }
    }

    /// The productions that depend on no state (`ksyn`), per twin state.
    pub fn sources(&self) -> Vec<f64> {
        let mut q = vec![0.0; self.len()];
        if let Pds::Tmdd { ksyn, .. } = *self {
            q[1] = ksyn;
        }
        q
    }

    /// The twin's net right-hand side at `y`, with extra productions `infusion` (twin indexing).
    pub fn rhs(&self, y: &[f64], infusion: &[f64]) -> Vec<f64> {
        let mut out = self.sources();
        for (o, q) in out.iter_mut().zip(infusion) {
            *o += q;
        }
        self.flows(y, |i, j, p| {
            out[i] += p;
            out[j] -= p;
        });
        out
    }

    /// The twin state a model compartment is read from and dosed into (the ligand side for the
    /// complex and the internalized amount).
    pub fn twin_index(&self, model: usize) -> usize {
        match self {
            Pds::Tmdd { .. } => [0, 1, 2, 4, 5, 6][model],
            _ => model,
        }
    }
}
