//! Tissue partition coefficients (issue #342): supplied on a stated basis, or predicted by a named
//! method whose inputs and equations are recorded. There is no house method and no silent
//! default: a predictor that lacks an input refuses by the input's name.
//!
//! The methods, each a distinct identifier the certificate names:
//!
//! - `poulin_theil_2002`: Poulin and Theil, J Pharm Sci 91 (2002) 129. For a non-adipose tissue
//!   `Kp = [P (f_nl + 0.3 f_nph) + (f_w + 0.7 f_nph)]_t / [P (f_nl + 0.3 f_nph) + (f_w + 0.7
//!   f_nph)]_p * fu_p / fu_t` with `fu_t = 1 / (1 + 0.5 (1 - fu_p) / fu_p)`; the adipose reads
//!   `D` at pH 7.4 in place of `P` and `fu_t = 1`.
//! - `rodgers_rowland_2005`: Rodgers and Rowland, J Pharm Sci 94 (2005) 1259, moderate-to-strong
//!   bases: intracellular and extracellular water with ionization at pH 7.0 and 7.4, neutral
//!   lipid and phospholipid partition of the neutral species, and binding to acidic phospholipids
//!   with an association constant read from the blood cells (pH 7.22) through the blood-to-plasma
//!   ratio and the hematocrit.
//! - `rodgers_rowland_2006`: Rodgers and Rowland, J Pharm Sci 95 (2006) 1238, acids, neutrals and
//!   weak bases: the same water and lipid terms with the class's ionization, and binding to
//!   albumin (acids, weak bases) or lipoproteins (neutrals) with an association constant read
//!   from the plasma unbound fraction and the tissue-to-plasma protein ratio.
//!
//! Every coefficient here is tissue-to-plasma (`Kp`, total over total).

use crate::compound::{Disposition, IonizationClass, PartitionBasis, PartitionSpec};
use crate::refuse;
use crate::system::{Organ, OrganKind, PbpkSystem};
use mantra_types::math;
use mantra_types::Result;
use serde::Serialize;
use std::collections::BTreeMap;

pub const POULIN_THEIL: &str = "poulin_theil_2002";
pub const RODGERS_ROWLAND_BASES: &str = "rodgers_rowland_2005";
pub const RODGERS_ROWLAND_ACIDS: &str = "rodgers_rowland_2006";
pub const SUPPLIED: &str = "supplied";

const PH_PLASMA: f64 = 7.4;
const PH_INTRACELLULAR: f64 = 7.0;
const PH_BLOOD_CELLS: f64 = 7.22;

/// The coefficients a compound takes in the model's organs, with how they were obtained.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Partitions {
    /// The method's identifier.
    pub method: String,
    /// `Kp` (tissue over plasma) by organ.
    pub tissue_to_plasma: BTreeMap<String, f64>,
    /// What the method read, by name, for the construct map.
    pub inputs: BTreeMap<String, serde_json::Value>,
    /// Supplied coefficients of organs the model does not hold.
    pub unused: Vec<String>,
}

/// Resolves a disposition's partition coefficients for `organs` (every organ but the blood pools).
pub fn partitions(
    system: &PbpkSystem,
    disposition: &Disposition,
    organs: &[&Organ],
    what: &str,
) -> Result<Partitions> {
    match &disposition.partition {
        PartitionSpec::Supplied {
            basis,
            coefficients,
        } => {
            let mut tissue_to_plasma = BTreeMap::new();
            for organ in organs {
                let Some(value) = coefficients.get(&organ.id) else {
                    return Err(refuse(format!(
                        "{what}: no partition coefficient is supplied for organ `{}`",
                        organ.id
                    )));
                };
                let kp = match basis {
                    PartitionBasis::TissueToPlasma => *value,
                    PartitionBasis::TissueToBlood => value * disposition.blood_to_plasma_ratio,
                };
                tissue_to_plasma.insert(organ.id.clone(), kp);
            }
            let unused = coefficients
                .keys()
                .filter(|id| !organs.iter().any(|o| &o.id == *id))
                .cloned()
                .collect();
            let mut inputs = BTreeMap::new();
            inputs.insert(
                "basis".into(),
                serde_json::json!(match basis {
                    PartitionBasis::TissueToPlasma => "tissue_to_plasma",
                    PartitionBasis::TissueToBlood => "tissue_to_blood",
                }),
            );
            Ok(Partitions {
                method: SUPPLIED.into(),
                tissue_to_plasma,
                inputs,
                unused,
            })
        }
        PartitionSpec::PoulinTheil => poulin_theil(system, disposition, organs, what),
        PartitionSpec::RodgersRowland => rodgers_rowland(system, disposition, organs, what),
    }
}

fn poulin_theil(
    system: &PbpkSystem,
    disposition: &Disposition,
    organs: &[&Organ],
    what: &str,
) -> Result<Partitions> {
    let lipophilicity = disposition.lipophilicity.as_ref().ok_or_else(|| {
        refuse(format!(
            "{what}: {POULIN_THEIL} reads log P, and none is declared"
        ))
    })?;
    let plasma = system.plasma.as_ref().ok_or_else(|| {
        refuse(format!(
            "{what}: {POULIN_THEIL} reads the plasma composition, and system `{}` declares none",
            system.id
        ))
    })?;
    let p = math::powf(10.0, lipophilicity.log_p);
    let fu_p = disposition.fraction_unbound_plasma;
    let fu_t = 1.0 / (1.0 + 0.5 * (1.0 - fu_p) / fu_p);
    let plasma_term = |x: f64| {
        x * (plasma.neutral_lipids + 0.3 * plasma.neutral_phospholipids)
            + (plasma.water + 0.7 * plasma.neutral_phospholipids)
    };
    let mut tissue_to_plasma = BTreeMap::new();
    let mut inputs = BTreeMap::new();
    inputs.insert("log_p".into(), serde_json::json!(lipophilicity.log_p));
    inputs.insert("fraction_unbound_plasma".into(), serde_json::json!(fu_p));
    inputs.insert("fraction_unbound_tissue".into(), serde_json::json!(fu_t));
    for organ in organs {
        let composition = organ.composition.as_ref().ok_or_else(|| {
            refuse(format!(
                "{what}: {POULIN_THEIL} reads the composition of organ `{}`, and the system \
                 declares none",
                organ.id
            ))
        })?;
        let (x, binding) = if organ.kind == OrganKind::Adipose {
            let log_d = lipophilicity.log_d_74.ok_or_else(|| {
                refuse(format!(
                    "{what}: {POULIN_THEIL} reads log D at pH 7.4 for the adipose organ `{}`, \
                     and none is declared",
                    organ.id
                ))
            })?;
            inputs.insert("log_d_74".into(), serde_json::json!(log_d));
            (math::powf(10.0, log_d), 1.0)
        } else {
            (p, fu_p / fu_t)
        };
        let tissue_term = x
            * (composition.neutral_lipids + 0.3 * composition.neutral_phospholipids)
            + (composition.water + 0.7 * composition.neutral_phospholipids);
        let kp = tissue_term / plasma_term(x) * binding;
        check_kp(kp, &organ.id, POULIN_THEIL, what)?;
        tissue_to_plasma.insert(organ.id.clone(), kp);
    }
    Ok(Partitions {
        method: POULIN_THEIL.into(),
        tissue_to_plasma,
        inputs,
        unused: Vec::new(),
    })
}

fn rodgers_rowland(
    system: &PbpkSystem,
    disposition: &Disposition,
    organs: &[&Organ],
    what: &str,
) -> Result<Partitions> {
    let lipophilicity = disposition.lipophilicity.as_ref().ok_or_else(|| {
        refuse(format!(
            "{what}: Rodgers-Rowland reads log P, and none is declared"
        ))
    })?;
    let ionization = disposition.ionization.as_ref().ok_or_else(|| {
        refuse(format!(
            "{what}: Rodgers-Rowland reads the ionization class and pKa, and none is declared"
        ))
    })?;
    let plasma = system.plasma.as_ref().ok_or_else(|| {
        refuse(format!(
            "{what}: Rodgers-Rowland reads the plasma composition, and system `{}` declares none",
            system.id
        ))
    })?;
    let p = math::powf(10.0, lipophilicity.log_p);
    let fu_p = disposition.fraction_unbound_plasma;
    let bp = disposition.blood_to_plasma_ratio;
    let pka = ionization.pka.unwrap_or(f64::NAN);
    let lipid = |f_nl: f64, f_np: f64| p * f_nl + (0.3 * p + 0.7) * f_np;
    let mut inputs = BTreeMap::new();
    inputs.insert("log_p".into(), serde_json::json!(lipophilicity.log_p));
    inputs.insert("fraction_unbound_plasma".into(), serde_json::json!(fu_p));
    inputs.insert("blood_to_plasma_ratio".into(), serde_json::json!(bp));
    inputs.insert(
        "ionization_class".into(),
        serde_json::json!(format!("{:?}", ionization.class).to_lowercase()),
    );
    if ionization.pka.is_some() {
        inputs.insert("pka".into(), serde_json::json!(pka));
    }
    let mut tissue_to_plasma = BTreeMap::new();
    let method;
    match ionization.class {
        IonizationClass::StrongBase => {
            method = RODGERS_ROWLAND_BASES;
            let cells = system.blood_cells.as_ref().ok_or_else(|| {
                refuse(format!(
                    "{what}: {RODGERS_ROWLAND_BASES} reads the blood cells' composition, and \
                     system `{}` declares none",
                    system.id
                ))
            })?;
            let f_iw_bc = cells.intracellular_water.ok_or_else(|| {
                refuse(format!(
                    "{what}: {RODGERS_ROWLAND_BASES} reads the blood cells' intracellular water"
                ))
            })?;
            let ap_bc = cells
                .acidic_phospholipids
                .as_ref()
                .ok_or_else(|| {
                    refuse(format!(
                        "{what}: {RODGERS_ROWLAND_BASES} reads the blood cells' acidic \
                         phospholipids"
                    ))
                })?
                .in_unit("mg/g", &format!("{what} blood cells acidic_phospholipids"))?;
            let hct = system.hematocrit;
            let ion_p = 1.0 + math::powf(10.0, pka - PH_PLASMA);
            let ion_bc = 1.0 + math::powf(10.0, pka - PH_BLOOD_CELLS);
            let ion_iw = 1.0 + math::powf(10.0, pka - PH_INTRACELLULAR);
            let kpu_bc = (hct - 1.0 + bp) / (hct * fu_p);
            let ka_ap = (kpu_bc
                - ion_bc / ion_p * f_iw_bc
                - lipid(cells.neutral_lipids, cells.neutral_phospholipids) / ion_p)
                * ion_p
                / (ap_bc * math::powf(10.0, pka - PH_BLOOD_CELLS));
            if !(ka_ap.is_finite() && ka_ap > 0.0) {
                return Err(refuse(format!(
                    "{what}: {RODGERS_ROWLAND_BASES} gives a non-positive acidic phospholipid \
                     association constant ({ka_ap}) from blood-to-plasma ratio {bp}, hematocrit \
                     {hct} and fu {fu_p}: the blood cell partition is below what the water and \
                     lipids alone hold, so the method does not apply to this compound"
                )));
            }
            inputs.insert("hematocrit".into(), serde_json::json!(hct));
            inputs.insert(
                "blood_cell_partition_unbound".into(),
                serde_json::json!(kpu_bc),
            );
            inputs.insert(
                "acidic_phospholipid_association_constant".into(),
                serde_json::json!(ka_ap),
            );
            for organ in organs {
                let c = composition_for(organ, method, what)?;
                let f_ew = c.extracellular_water.ok_or_else(|| {
                    refuse(format!(
                        "{what}: {method} reads extracellular water of organ `{}`",
                        organ.id
                    ))
                })?;
                let f_iw = c.intracellular_water.ok_or_else(|| {
                    refuse(format!(
                        "{what}: {method} reads intracellular water of organ `{}`",
                        organ.id
                    ))
                })?;
                let ap_t = c
                    .acidic_phospholipids
                    .as_ref()
                    .ok_or_else(|| {
                        refuse(format!(
                            "{what}: {method} reads acidic phospholipids of organ `{}`",
                            organ.id
                        ))
                    })?
                    .in_unit(
                        "mg/g",
                        &format!("{what} organ `{}` acidic_phospholipids", organ.id),
                    )?;
                let kpu = ion_iw / ion_p * f_iw
                    + f_ew
                    + ka_ap * ap_t * math::powf(10.0, pka - PH_INTRACELLULAR) / ion_p
                    + lipid(c.neutral_lipids, c.neutral_phospholipids) / ion_p;
                let kp = kpu * fu_p;
                check_kp(kp, &organ.id, method, what)?;
                tissue_to_plasma.insert(organ.id.clone(), kp);
            }
        }
        class => {
            method = RODGERS_ROWLAND_ACIDS;
            // The fraction of the compound neutral at each pH, by class.
            let (ion_iw, ion_p): (f64, f64) = match class {
                IonizationClass::Neutral => (1.0, 1.0),
                IonizationClass::Acid => (
                    1.0 + math::powf(10.0, PH_INTRACELLULAR - pka),
                    1.0 + math::powf(10.0, PH_PLASMA - pka),
                ),
                IonizationClass::WeakBase => (
                    1.0 + math::powf(10.0, pka - PH_INTRACELLULAR),
                    1.0 + math::powf(10.0, pka - PH_PLASMA),
                ),
                IonizationClass::StrongBase => unreachable!("handled above"),
            };
            let ka_pr = 1.0 / fu_p
                - 1.0
                - lipid(plasma.neutral_lipids, plasma.neutral_phospholipids) / ion_p;
            if !(ka_pr.is_finite() && ka_pr >= 0.0) {
                return Err(refuse(format!(
                    "{what}: {method} gives a negative plasma protein binding term ({ka_pr}) from \
                     fu {fu_p} and the plasma lipids: the method does not apply to this compound"
                )));
            }
            inputs.insert(
                "plasma_protein_association_term".into(),
                serde_json::json!(ka_pr),
            );
            for organ in organs {
                let c = composition_for(organ, method, what)?;
                let f_ew = c.extracellular_water.ok_or_else(|| {
                    refuse(format!(
                        "{what}: {method} reads extracellular water of organ `{}`",
                        organ.id
                    ))
                })?;
                let f_iw = c.intracellular_water.ok_or_else(|| {
                    refuse(format!(
                        "{what}: {method} reads intracellular water of organ `{}`",
                        organ.id
                    ))
                })?;
                let protein_ratio = match class {
                    IonizationClass::Neutral => c.lipoprotein_ratio.ok_or_else(|| {
                        refuse(format!(
                            "{what}: {method} reads the lipoprotein ratio of organ `{}` for a \
                             neutral compound",
                            organ.id
                        ))
                    })?,
                    _ => c.albumin_ratio.ok_or_else(|| {
                        refuse(format!(
                            "{what}: {method} reads the albumin ratio of organ `{}` for an acid or \
                             weak base",
                            organ.id
                        ))
                    })?,
                };
                let kpu = f_ew
                    + ion_iw / ion_p * f_iw
                    + lipid(c.neutral_lipids, c.neutral_phospholipids) / ion_p
                    + ka_pr * protein_ratio;
                let kp = kpu * fu_p;
                check_kp(kp, &organ.id, method, what)?;
                tissue_to_plasma.insert(organ.id.clone(), kp);
            }
        }
    }
    Ok(Partitions {
        method: method.into(),
        tissue_to_plasma,
        inputs,
        unused: Vec::new(),
    })
}

fn composition_for<'a>(
    organ: &'a Organ,
    method: &str,
    what: &str,
) -> Result<&'a crate::system::TissueComposition> {
    organ.composition.as_ref().ok_or_else(|| {
        refuse(format!(
            "{what}: {method} reads the composition of organ `{}`, and the system declares none",
            organ.id
        ))
    })
}

fn check_kp(kp: f64, organ: &str, method: &str, what: &str) -> Result<()> {
    if !(kp.is_finite() && kp > 0.0) {
        return Err(refuse(format!(
            "{what}: {method} gives a partition coefficient of {kp} for organ `{organ}`"
        )));
    }
    Ok(())
}
