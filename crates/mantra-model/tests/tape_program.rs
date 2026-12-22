//! A `generic_ode` tape as a recorded scalar program (issue #425) against the tape walk it was
//! recorded from, on every `generic_ode` package of the repository: the same bits at the point
//! recorded and at every other point whose guards hold, at value and at first order.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mantra_model::lanes::recorded::{RecordingRefusal, ScalarScratch};
use mantra_model::{load_model_package, DualNumber, ExecutableModelPlan, FirstOrderFixed};

fn packages() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut directories: Vec<_> = std::fs::read_dir(root.join("validation"))
        .unwrap()
        .map(|entry| entry.unwrap().path().join("fixtures"))
        .chain(std::iter::once(root.join("fixtures")))
        .filter(|directory| directory.is_dir())
        .collect();
    directories.sort();
    let mut paths = Vec::new();
    for directory in directories {
        let mut found: Vec<_> = std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.to_string_lossy().ends_with(".model.json"))
            .collect();
        found.sort();
        paths.extend(found);
    }
    paths
}

fn plan(path: &Path) -> Option<ExecutableModelPlan> {
    load_model_package(&std::fs::read(path).unwrap())
        .ok()?
        .package
        .compile()
        .ok()
}

/// Leaf entries of a point: positive values, as amounts, rates and volumes are, and
/// derivatives of either sign. `point` moves every entry.
fn leaves(count: usize, width: usize, salt: u64, point: u64) -> Vec<f64> {
    (0..count * (width + 1))
        .map(|index| {
            let mut state = (index as u64 + 1)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(salt.wrapping_mul(0xD1B5_4A32_D192_ED03))
                .wrapping_add(point.wrapping_mul(0x94D0_49BB_1331_11EB));
            state ^= state >> 31;
            state = state.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            state ^= state >> 29;
            let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
            if index % (width + 1) == 0 {
                0.25 + 2.5 * unit
            } else {
                unit - 0.5
            }
        })
        .collect()
}

/// The tape walk on the `f64` carrier at a point: each compartment's derivative, value then
/// derivatives, or the walk's error.
fn walked<const N: usize>(
    plan: &ExecutableModelPlan,
    fixed: &[f64],
    random: &[f64],
    state: &[f64],
) -> Option<Vec<f64>> {
    let jets = |entries: &[f64]| -> Vec<FirstOrderFixed<N>> {
        // `as_chunks::<{N + 1}>` needs an expression in a const argument, which is not stable.
        #[allow(clippy::chunks_exact_to_as_chunks)]
        entries
            .chunks_exact(N + 1)
            .map(|leaf| FirstOrderFixed {
                value: leaf[0],
                derivatives: std::array::from_fn(|coordinate| leaf[1 + coordinate]),
            })
            .collect()
    };
    let mut scratch = Vec::new();
    plan.ode_tape_forward_indexed(&jets(fixed), &jets(random), &jets(state), &mut scratch)
        .ok()?;
    Some(
        plan.ode_tape_output_slots()
            .unwrap()
            .iter()
            .flat_map(|&slot| {
                std::iter::once(DualNumber::value(&scratch[slot])).chain(scratch[slot].derivatives)
            })
            .collect(),
    )
}

/// A package's own salt, from its folder and file names: the points it is tested at do not move
/// when another package is added.
fn salt_of(path: &std::path::Path) -> u64 {
    path.iter()
        .rev()
        .take(3)
        .flat_map(|part| part.as_encoded_bytes())
        .fold(0xCBF2_9CE4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3)
        })
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[derive(Default)]
struct Tally {
    recorded: usize,
    refused: BTreeMap<String, usize>,
    points_held: usize,
    points_stopped: usize,
    operations: usize,
    guards: usize,
}

fn sweep<const N: usize>(tally: &mut Tally) {
    for path in &packages() {
        let salt = salt_of(path);
        let Some(plan) = plan(path) else { continue };
        let Some((fixed_ids, random_ids, state_ids)) = plan.ode_tape_leaf_ids() else {
            continue;
        };
        let counts = [fixed_ids.len(), random_ids.len(), state_ids.len()];
        let at = |point: u64| {
            let all = leaves(counts.iter().sum(), N, salt, point);
            let (fixed, rest) = all.split_at(counts[0] * (N + 1));
            let (random, state) = rest.split_at(counts[1] * (N + 1));
            (fixed.to_vec(), random.to_vec(), state.to_vec())
        };
        // A drawn point may lie outside a function's domain (a negative base of a power, from a
        // difference of leaves), where the walk has no value: the first inside it is recorded.
        let origin = (0..12)
            .find(|&point| {
                let (fixed, random, state) = at(point);
                walked::<N>(&plan, &fixed, &random, &state).is_some()
            })
            .unwrap_or_else(|| panic!("{}: no point inside the domain", path.display()));
        let (fixed, random, state) = at(origin);
        let (program, returned) = match plan.ode_tape_record(N, &fixed, &random, &state) {
            Ok(recorded) => recorded,
            Err(RecordingRefusal::Source(reason)) => {
                // The walk's own error at this point, or an operation not recorded: either
                // way the walk is what answers, and it gives the same refusal or a value.
                *tally.refused.entry(reason).or_default() += 1;
                continue;
            }
            Err(other) => panic!("{}: {other}", path.display()),
        };
        tally.recorded += 1;
        tally.operations += program.ops.len();
        tally.guards += program.guards();
        let expected = walked::<N>(&plan, &fixed, &random, &state)
            .unwrap_or_else(|| panic!("{}: recorded where the walk fails", path.display()));
        assert_eq!(bits(&returned), bits(&expected), "{}", path.display());
        let mut scratch = ScalarScratch::default();
        let mut outputs = vec![0.0; program.outputs.len()];
        for point in 0..12 {
            let (fixed, random, state) = at(point);
            let inputs = [&fixed[..], &random[..], &state[..]].concat();
            let expected = walked::<N>(&plan, &fixed, &random, &state);
            if program.evaluate(&inputs, &mut outputs, &mut scratch) {
                // Every guard held: the program is the walk at this point too.
                let expected = expected.unwrap_or_else(|| {
                    panic!("{}: the program ran where the walk fails", path.display())
                });
                assert_eq!(
                    bits(&outputs),
                    bits(&expected),
                    "{} at point {point}",
                    path.display()
                );
                tally.points_held += 1;
            } else {
                assert_ne!(
                    point,
                    origin,
                    "{}: stopped at its own point",
                    path.display()
                );
                tally.points_stopped += 1;
            }
        }
    }
}

#[test]
fn a_recorded_tape_is_the_tape_walk_to_the_bit() {
    for (width, tally) in [
        (0, {
            let mut tally = Tally::default();
            sweep::<0>(&mut tally);
            tally
        }),
        (3, {
            let mut tally = Tally::default();
            sweep::<3>(&mut tally);
            tally
        }),
        (7, {
            let mut tally = Tally::default();
            sweep::<7>(&mut tally);
            tally
        }),
    ] {
        println!(
            "width {width}: {} tapes recorded ({} operations, {} guards), {} points equal, {} \
             stopped by a guard; refused: {:?}",
            tally.recorded,
            tally.operations,
            tally.guards,
            tally.points_held,
            tally.points_stopped,
            tally.refused
        );
        // Every `generic_ode` package of the repository records: a tape operation with no
        // recorded form would show here as a refusal.
        assert!(tally.refused.is_empty(), "refused: {:?}", tally.refused);
        // Floors, so that a sweep that found no package, or stopped everywhere, fails.
        assert!(tally.recorded >= 105, "{} tapes recorded", tally.recorded);
        assert!(
            tally.points_held >= 1_200,
            "{} points equal",
            tally.points_held
        );
    }
}
