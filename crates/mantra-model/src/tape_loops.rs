//! A `generic_ode` tape recorded over representative theta-typed coordinates (issue #425).
//!
//! [`crate::record_tape_higher_order`] writes one formula per entry, so its program grows with
//! the theta-typed coordinates, and with the square of a network's weights where the tape calls
//! one. This module records the same walk over carriers with one representative per *class* of
//! coordinates (two of one class where a carrier keeps slots of two theta-typed coordinates), says
//! where each entry of the representatives stands in the full carriers for every member, and has
//! [`looped::fold`] write the program as loops over the members (`lanes::looped`, which states why
//! its bits are the walk's).
//!
//! **Which walk.** A solve on theta-linear third-order carriers evaluates a network call in one
//! fused step ([`NetworkFusion`]); every other carrier walks the call's operations. The caller
//! names the one its solve takes ([`TapeWalk::pattern`]), and the recording takes that one: the
//! fused step is recorded from the source the walk runs (`network_fusion::recorded_sweeps`), the
//! call's own operations are left out, and its weights are handed over as numbers rather than as
//! carriers of `O(p)` entries each.
//!
//! **Classes.** The walk treats every theta-typed coordinate alike. A fused step does not: it adds
//! to a coordinate one term for each weight slot that moves along it. Coordinates with the same
//! number of slots in each call are one class. No class stands for another: adding a term that is
//! zero is not adding no term (`-0.0 + 0.0` is `0.0`).

use std::cell::RefCell;
use std::collections::BTreeMap;

use mantra_types::{MantraError, Result};

use crate::higher_order_dual::RecordedHigherOrderTapeJet;
use crate::lanes::looped::{
    self, Area, Entry, LoopedProgram, Place, Reduced, LOOP_ITERATION, PAIR_FIRST, PAIR_SECOND,
};
use crate::lanes::recorded::{record, refuse_recording, Recorded, RecordingRefusal};
use crate::network_fusion::{self, FusedPattern, RecordedJet2};
use crate::tensor::{retained_indices_order3, retained_indices_order4, tensor2_offset, Grading};
use crate::{
    execute_tape_ops_in_range, DualNumber, GenericOdeTape, HigherOrderDual, HigherOrderShape,
    LiteralShapes, NetworkFusion, TapeLeaves, TapeOp,
};

/// The walk one solve takes over a tape's network calls, as a program of it is keyed and fed
/// (issue #425): built once per solve, from the leaves that do not change within it.
#[derive(Debug, Clone)]
pub struct TapeWalk {
    /// Which weights a fused step reads and along which coordinates they move; `None` where every
    /// operation is walked.
    pub pattern: Option<FusedPattern>,
    /// The fused weights' numbers, which follow the leaves' entries in a program's inputs.
    pub numbers: Vec<f64>,
    /// Per fixed leaf, whether the walk reads its carrier: a weight only a fused step reads is
    /// among `numbers` instead.
    pub reads: Vec<bool>,
}

impl TapeWalk {
    pub(crate) fn of(tape: &GenericOdeTape, fixed: &[&HigherOrderDual]) -> Self {
        let mut fusion = NetworkFusion::new();
        fusion.prepare(&tape.network_calls, tape.ops.len(), |_, index| {
            fixed.get(index).copied()
        });
        match fusion.pattern() {
            None => Self {
                pattern: None,
                numbers: Vec::new(),
                reads: vec![true; tape.fixed_leaves.len()],
            },
            Some((pattern, numbers)) => Self {
                reads: reads(tape, &pattern),
                pattern: Some(pattern),
                numbers,
            },
        }
    }
}

/// Per op of `tape`, `1 + ` the fused call that does not run it, or 0.
fn skipped_by(tape: &GenericOdeTape, pattern: &FusedPattern) -> Vec<usize> {
    let mut by = vec![0; tape.ops.len()];
    for (index, (call, fused)) in tape.network_calls.iter().zip(&pattern.calls).enumerate() {
        if fused.is_some() {
            for &slot in &call.skipped {
                by[slot] = index + 1;
            }
        }
    }
    by
}

fn reads(tape: &GenericOdeTape, pattern: &FusedPattern) -> Vec<bool> {
    let skipped = skipped_by(tape, pattern);
    let mut reads = vec![false; tape.fixed_leaves.len()];
    for (op, by) in tape.ops.iter().zip(&skipped) {
        if let (TapeOp::Fixed(_, index), 0) = (op, by) {
            reads[*index] = true;
        }
    }
    reads
}

/// The multi-indices of a carrier's entries, in the order [`HigherOrderDual::push_entries`] writes
/// them.
fn entry_indices(shape: &HigherOrderShape) -> Vec<Vec<usize>> {
    let n = shape.dimension;
    let mut indices = vec![Vec::new()];
    indices.extend((0..n).map(|i| vec![i]));
    for i in 0..n {
        for j in 0..n {
            if tensor2_offset(i, j, n, shape.d2_theta).is_some() {
                indices.push(vec![i, j]);
            }
        }
    }
    let mut packed = |tuples: Vec<Vec<usize>>, grading: Grading| {
        let first = indices.len();
        indices.resize(first + tuples.len(), Vec::new());
        for tuple in tuples {
            let at = grading.packed_offset(&tuple, n);
            indices[first + at] = tuple;
        }
    };
    packed(
        retained_indices_order3(n, shape.d3_grading)
            .iter()
            .map(|index| index.to_vec())
            .collect(),
        shape.d3_grading,
    );
    if shape.max_order >= 4 {
        packed(
            retained_indices_order4(n, shape.d4_grading)
                .iter()
                .map(|index| index.to_vec())
                .collect(),
            shape.d4_grading,
        );
    }
    indices
}

/// Where the entry of multi-index `index` (sorted from order three) is among a carrier's.
fn entry_offset(shape: &HigherOrderShape, index: &[usize]) -> Option<usize> {
    let n = shape.dimension;
    let d2 = 1 + n;
    let d3 = d2 + n * n - shape.d2_theta * shape.d2_theta;
    let packed = |grading: &Grading| {
        (grading.theta_count() == 0 || grading.retains(index))
            .then(|| grading.packed_offset(index, n))
    };
    match index {
        [] => Some(0),
        [i] => Some(1 + i),
        [i, j] => tensor2_offset(*i, *j, n, shape.d2_theta).map(|at| d2 + at),
        [_, _, _] => packed(&shape.d3_grading).map(|at| d3 + at),
        _ => packed(&shape.d4_grading).map(|at| d3 + shape.d3_grading.packed_len(n, 3) + at),
    }
}

/// `t (t + 1) / 2`: a packed tensor's rank of a coordinate in second place.
fn triangular(t: usize) -> usize {
    t * (t + 1) / 2
}

/// The columns of a loop over the coordinates `members`, past which a class adds its own: the
/// iteration, the coordinate and its [`triangular`] number.
const MEMBER: usize = LOOP_ITERATION + 1;
const MEMBER_TRIANGULAR: usize = MEMBER + 1;

/// The columns of the loop over pairs: the two coordinates as iterations of the loop over
/// coordinates (which are the coordinates themselves), then their triangular numbers.
const PAIR_FIRST_TRIANGULAR: usize = PAIR_SECOND + 1;
const PAIR_SECOND_TRIANGULAR: usize = PAIR_FIRST_TRIANGULAR + 1;

fn member_columns(members: &[usize]) -> Vec<Vec<u32>> {
    vec![
        (0..members.len() as u32).collect(),
        members.iter().map(|&t| t as u32).collect(),
        members.iter().map(|&t| triangular(t) as u32).collect(),
    ]
}

/// The representatives of a recording and what they stand for.
struct Representatives {
    /// The full carriers' theta-typed coordinates.
    theta: usize,
    /// Per class, its coordinates.
    classes: Vec<Vec<usize>>,
    /// Whether the one class has two representatives.
    paired: bool,
}

impl Representatives {
    fn count(&self) -> usize {
        if self.paired {
            2
        } else {
            self.classes.len()
        }
    }

    /// The width of a carrier of `dimension` coordinates over the representatives.
    fn width(&self, dimension: usize) -> usize {
        dimension - self.theta + self.count()
    }

    /// `shape` over the representatives.
    fn reduced(&self, shape: &HigherOrderShape) -> HigherOrderShape {
        let grading = |grading: Grading| {
            if grading.theta_count() == 0 {
                grading
            } else {
                grading.with_theta_count(self.count())
            }
        };
        HigherOrderShape {
            dimension: self.width(shape.dimension),
            max_order: shape.max_order,
            d2_theta: if shape.d2_theta == 0 { 0 } else { self.count() },
            d3_grading: grading(shape.d3_grading),
            d4_grading: grading(shape.d4_grading),
        }
    }

    /// The shape over every coordinate of a carrier whose shape over the representatives is
    /// `shape`: [`Self::reduced`] undone.
    fn restored(&self, shape: &HigherOrderShape) -> HigherOrderShape {
        let grading = |grading: Grading| {
            if grading.theta_count() == 0 {
                grading
            } else {
                grading.with_theta_count(self.theta)
            }
        };
        HigherOrderShape {
            dimension: shape.dimension - self.count() + self.theta,
            max_order: shape.max_order,
            d2_theta: if shape.d2_theta == 0 { 0 } else { self.theta },
            d3_grading: grading(shape.d3_grading),
            d4_grading: grading(shape.d4_grading),
        }
    }

    /// The entries of a carrier of full shape `shape` whose first entry is number `first` of
    /// `area`, over the representatives.
    fn entries(
        &self,
        shape: &HigherOrderShape,
        area: Area,
        first: usize,
    ) -> std::result::Result<Vec<Entry>, String> {
        let representatives = self.count();
        let indices = entry_indices(&self.reduced(shape));
        let positions: BTreeMap<Vec<usize>, usize> = indices
            .iter()
            .enumerate()
            .map(|(position, index)| (index.clone(), position))
            .collect();
        indices
            .iter()
            .map(|index| {
                let on = index
                    .iter()
                    .filter(|&&i| i < representatives)
                    .fold(0u64, |on, &i| on | 1 << i);
                // The full carrier's position with the representatives standing for `at`.
                let offset = |at: &dyn Fn(usize) -> usize| {
                    let full: Vec<usize> = index
                        .iter()
                        .map(|&i| {
                            if i < representatives {
                                at(i)
                            } else {
                                i - representatives + self.theta
                            }
                        })
                        .collect();
                    entry_offset(shape, &full)
                        .ok_or("a carrier keeps a slot over the representatives alone")
                };
                let place = match on.count_ones() {
                    0 => Place::fixed(area, first + offset(&|_| unreachable!())?),
                    1 => {
                        let class = if self.paired {
                            0
                        } else {
                            on.trailing_zeros() as usize
                        };
                        let members = &self.classes[class];
                        let of = |t: usize| offset(&|_| t);
                        let (base, linear, square) = fit(&of, self.theta)?;
                        let place = Place {
                            area,
                            base: first + base,
                            strides: strides([(MEMBER, linear), (MEMBER_TRIANGULAR, square)]),
                        };
                        let columns = member_columns(members);
                        for (iteration, &t) in members.iter().enumerate() {
                            if place.at(&columns, iteration) != first + of(t)? {
                                return Err(not_stepped(shape, index));
                            }
                        }
                        place
                    }
                    2 if self.paired => {
                        let of = |a: usize, b: usize| offset(&|i| if i == 0 { a } else { b });
                        // `a < b` throughout, so each coordinate is stepped with the other held
                        // clear of it.
                        let last = self.theta - 1;
                        let (at_second, linear, square) = fit(&|a| of(a, last), last)?;
                        let (_, second_linear, second_square) =
                            fit(&|b| of(0, b + 1), self.theta - 1).map(
                                |(base, linear, square)| {
                                    // In `b + 1`: `tri(b + 1) = tri(b) + b + 1`.
                                    (base, linear - square, square)
                                },
                            )?;
                        let base = at_second as i64
                            - second_linear * last as i64
                            - second_square * triangular(last) as i64;
                        let place = Place {
                            area,
                            base: usize::try_from(first as i64 + base)
                                .map_err(|_| not_stepped(shape, index))?,
                            strides: strides([
                                (PAIR_FIRST, linear),
                                (PAIR_FIRST_TRIANGULAR, square),
                                (PAIR_SECOND, second_linear),
                                (PAIR_SECOND_TRIANGULAR, second_square),
                            ]),
                        };
                        // Every pair of a small carrier; of a large one, those that touch its
                        // edges.
                        for b in 1..self.theta {
                            for a in 0..b {
                                if self.theta > 48 && a > 1 && b + 1 != self.theta && a + 1 != b {
                                    continue;
                                }
                                let columns =
                                    [a, b, triangular(a), triangular(b)].map(|v| vec![v as u32]);
                                if place.at(&columns, 0) != first + of(a, b)? {
                                    return Err(not_stepped(shape, index));
                                }
                            }
                        }
                        place
                    }
                    _ => return Err("a carrier keeps slots of too many coordinates".into()),
                };
                // The second representative alone repeats the first.
                let counterpart = (self.paired && on == 2).then(|| {
                    let same: Vec<usize> =
                        index.iter().map(|&i| if i == 1 { 0 } else { i }).collect();
                    positions[&same]
                });
                Ok(Entry {
                    on,
                    place,
                    counterpart,
                })
            })
            .collect()
    }
}

/// `(base, linear, square)` with `of(t) = base + linear t + square tri(t)` for `t < count`.
fn fit(
    of: &dyn Fn(usize) -> std::result::Result<usize, &'static str>,
    count: usize,
) -> std::result::Result<(usize, i64, i64), String> {
    let base = of(0)?;
    if count < 2 {
        return Ok((base, 0, 0));
    }
    let step = of(1)? as i64 - base as i64;
    let square = if count < 3 {
        0
    } else {
        of(2)? as i64 - of(1)? as i64 - step
    };
    Ok((base, step - square, square))
}

fn not_stepped(shape: &HigherOrderShape, index: &[usize]) -> String {
    format!(
        "the position of entry {index:?} of a carrier of shape {shape:?} is not one a loop steps"
    )
}

fn strides<const K: usize>(of: [(usize, i64); K]) -> Vec<(usize, usize)> {
    of.into_iter()
        .filter(|(_, stride)| *stride != 0)
        // A carrier's positions grow with each coordinate; a negative stride would be caught by
        // the check of every position.
        .map(|(column, stride)| (column, usize::try_from(stride).unwrap_or(usize::MAX >> 32)))
        .collect()
}

/// A fused call as its recording reads it.
struct FusedCall<'a> {
    call: &'a network_fusion::TapeNetworkCall,
    /// The program's inputs that hold the weights' values.
    values: std::ops::Range<usize>,
    /// Per representative, the inputs that hold the derivatives of the weights it moves along,
    /// and the columns of its loop with their numbers and their slots.
    along: Vec<Vec<Along>>,
    /// Where the outputs' derivatives with respect to the slots are published in the workspace:
    /// the first position per output.
    published: Vec<usize>,
}

struct Along {
    input: usize,
    slot: usize,
    slot_column: usize,
}

/// What a recorded fused step adds to the program's inputs and hands over by index.
#[derive(Default)]
struct Families {
    inputs: Vec<Entry>,
    published: Vec<(u32, usize)>,
}

/// The program of `tape` over leaves of `shapes` (every fixed leaf the walk reads, the random
/// effects and the states, in [`crate::ExecutableModelPlan::ode_tape_leaf_ids`]'s order), whose
/// entries and then `pattern`'s numbers are `inputs`, under `literals`; and the shapes of the
/// compartments' derivatives.
pub(crate) fn record_looped(
    tape: &GenericOdeTape,
    literals: &LiteralShapes,
    pattern: Option<&FusedPattern>,
    shapes: &[HigherOrderShape],
    inputs: &[f64],
) -> std::result::Result<(LoopedProgram, Vec<HigherOrderShape>), RecordingRefusal> {
    let refused = |reason: String| RecordingRefusal::Source(reason);
    let reads = pattern.map_or_else(
        || vec![true; tape.fixed_leaves.len()],
        |pattern| reads(tape, pattern),
    );
    let fixed_read = reads.iter().filter(|read| **read).count();
    let leaves = fixed_read + tape.random_leaves.len() + tape.state_leaves.len();
    let entries: usize = shapes.iter().map(HigherOrderShape::entries).sum();
    if shapes.len() != leaves || inputs.len() < entries {
        return Err(refused(format!(
            "{} leaves of {} entries were given where the tape reads {leaves} leaves",
            shapes.len(),
            inputs.len(),
        )));
    }
    let representatives = representatives(shapes, literals, pattern).map_err(&refused)?;
    let count = representatives.count();
    let theta = representatives.theta;
    let full = shapes.first().map_or(0, |shape| shape.dimension);
    let dimension = representatives.width(full);
    if literals.lists(full - theta) || shapes.iter().any(|shape| shape.dimension != full) {
        return Err(refused("the tape's leaves differ in width".into()));
    }

    // The leaves' entries.
    let mut reduced_inputs: Vec<Entry> = Vec::new();
    let mut at: Vec<usize> = Vec::new();
    let mut first = 0;
    let mut held: Vec<(HigherOrderShape, Vec<Entry>)> = Vec::new();
    for shape in shapes {
        if !held.iter().any(|(known, _)| known == shape) {
            let entries = representatives
                .entries(shape, Area::Input, 0)
                .map_err(&refused)?;
            held.push((*shape, entries));
        }
        let of_shape = &held
            .iter()
            .find(|(known, _)| known == shape)
            .expect("inserted above")
            .1;
        let start = reduced_inputs.len();
        for entry in of_shape {
            let mut entry = entry.clone();
            entry.place.base += first;
            entry.counterpart = entry.counterpart.map(|same| start + same);
            at.push(
                entry
                    .place
                    .at(&first_iteration(&representatives, entry.on), 0),
            );
            reduced_inputs.push(entry);
        }
        first += shape.entries();
    }
    let leaf_entries = reduced_inputs.len();

    // The fused calls' numbers.
    let mut loops: Vec<Vec<Vec<u32>>> = representatives
        .classes
        .iter()
        .map(|members| member_columns(members))
        .collect();
    let mut workspace = 0;
    let mut calls: Vec<Option<FusedCall>> = tape.network_calls.iter().map(|_| None).collect();
    if let Some(pattern) = pattern {
        let q = full - theta;
        for (index, (call, slots)) in tape.network_calls.iter().zip(&pattern.calls).enumerate() {
            let Some(slots) = slots else { continue };
            let start = reduced_inputs.len();
            for s in 0..slots.len() {
                at.push(first + s);
                reduced_inputs.push(Entry {
                    on: 0,
                    place: Place::fixed(Area::Input, first + s),
                    counterpart: None,
                });
            }
            first += slots.len();
            // Per coordinate, the slots that move along it, each with its number's position.
            let mut moving: Vec<Vec<(usize, usize)>> = vec![Vec::new(); theta];
            let mut number = 0;
            for (s, coordinates) in slots.iter().enumerate() {
                for &t in coordinates {
                    moving[t as usize].push((s, number));
                    number += 1;
                }
            }
            let mut along = Vec::with_capacity(count);
            for (class, members) in representatives.classes.iter().enumerate() {
                let mut of_class = Vec::new();
                for (occurrence, &(slot, number)) in moving[members[0]].iter().enumerate() {
                    let slot_column = loops[class].len();
                    for which in [0, 1] {
                        loops[class].push(
                            members
                                .iter()
                                .map(|&t| {
                                    let (slot, number) = moving[t][occurrence];
                                    [slot, number][which] as u32
                                })
                                .collect(),
                        );
                    }
                    at.push(first + number);
                    of_class.push(Along {
                        input: reduced_inputs.len(),
                        slot,
                        slot_column,
                    });
                    reduced_inputs.push(Entry {
                        on: 1 << class,
                        place: Place {
                            area: Area::Input,
                            base: first,
                            strides: vec![(slot_column + 1, 1)],
                        },
                        counterpart: None,
                    });
                }
                along.push(of_class);
            }
            first += number;
            let published = call
                .outputs
                .iter()
                .map(|_| {
                    let base = workspace;
                    workspace += slots.len() * (1 + q + q * q);
                    base
                })
                .collect();
            calls[index] = Some(FusedCall {
                call,
                values: start..start + slots.len(),
                along,
                published,
            });
        }
    }
    if first != inputs.len() {
        return Err(refused(format!(
            "{} numbers were given where the tape reads {first}",
            inputs.len()
        )));
    }

    let skipped = pattern.map(|pattern| skipped_by(tape, pattern));
    let families = RefCell::new(Families::default());
    let returned: RefCell<Vec<HigherOrderShape>> = RefCell::new(Vec::new());
    let recorded_at: Vec<f64> = at.iter().map(|&position| inputs[position]).collect();
    let next_input = reduced_inputs.len();
    let (program, _) = literals.reduced(theta, count).install(|| {
        record(&recorded_at, |numbers: &[Recorded]| {
            let mut next = 0;
            let mut leaves = shapes.iter().map(|shape| {
                let shape = representatives.reduced(shape);
                let leaf = RecordedHigherOrderTapeJet(HigherOrderDual::from_entries(
                    &shape,
                    &numbers[next..],
                ));
                next += shape.entries();
                leaf
            });
            let fixed: Vec<_> = reads
                .iter()
                .map(|&read| {
                    if read {
                        leaves.next().expect("counted above")
                    } else {
                        // Read by a fused step alone, which reads its numbers.
                        <RecordedHigherOrderTapeJet as DualNumber>::constant(f64::NAN, 0)
                    }
                })
                .collect();
            let [random, state] = [tape.random_leaves.len(), tape.state_leaves.len()]
                .map(|count| leaves.by_ref().take(count).collect::<Vec<_>>());
            let mut scratch =
                vec![<RecordedHigherOrderTapeJet as DualNumber>::constant(0.0, 0); tape.ops.len()];
            let walked = execute_tape_ops_in_range(
                &tape.ops,
                &tape.select_branch_starts,
                0..tape.ops.len(),
                None,
                dimension,
                TapeLeaves::Slices {
                    fixed: &fixed,
                    random: &random,
                    state: &state,
                },
                &mut scratch,
                &mut |slot, scratch: &mut [RecordedHigherOrderTapeJet]| {
                    let by = skipped.as_ref().map_or(0, |skipped| skipped[slot]);
                    if by == 0 {
                        return Ok(false);
                    }
                    let fused = calls[by - 1].as_ref().expect("skipped by a fused call");
                    if slot == fused.call.trigger {
                        fused_step(
                            fused,
                            numbers,
                            next_input,
                            count,
                            scratch,
                            &mut families.borrow_mut(),
                        )?;
                    }
                    Ok(true)
                },
            );
            if let Err(error) = walked {
                refuse_recording(error.to_string());
                return Vec::new();
            }
            let mut out = Vec::new();
            let mut shapes = Vec::new();
            for &slot in &tape.output_slot {
                shapes.push(scratch[slot].0.shape());
                scratch[slot].0.push_entries(&mut out);
            }
            *returned.borrow_mut() = shapes;
            out
        })
    })?;
    debug_assert!(leaf_entries <= next_input);
    let families = families.into_inner();
    reduced_inputs.extend(families.inputs);
    let returned: Vec<HigherOrderShape> = returned
        .into_inner()
        .iter()
        .map(|shape| representatives.restored(shape))
        .collect();
    let mut outputs: Vec<Entry> = Vec::new();
    let mut full_outputs = 0;
    for shape in &returned {
        let start = outputs.len();
        outputs.extend(
            representatives
                .entries(shape, Area::Output, full_outputs)
                .map_err(&refused)?
                .into_iter()
                .map(|mut entry| {
                    entry.counterpart = entry.counterpart.map(|same| start + same);
                    entry
                }),
        );
        full_outputs += shape.entries();
    }
    let pairs = representatives.paired.then(|| {
        let mut columns = vec![Vec::new(); 4];
        for b in 1..theta {
            for a in 0..b {
                for (column, value) in columns.iter_mut().zip([a, b, triangular(a), triangular(b)])
                {
                    column.push(value as u32);
                }
            }
        }
        columns
    });
    let reduced = Reduced {
        program,
        inputs: reduced_inputs,
        outputs,
        loops,
        pairs,
        published: families.published,
        workspace,
        full_inputs: inputs.len(),
        full_outputs,
    };
    looped::fold(&reduced)
        .map(|program| (program, returned))
        .map_err(refused)
}

/// The columns at the members the representatives of `on` are recorded at.
fn first_iteration(representatives: &Representatives, on: u64) -> Vec<Vec<u32>> {
    let columns = |values: &[usize]| values.iter().map(|&v| vec![v as u32]).collect();
    match (on, representatives.paired) {
        (0, _) => Vec::new(),
        (1, true) => columns(&[0, 0, 0]),
        (2, true) => columns(&[1, 1, triangular(1)]),
        (_, true) => columns(&[0, 1, 0, triangular(1)]),
        (on, false) => {
            let t = representatives.classes[on.trailing_zeros() as usize][0];
            columns(&[0, t, triangular(t)])
        }
    }
}

/// The classes of a tape's theta-typed coordinates, or why it has no loops.
fn representatives(
    shapes: &[HigherOrderShape],
    literals: &LiteralShapes,
    pattern: Option<&FusedPattern>,
) -> std::result::Result<Representatives, String> {
    let dimension = shapes.first().map_or(0, |shape| shape.dimension);
    let theta = shapes
        .iter()
        .flat_map(|shape| {
            [
                shape.d2_theta,
                shape.d3_grading.theta_count(),
                shape.d4_grading.theta_count(),
            ]
        })
        .chain(literals.theta_of(dimension))
        .find(|&theta| theta != 0)
        .ok_or("the tape's carriers mark no theta-typed coordinate")?;
    if theta > dimension {
        return Err("the tape's carriers are narrower than their theta-typed coordinates".into());
    }
    let linear = shapes.iter().all(|shape| {
        shape.d2_theta == theta
            && shape.max_order == 3
            && shape.d3_grading == Grading::gradient(theta)
    });
    if linear {
        let mut classes: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
        let mut signatures = vec![Vec::new(); theta];
        for slots in pattern
            .iter()
            .flat_map(|pattern| pattern.calls.iter().flatten())
        {
            let mut counts = vec![0; theta];
            for &t in slots.iter().flatten() {
                counts[t as usize] += 1;
            }
            for (signature, count) in signatures.iter_mut().zip(counts) {
                signature.push(count);
            }
        }
        for (t, signature) in signatures.into_iter().enumerate() {
            classes.entry(signature).or_default().push(t);
        }
        if classes.len() > 64 {
            return Err("the weights are shared in more than 64 ways".into());
        }
        return Ok(Representatives {
            theta,
            classes: classes.into_values().collect(),
            paired: false,
        });
    }
    if let Some(dense) = shapes.iter().find(|shape| {
        shape.d2_theta == 0
            && shape.d3_grading.theta_count() == 0
            && shape.d4_grading.theta_count() == 0
    }) {
        return Err(format!(
            "a constant leaf is a dense carrier of order {} beside leaves graded over {theta} \
             coordinates (the caller installs no literal shapes)",
            dense.max_order
        ));
    }
    if pattern.is_some() {
        return Err("a fused call's leaves are not all theta-linear".into());
    }
    if theta < 2 {
        return Err("one theta-typed coordinate has no pairs to loop over".into());
    }
    Ok(Representatives {
        theta,
        classes: vec![(0..theta).collect()],
        paired: true,
    })
}

/// The recorded fused step of one call ([`network_fusion`]): writes every output the tape reads.
fn fused_step(
    fused: &FusedCall,
    numbers: &[Recorded],
    first_family: usize,
    theta: usize,
    scratch: &mut [RecordedHigherOrderTapeJet],
    families: &mut Families,
) -> Result<()> {
    let coordinates: Vec<&HigherOrderDual<Recorded>> = fused
        .call
        .coordinates
        .iter()
        .map(|&slot| &scratch[slot].0)
        .collect();
    let (outputs, by_weight, by_input) = network_fusion::recorded_sweeps(
        &fused.call.network,
        &coordinates,
        &numbers[fused.values.clone()],
        theta,
    )?;
    let mut written = Vec::with_capacity(outputs.len());
    for (k, base) in outputs.iter().enumerate() {
        if fused.call.outputs[k].is_none() {
            continue;
        }
        let width = by_weight[k].first().map_or(0, |jet| jet.entries.len());
        for (slot, jet) in by_weight[k].iter().enumerate() {
            for (e, number) in jet.entries.iter().enumerate() {
                families
                    .published
                    .push((number.position(), fused.published[k] + slot * width + e));
            }
        }
        // The derivatives with respect to the slots a representative stands for, read by index.
        let mut moved: Vec<(usize, Recorded, RecordedJet2)> = Vec::new();
        for (class, along) in fused.along.iter().enumerate() {
            for along in along {
                let jet = &by_weight[k][along.slot];
                let entries = jet
                    .entries
                    .iter()
                    .enumerate()
                    .map(|(e, number)| {
                        let index = first_family + families.inputs.len();
                        families.inputs.push(Entry {
                            on: 1 << class,
                            place: Place {
                                area: Area::Workspace,
                                base: fused.published[k] + e,
                                strides: vec![(along.slot_column, width)],
                            },
                            counterpart: None,
                        });
                        number.read_as_input(index as u32)
                    })
                    .collect();
                moved.push((
                    class,
                    numbers[along.input],
                    RecordedJet2 { q: jet.q, entries },
                ));
            }
        }
        written.push((
            k,
            network_fusion::recorded_output(
                &coordinates,
                base,
                &by_input[k],
                moved.iter().map(|(t, c, jet)| (*t, *c, jet)),
                theta,
            ),
        ));
    }
    for (k, value) in written {
        let slot = fused.call.outputs[k].ok_or_else(|| {
            MantraError::Numerical("a fused output the tape does not read was written".into())
        })?;
        scratch[slot] = RecordedHigherOrderTapeJet(value);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::looped::LoopedScratch;
    use crate::network_fusion::tests::{hybrid, plan_of, shared, varied};
    use crate::{literal_shapes, with_graded_literals, ExecutableModelPlan, GradingPolicy};

    /// Numbers of both signs and several magnitudes, none repeated.
    struct Numbers(f64);

    impl Numbers {
        fn next(&mut self) -> f64 {
            self.0 += 0.137;
            crate::math::sin(self.0 * 5.71)
        }
    }

    fn shape_of(policy: GradingPolicy, n: usize, theta: usize) -> HigherOrderShape {
        let order = if policy == GradingPolicy::Hessian {
            4
        } else {
            3
        };
        HigherOrderShape {
            dimension: n,
            max_order: order,
            d2_theta: policy.tensor2_theta(theta),
            d3_grading: policy.tensor3_grading(theta),
            d4_grading: policy.tensor4_grading(theta),
        }
    }

    fn filled(shape: &HigherOrderShape, value: f64, numbers: &mut Numbers) -> HigherOrderDual {
        let mut entries: Vec<f64> = (0..shape.entries()).map(|_| numbers.next()).collect();
        entries[0] = value;
        let mut dual = HigherOrderDual::from_entries(shape, &entries);
        // A dense `d2` is symmetric.
        for i in 0..shape.dimension {
            for j in dual.d2.first_column_from(i).max(i)..shape.dimension {
                let entry = dual.d2.get(i, j);
                dual.d2.set_symmetric(i, j, entry);
            }
        }
        dual
    }

    struct Leaves {
        fixed: Vec<HigherOrderDual>,
        random: Vec<HigherOrderDual>,
        state: Vec<HigherOrderDual>,
    }

    fn leaves(
        plan: &ExecutableModelPlan,
        policy: GradingPolicy,
        seeded: bool,
        numbers: &mut Numbers,
    ) -> Leaves {
        let (fixed, random, state) = plan.ode_tape_leaf_ids().unwrap();
        let theta = plan.fixed_parameter_ids.len();
        let n = theta + plan.eta_dimension();
        let shape = shape_of(policy, n, theta);
        Leaves {
            fixed: fixed
                .iter()
                .map(
                    |id| match plan.fixed_parameter_ids.iter().position(|f| f == id) {
                        Some(i) if seeded => HigherOrderDual::seeded_coordinate_through_order(
                            0.4 * numbers.next(),
                            n,
                            shape.max_order,
                            theta,
                            policy,
                            i,
                            [1.0, 0.0, 0.0, 0.0],
                            None,
                        ),
                        Some(_) => {
                            let value = 0.4 * numbers.next();
                            filled(&shape, value, numbers)
                        }
                        None => <HigherOrderDual as DualNumber>::constant(55.0, n),
                    },
                )
                .collect(),
            random: random
                .iter()
                .map(|_| {
                    let value = 0.3 * numbers.next();
                    filled(&shape, value, numbers)
                })
                .collect(),
            state: state
                .iter()
                .map(|_| {
                    let value = 10.0 + 5.0 * numbers.next();
                    filled(&shape, value, numbers)
                })
                .collect(),
        }
    }

    /// The program's inputs over `leaves`, their shapes, and the walk they take.
    fn inputs(
        plan: &ExecutableModelPlan,
        leaves: &Leaves,
    ) -> (TapeWalk, Vec<HigherOrderShape>, Vec<f64>) {
        let walk = plan
            .ode_tape_walk(&leaves.fixed.iter().collect::<Vec<_>>())
            .unwrap();
        let mut shapes = Vec::new();
        let mut entries = Vec::new();
        let read = leaves
            .fixed
            .iter()
            .zip(&walk.reads)
            .filter(|(_, read)| **read);
        for leaf in read
            .map(|(leaf, _)| leaf)
            .chain(&leaves.random)
            .chain(&leaves.state)
        {
            shapes.push(leaf.shape());
            leaf.push_entries(&mut entries);
        }
        entries.extend_from_slice(&walk.numbers);
        (walk, shapes, entries)
    }

    /// The production walk's outputs, or `None` where it fails.
    fn walked(plan: &ExecutableModelPlan, leaves: &Leaves) -> Option<Vec<f64>> {
        let mut scratch = Vec::new();
        plan.ode_tape_forward_indexed_fused(
            &leaves.fixed,
            &leaves.random,
            &leaves.state,
            &mut scratch,
            &mut NetworkFusion::new(),
        )
        .ok()?;
        let mut out = Vec::new();
        for &slot in plan.ode_tape_output_slots().unwrap() {
            scratch[slot].push_entries(&mut out);
        }
        Some(out)
    }

    /// At the point recorded and at others, a looped program writes the bits the solve's own walk
    /// writes: every entry, for a call fused and for one walked, over two hidden layers, a skip, a
    /// frozen weight, a shared one and a positive second output. Fails under a weight's term
    /// left out or given to another coordinate, a class merged with another (a zero term added),
    /// the pair's two orders exchanged, and a fused walk recorded where the solve walks the
    /// operations.
    #[test]
    fn a_looped_program_is_the_solves_walk_to_the_bit() {
        // Whether a body cut into parts was run: the straight one, a loop, the pairs.
        let mut cut = [false; 3];
        for (name, model) in [
            ("hybrid", hybrid()),
            ("varied", varied()),
            ("shared", shared()),
        ] {
            let plan = plan_of(&model);
            let theta = plan.fixed_parameter_ids.len();
            let n = theta + plan.eta_dimension();
            for (policy, seeded) in [
                (GradingPolicy::ThetaLinear, true),
                (GradingPolicy::ThetaLinear, false),
                (GradingPolicy::Gradient, true),
                (GradingPolicy::Hessian, true),
                (GradingPolicy::Hessian, false),
            ] {
                with_graded_literals(policy, &[(n, theta)], || {
                    let mut numbers = Numbers(1.0);
                    let at = leaves(&plan, policy, seeded, &mut numbers);
                    let (walk, shapes, entries) = inputs(&plan, &at);
                    let fuses = policy == GradingPolicy::ThetaLinear && seeded;
                    assert_eq!(walk.pattern.is_some(), fuses, "{name} {policy:?}");
                    let (program, returned) = plan
                        .ode_tape_record_looped(
                            &literal_shapes(),
                            walk.pattern.as_ref(),
                            &shapes,
                            &entries,
                        )
                        .unwrap_or_else(|refusal| panic!("{name} {policy:?}: {refusal}"));
                    assert_eq!(
                        returned.iter().map(|shape| shape.entries()).sum::<usize>(),
                        program.outputs
                    );
                    for body in program.bodies().filter(|body| body.len() > 1) {
                        cut[match body[0].columns.len() {
                            0 => 0,
                            _ if body[0].iterations == theta * (theta - 1) / 2 => 2,
                            _ => 1,
                        }] = true;
                    }
                    let mut scratch = LoopedScratch::default();
                    let mut out = vec![0.0; program.outputs];
                    let mut held = 0;
                    for point in 0..6 {
                        let at = leaves(&plan, policy, seeded, &mut Numbers(1.0 + point as f64));
                        let (_, _, entries) = inputs(&plan, &at);
                        if !program.evaluate(&entries, &mut out, &mut scratch) {
                            continue;
                        }
                        held += 1;
                        let want =
                            walked(&plan, &at).expect("a program that held where the walk fails");
                        assert_eq!(want.len(), out.len());
                        for (index, (want, got)) in want.iter().zip(&out).enumerate() {
                            assert_eq!(
                                want.to_bits(),
                                got.to_bits(),
                                "{name} {policy:?} seeded {seeded} point {point} entry {index}: \
walk {want:e}, program {got:e}"
                            );
                        }
                    }
                    assert_eq!(held, 6, "{name} {policy:?}");
                });
            }
        }
        assert_eq!(cut, [true; 3], "bodies of every kind run in parts");
    }

    /// Every entry of every carrier shape a solve makes has a position a loop steps, at each width.
    /// Fails for a stride fitted on a few coordinates that the others do not follow.
    #[test]
    fn every_policys_entries_have_positions_a_loop_steps() {
        for theta in [2, 3, 4, 7, 38, 50] {
            for q in [0, 1, 2, 3] {
                for policy in [
                    GradingPolicy::ThetaLinear,
                    GradingPolicy::Gradient,
                    GradingPolicy::Hessian,
                ] {
                    let shape = shape_of(policy, theta + q, theta);
                    let representatives = Representatives {
                        theta,
                        classes: vec![(0..theta).collect()],
                        paired: policy != GradingPolicy::ThetaLinear,
                    };
                    let entries = representatives
                        .entries(&shape, Area::Input, 5)
                        .unwrap_or_else(|why| panic!("{policy:?} theta {theta} q {q}: {why}"));
                    assert_eq!(
                        entries.len(),
                        representatives.reduced(&shape).entries(),
                        "{policy:?} theta {theta} q {q}"
                    );
                }
            }
        }
    }

    /// An infinite entry of a state, at each coordinate and order in turn: a program holds only
    /// where the walk succeeds, and then writes its bits. Fails for a finiteness check left out
    /// though no other covers it.
    #[test]
    fn a_looped_program_stops_wherever_the_walk_fails() {
        let plan = plan_of(&varied());
        let theta = plan.fixed_parameter_ids.len();
        let n = theta + plan.eta_dimension();
        for policy in [GradingPolicy::ThetaLinear, GradingPolicy::Hessian] {
            with_graded_literals(policy, &[(n, theta)], || {
                let recorded_at = leaves(&plan, policy, true, &mut Numbers(1.0));
                let (walk, shapes, entries) = inputs(&plan, &recorded_at);
                let (program, _) = plan
                    .ode_tape_record_looped(
                        &literal_shapes(),
                        walk.pattern.as_ref(),
                        &shapes,
                        &entries,
                    )
                    .unwrap();
                let mut scratch = LoopedScratch::default();
                let mut out = vec![0.0; program.outputs];
                let (mut failed, mut tried) = (0, 0);
                for state in 0..recorded_at.state.len() {
                    let shape = recorded_at.state[state].shape();
                    // Every entry of low order, then a spread with the last ones among them.
                    let count = shape.entries();
                    let step = if policy == GradingPolicy::Hessian {
                        211
                    } else {
                        7
                    };
                    for entry in (0..=n).chain((n + 1..count).rev().step_by(step)) {
                        let mut at = leaves(&plan, policy, true, &mut Numbers(1.0));
                        let mut numbers = Vec::new();
                        at.state[state].push_entries(&mut numbers);
                        numbers[entry] = f64::INFINITY;
                        at.state[state] = HigherOrderDual::from_entries(&shape, &numbers);
                        let (_, _, entries) = inputs(&plan, &at);
                        tried += 1;
                        let want = walked(&plan, &at);
                        failed += usize::from(want.is_none());
                        if program.evaluate(&entries, &mut out, &mut scratch) {
                            let want = want.unwrap_or_else(|| {
                                panic!("{policy:?}: state {state} entry {entry}: the walk fails")
                            });
                            assert!(want
                                .iter()
                                .zip(&out)
                                .all(|(want, got)| want.to_bits() == got.to_bits()
                                    || (want.is_nan() && got.is_nan())));
                        }
                    }
                }
                assert!(
                    failed * 4 > tried,
                    "{policy:?}: {failed} of {tried} walks failed"
                );
            });
        }
    }
}
