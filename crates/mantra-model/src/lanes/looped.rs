//! A recorded program with the coordinates that all take the same arithmetic in loops (issue
//! #425).
//!
//! The graded third- and fourth-order carriers hold the same entries for every theta-typed
//! coordinate, and every carrier operation computes them by the same formula: an entry on
//! coordinate `t` reads entries on `t` and entries on no theta-typed coordinate, an entry on a
//! pair `t < t'` reads entries on the pair, on either of the two and on neither. A walk recorded
//! at its full width therefore writes one formula once per coordinate, and its program grows
//! with the coordinates (a network's weights) although nothing in it is new. Recorded over one
//! or two *representative* coordinates instead, the same walk writes each formula once
//! ([`Reduced`]), and [`fold`] sorts its operations into
//!
//! - straight blocks: what depends on no theta-typed coordinate, run once;
//! - a block per class of coordinates, run once per member;
//! - a block for the pairs, run once per pair `t < t'`.
//!
//! A [`LoopedProgram`] performs, for each entry, the operations the full recording performs for
//! it, on the same operands: nothing is reassociated, and the order in which *independent*
//! entries are computed is all that differs. So its outputs are the full recording's bits. The
//! blocks read the program's inputs and a workspace that carries values between them.
//!
//! What does not fit is refused, never approximated: an operation that mixes two classes, a
//! decision on every coordinate at once that is not a conjunction, a formula the second
//! representative does not repeat.

use std::collections::HashMap;

use super::recorded::{ScalarOp, ScalarProgram, ScalarScratch};

/// Which array a [`Place`] is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Area {
    Input,
    Output,
    Workspace,
}

/// One number of an array, as a function of a block's iteration: `base` plus, for each
/// `(column, stride)`, the block's index column at the iteration times the stride.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    pub area: Area,
    pub base: usize,
    pub strides: Vec<(usize, usize)>,
}

impl Place {
    pub(crate) fn fixed(area: Area, base: usize) -> Self {
        Self {
            area,
            base,
            strides: Vec::new(),
        }
    }

    /// The position at `iteration` of a block with these index columns.
    pub fn at(&self, columns: &[Vec<u32>], iteration: usize) -> usize {
        self.strides
            .iter()
            .fold(self.base, |position, &(column, stride)| {
                position + columns[column][iteration] as usize * stride
            })
    }
}

/// A program run once per iteration: its inputs are the numbers at `loads`, its outputs go to
/// `stores`. No iteration of a body (a block and those that continue it) reads what another
/// writes, but for the numbers its own earlier parts left in places every iteration reuses.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub iterations: usize,
    /// The index columns the places read, one number per iteration each. Empty for a straight
    /// block.
    pub columns: Vec<Vec<u32>>,
    pub program: ScalarProgram,
    pub loads: Vec<Place>,
    pub stores: Vec<Place>,
    /// Whether this is the next part of the iteration the block before it began, over the same
    /// iterations and columns: a long body is cut ([`BLOCK_OPERATIONS`]), and an iteration runs
    /// all its parts before the next one starts.
    pub continues: bool,
}

impl Block {
    /// How many of an iteration's operations call a function (an exponential, a logarithm, one of
    /// the engine's own), and how many are divisions.
    pub fn calls_and_divisions(&self) -> (usize, usize) {
        let count = |of: fn(&ScalarOp) -> bool| self.program.ops.iter().filter(|op| of(op)).count();
        (
            count(|op| {
                matches!(
                    op,
                    ScalarOp::Exp(_)
                        | ScalarOp::Ln(_)
                        | ScalarOp::Host { .. }
                        | ScalarOp::HostTest { .. }
                )
            }),
            count(|op| matches!(op, ScalarOp::Div(..))),
        )
    }
}

/// Blocks run in order over one input array, one output array and a workspace. See the module
/// documentation.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopedProgram {
    pub inputs: usize,
    pub outputs: usize,
    pub workspace: usize,
    pub blocks: Vec<Block>,
}

/// Storage an interpretation reuses.
#[derive(Default)]
pub struct LoopedScratch {
    workspace: Vec<f64>,
    numbers: ScalarScratch,
    loaded: Vec<f64>,
    computed: Vec<f64>,
}

impl LoopedProgram {
    /// The bodies run in order, each its parts.
    pub fn bodies(&self) -> impl Iterator<Item = &[Block]> {
        self.blocks.chunk_by(|_, next| next.continues)
    }

    /// Operations held, over all blocks: what a compilation pays for.
    pub fn operations(&self) -> usize {
        self.blocks.iter().map(|b| b.program.ops.len()).sum()
    }

    /// Operations one run performs.
    pub fn operations_run(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| b.program.ops.len() * b.iterations)
            .sum()
    }

    /// Runs the program: `false`, with `outputs` unspecified, where a guard does not hold.
    pub fn evaluate(
        &self,
        inputs: &[f64],
        outputs: &mut [f64],
        scratch: &mut LoopedScratch,
    ) -> bool {
        assert_eq!(inputs.len(), self.inputs, "the program's input count");
        assert_eq!(outputs.len(), self.outputs, "the program's output count");
        let LoopedScratch {
            workspace,
            numbers,
            loaded,
            computed,
        } = scratch;
        workspace.clear();
        workspace.resize(self.workspace, f64::NAN);
        for body in self.bodies() {
            for (iteration, block) in
                (0..body[0].iterations).flat_map(|at| body.iter().map(move |block| (at, block)))
            {
                loaded.clear();
                loaded.extend(block.loads.iter().map(|place| {
                    let at = place.at(&block.columns, iteration);
                    match place.area {
                        Area::Input => inputs[at],
                        Area::Output => outputs[at],
                        Area::Workspace => workspace[at],
                    }
                }));
                computed.clear();
                computed.resize(block.stores.len(), 0.0);
                if !block.program.evaluate(loaded, computed, numbers) {
                    return false;
                }
                for (place, &value) in block.stores.iter().zip(computed.iter()) {
                    let at = place.at(&block.columns, iteration);
                    match place.area {
                        Area::Input => unreachable!("a program does not write its inputs"),
                        Area::Output => outputs[at] = value,
                        Area::Workspace => workspace[at] = value,
                    }
                }
            }
        }
        true
    }
}

/// An input or an output of a [`Reduced`] recording: the representatives it is on (a bit each),
/// and where it is for each member they stand for.
#[derive(Debug, Clone)]
pub(crate) struct Entry {
    pub(crate) on: u64,
    pub(crate) place: Place,
    /// The same entry on the first representative, for one on the second alone: checked, never
    /// stored.
    pub(crate) counterpart: Option<usize>,
}

/// A recording over representative coordinates.
pub(crate) struct Reduced {
    pub(crate) program: ScalarProgram,
    /// Per input of `program`.
    pub(crate) inputs: Vec<Entry>,
    /// Per output of `program`.
    pub(crate) outputs: Vec<Entry>,
    /// Per representative, the index columns of the loop over the coordinates it stands for. In
    /// a paired recording there is one loop, and the second representative is of its class.
    pub(crate) loops: Vec<Vec<Vec<u32>>>,
    /// The index columns of the loop over pairs, whose first two are the pair's coordinates as
    /// iterations of the one loop; `None` where no entry is on two coordinates. No loop is empty.
    pub(crate) pairs: Option<Vec<Vec<u32>>>,
    /// Operations of the straight part that a loop reads by an index of its own (a weight's
    /// gradient at the weight of the coordinate), each with its workspace position.
    pub(crate) published: Vec<(u32, usize)>,
    /// The workspace `published` takes.
    pub(crate) workspace: usize,
    /// The sizes of the full program's arrays.
    pub(crate) full_inputs: usize,
    pub(crate) full_outputs: usize,
}

/// The most operations one block holds: past it a body is cut, with the values that cross a cut
/// kept in the workspace, so that the time a code generator takes grows with the operations and
/// not faster (one function of 300,000 operations was still in register allocation after 15 s).
/// Small in this crate's tests, so that they run cut bodies of every kind.
pub(crate) const BLOCK_OPERATIONS: usize = if cfg!(test) { 1 << 8 } else { 1 << 13 };

/// What an operation is, for value numbering: its kind, its operands' numbers and its constant.
type OperationKey = (u8, u32, u32, u64);

fn operation_key(op: &ScalarOp) -> OperationKey {
    match *op {
        ScalarOp::Input(index) => (0, index, 0, 0),
        ScalarOp::Const(value) => (1, 0, 0, value.to_bits()),
        ScalarOp::Add(a, b) => (2, a, b, 0),
        ScalarOp::Sub(a, b) => (3, a, b, 0),
        ScalarOp::Mul(a, b) => (4, a, b, 0),
        ScalarOp::Div(a, b) => (5, a, b, 0),
        ScalarOp::Neg(a) => (6, a, 0, 0),
        ScalarOp::Exp(a) => (7, a, 0, 0),
        ScalarOp::Ln(a) => (8, a, 0, 0),
        ScalarOp::Squared(a) => (9, a, 0, 0),
        ScalarOp::Abs(a) => (10, a, 0, 0),
        ScalarOp::Select {
            mask,
            when_set,
            otherwise,
        } => (11, mask, when_set, u64::from(otherwise)),
        ScalarOp::MaskConst(value) => (12, 0, 0, u64::from(value)),
        ScalarOp::Less(a, b) => (13, a, b, 0),
        ScalarOp::AtMost(a, b) => (14, a, b, 0),
        ScalarOp::Equals(a, b) => (15, a, b, 0),
        ScalarOp::IsFinite(a) => (16, a, 0, 0),
        ScalarOp::IsPositiveZero(a) => (17, a, 0, 0),
        ScalarOp::And(a, b) => (18, a, b, 0),
        ScalarOp::Or(a, b) => (19, a, b, 0),
        ScalarOp::Not(a) => (20, a, 0, 0),
        ScalarOp::Guard { mask, expected } => (21, mask, 0, u64::from(expected)),
        ScalarOp::Host { function, arg } => (22, arg, 0, u64::from(function.code())),
        ScalarOp::HostTest { test, arg } => (23, arg, 0, u64::from(test.code())),
    }
}

/// `op` with each operand replaced by `of` it.
fn with_operands(op: &ScalarOp, mut of: impl FnMut(u32) -> u32) -> ScalarOp {
    match *op {
        ScalarOp::Input(_) | ScalarOp::Const(_) | ScalarOp::MaskConst(_) => *op,
        ScalarOp::Add(a, b) => ScalarOp::Add(of(a), of(b)),
        ScalarOp::Sub(a, b) => ScalarOp::Sub(of(a), of(b)),
        ScalarOp::Mul(a, b) => ScalarOp::Mul(of(a), of(b)),
        ScalarOp::Div(a, b) => ScalarOp::Div(of(a), of(b)),
        ScalarOp::Neg(a) => ScalarOp::Neg(of(a)),
        ScalarOp::Exp(a) => ScalarOp::Exp(of(a)),
        ScalarOp::Ln(a) => ScalarOp::Ln(of(a)),
        ScalarOp::Squared(a) => ScalarOp::Squared(of(a)),
        ScalarOp::Abs(a) => ScalarOp::Abs(of(a)),
        ScalarOp::Select {
            mask,
            when_set,
            otherwise,
        } => ScalarOp::Select {
            mask: of(mask),
            when_set: of(when_set),
            otherwise: of(otherwise),
        },
        ScalarOp::Less(a, b) => ScalarOp::Less(of(a), of(b)),
        ScalarOp::AtMost(a, b) => ScalarOp::AtMost(of(a), of(b)),
        ScalarOp::Equals(a, b) => ScalarOp::Equals(of(a), of(b)),
        ScalarOp::IsFinite(a) => ScalarOp::IsFinite(of(a)),
        ScalarOp::IsPositiveZero(a) => ScalarOp::IsPositiveZero(of(a)),
        ScalarOp::And(a, b) => ScalarOp::And(of(a), of(b)),
        ScalarOp::Or(a, b) => ScalarOp::Or(of(a), of(b)),
        ScalarOp::Not(a) => ScalarOp::Not(of(a)),
        ScalarOp::Guard { mask, expected } => ScalarOp::Guard {
            mask: of(mask),
            expected,
        },
        ScalarOp::Host { function, arg } => ScalarOp::Host {
            function,
            arg: of(arg),
        },
        ScalarOp::HostTest { test, arg } => ScalarOp::HostTest { test, arg: of(arg) },
    }
}

/// The operands whose not being finite makes `op`'s result not finite: a check that the result
/// is finite covers a check of theirs. A sum, a difference or a product with an infinity or a
/// NaN is one of the two; so is a quotient with such a numerator, but not with such a
/// denominator (`1 / inf` is zero).
fn carries_not_finite(op: &ScalarOp) -> [Option<u32>; 2] {
    match *op {
        ScalarOp::Add(a, b) | ScalarOp::Sub(a, b) | ScalarOp::Mul(a, b) => [Some(a), Some(b)],
        ScalarOp::Div(a, _) | ScalarOp::Neg(a) | ScalarOp::Squared(a) | ScalarOp::Abs(a) => {
            [Some(a), None]
        }
        _ => [None, None],
    }
}

/// The operations of a recording with each distinct one held once, and what the program must
/// still check and return.
struct Numbered {
    ops: Vec<ScalarOp>,
    /// Per operation, the representatives it depends on.
    on: Vec<u64>,
    /// Per operation, itself computed for the first representative in place of the second; an
    /// operation on neither, or on the first alone, is its own.
    first: Vec<Option<u32>>,
    guards: Vec<(u32, bool)>,
    outputs: Vec<u32>,
    published: Vec<(u32, usize)>,
}

fn number(reduced: &Reduced) -> Numbered {
    let mut ops: Vec<ScalarOp> = Vec::new();
    let mut on: Vec<u64> = Vec::new();
    let mut held: HashMap<OperationKey, u32> = HashMap::new();
    let mut of: Vec<u32> = Vec::with_capacity(reduced.program.ops.len());
    let mut asked: Vec<(u32, bool)> = Vec::new();
    for op in &reduced.program.ops {
        let op = with_operands(op, |operand| of[operand as usize]);
        if let ScalarOp::Guard { mask, expected } = op {
            asked.push((mask, expected));
            of.push(mask);
            continue;
        }
        let next = ops.len() as u32;
        let at = *held.entry(operation_key(&op)).or_insert(next);
        if at == next {
            let mut depends = match op {
                ScalarOp::Input(index) => reduced.inputs[index as usize].on,
                _ => 0,
            };
            with_operands(&op, |operand| {
                depends |= on[operand as usize];
                operand
            });
            ops.push(op);
            on.push(depends);
        }
        of.push(at);
    }
    // A conjunction that held is each of its parts holding, so parts on different
    // representatives are checked apart; a disjunction that failed likewise.
    let mut guards: Vec<(u32, bool)> = Vec::new();
    while let Some((mask, expected)) = asked.pop() {
        match ops[mask as usize] {
            ScalarOp::And(a, b) if expected => asked.extend([(a, true), (b, true)]),
            ScalarOp::Or(a, b) if !expected => asked.extend([(a, false), (b, false)]),
            ScalarOp::Not(a) => asked.push((a, !expected)),
            ScalarOp::MaskConst(value) if value == expected => {}
            _ => guards.push((mask, expected)),
        }
    }
    guards.sort_unstable();
    guards.dedup();
    // The second representative's operations as the first's.
    let first = if reduced.pairs.is_some() {
        let mut first: Vec<Option<u32>> = Vec::with_capacity(ops.len());
        for (index, op) in ops.iter().enumerate() {
            let same = match (on[index], op) {
                (0 | 1, _) => Some(index as u32),
                (2, ScalarOp::Input(input)) => reduced.inputs[*input as usize]
                    .counterpart
                    .and_then(|input| held.get(&(0, input as u32, 0, 0)).copied()),
                (2, op) => {
                    let mut known = true;
                    let op = with_operands(op, |operand| {
                        first[operand as usize].unwrap_or_else(|| {
                            known = false;
                            operand
                        })
                    });
                    known
                        .then(|| held.get(&operation_key(&op)).copied())
                        .flatten()
                }
                _ => None,
            };
            first.push(same);
        }
        first
    } else {
        (0..ops.len()).map(|index| Some(index as u32)).collect()
    };
    Numbered {
        on,
        first,
        guards,
        outputs: reduced
            .program
            .outputs
            .iter()
            .map(|&at| of[at as usize])
            .collect(),
        published: reduced
            .published
            .iter()
            .map(|&(at, position)| (of[at as usize], position))
            .collect(),
        ops,
    }
}

/// Where an operation runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Home {
    /// A constant or an input on no representative: formed in each block that reads it.
    Anywhere,
    /// The part of the straight body.
    Straight(usize),
    /// The class and the part of its loop's body.
    Loop(usize, usize),
    /// The part of the pairs' body.
    Pairs(usize),
}

impl Home {
    /// Whether both are parts of one body.
    fn beside(self, other: Self) -> bool {
        match (self, other) {
            (Self::Straight(_), Self::Straight(_)) | (Self::Pairs(_), Self::Pairs(_)) => true,
            (Self::Loop(a, _), Self::Loop(b, _)) => a == b,
            _ => false,
        }
    }
}

/// A block being filled: its program so far, and where each operation it holds is in it.
struct Filling {
    block: Block,
    local: HashMap<u32, u32>,
    checks: Option<u32>,
}

impl Filling {
    fn new(iterations: usize, columns: Vec<Vec<u32>>) -> Self {
        Self {
            block: Block {
                iterations,
                columns,
                program: ScalarProgram {
                    inputs: 0,
                    ops: Vec::new(),
                    outputs: Vec::new(),
                },
                loads: Vec::new(),
                stores: Vec::new(),
                continues: false,
            },
            local: HashMap::new(),
            checks: None,
        }
    }

    fn push(&mut self, op: ScalarOp) -> u32 {
        self.block.program.ops.push(op);
        self.block.program.ops.len() as u32 - 1
    }

    fn load(&mut self, place: Place) -> u32 {
        self.block.loads.push(place);
        self.block.program.inputs += 1;
        self.push(ScalarOp::Input(self.block.loads.len() as u32 - 1))
    }

    fn store(&mut self, at: u32, place: Place) {
        self.block.program.outputs.push(at);
        self.block.stores.push(place);
    }

    /// Joins one more check to the block's.
    fn check(&mut self, mask: u32, expected: bool) {
        let mask = if expected {
            mask
        } else {
            self.push(ScalarOp::Not(mask))
        };
        self.checks = Some(match self.checks {
            None => mask,
            Some(checks) => self.push(ScalarOp::And(checks, mask)),
        });
    }
}

struct Folding<'a> {
    reduced: &'a Reduced,
    numbered: &'a Numbered,
    homes: Vec<Home>,
    straight: Vec<Filling>,
    loops: Vec<Vec<Filling>>,
    pairs: Vec<Filling>,
    /// Where a value read outside its own block is kept: one number where a later part of its own
    /// iteration reads it, or it is a straight one; one per iteration (`true`) where the pairs
    /// read a loop's.
    kept: HashMap<(u32, bool), usize>,
    workspace: usize,
}

impl Folding<'_> {
    fn filling(&mut self, home: Home) -> &mut Filling {
        match home {
            Home::Straight(block) => &mut self.straight[block],
            Home::Loop(class, part) => &mut self.loops[class][part],
            Home::Pairs(part) => &mut self.pairs[part],
            Home::Anywhere => unreachable!("an operation is read by a block"),
        }
    }

    /// The workspace position `op` is kept at, storing it from its own block the first time.
    fn keep(&mut self, op: u32, each_iteration: bool) -> Result<usize, String> {
        if let Some(&base) = self.kept.get(&(op, each_iteration)) {
            return Ok(base);
        }
        let home = self.homes[op as usize];
        let base = self.workspace;
        let filling = self.filling(home);
        let at = *filling
            .local
            .get(&op)
            .ok_or("a value is read before it is formed")?;
        let place = if each_iteration {
            Place {
                area: Area::Workspace,
                base,
                strides: vec![(LOOP_ITERATION, 1)],
            }
        } else {
            Place::fixed(Area::Workspace, base)
        };
        let room = if each_iteration {
            filling.block.iterations
        } else {
            1
        };
        filling.store(at, place);
        self.workspace += room;
        self.kept.insert((op, each_iteration), base);
        Ok(base)
    }

    /// `op` as block `reader` reads it.
    fn read(&mut self, reader: Home, op: u32) -> Result<u32, String> {
        if let Some(&at) = self.filling(reader).local.get(&op) {
            return Ok(at);
        }
        let home = self.homes[op as usize];
        let at = match (home, self.numbered.ops[op as usize]) {
            (_, ScalarOp::Input(input)) if home == Home::Anywhere || home.beside(reader) => {
                let place = self.reduced.inputs[input as usize].place.clone();
                self.filling(reader).load(place)
            }
            (Home::Anywhere, constant) => self.filling(reader).push(constant),
            _ if matches!(home, Home::Straight(_)) || home.beside(reader) => {
                let base = self.keep(op, false)?;
                self.filling(reader)
                    .load(Place::fixed(Area::Workspace, base))
            }
            (Home::Loop(..), _) => {
                if !matches!(reader, Home::Pairs(_)) {
                    return Err("an operation reads two classes of coordinates".into());
                }
                // The pair's first coordinate reads the loop's value there; its second reads
                // the value of the same formula at the other iteration.
                let (kept, column) = if self.numbered.on[op as usize] == 1 {
                    (op, PAIR_FIRST)
                } else {
                    let first = self.numbered.first[op as usize]
                        .ok_or("the second representative takes a formula of its own")?;
                    (first, PAIR_SECOND)
                };
                let base = self.keep(kept, true)?;
                self.filling(reader).load(Place {
                    area: Area::Workspace,
                    base,
                    strides: vec![(column, 1)],
                })
            }
            (Home::Straight(_) | Home::Pairs(_), _) => {
                return Err("a pair's value is read outside the pairs".into())
            }
        };
        self.filling(reader).local.insert(op, at);
        Ok(at)
    }
}

/// The columns every loop has: its iteration's own number, and for the pairs the two
/// coordinates as iterations of the loop.
pub(crate) const LOOP_ITERATION: usize = 0;
pub(crate) const PAIR_FIRST: usize = 0;
pub(crate) const PAIR_SECOND: usize = 1;

/// The program of the recording `reduced` stands for, or why it has none.
pub(crate) fn fold(reduced: &Reduced) -> Result<LoopedProgram, String> {
    let numbered = number(reduced);
    let paired = reduced.pairs.is_some();
    let count = numbered.ops.len();
    // An operation on the second representative alone is the first's at another iteration.
    let stands_apart = |on: u64| paired && on == 2;
    // What is needed, and which finiteness checks another check covers.
    let mut needed = vec![false; count];
    for (output, &at) in reduced.outputs.iter().zip(&numbered.outputs) {
        match output.counterpart {
            None => needed[at as usize] = true,
            Some(same) => {
                if numbered.first[at as usize] != Some(numbered.outputs[same]) {
                    return Err("the second representative returns a formula of its own".into());
                }
            }
        }
    }
    let mut checked_finite = vec![false; count];
    let mut guards = Vec::new();
    for &(mask, expected) in &numbered.guards {
        if stands_apart(numbered.on[mask as usize]) {
            let first = numbered.first[mask as usize]
                .ok_or("the second representative decides by a formula of its own")?;
            if numbered.guards.binary_search(&(first, expected)).is_err() {
                return Err("the second representative makes a decision of its own".into());
            }
            continue;
        }
        match (numbered.ops[mask as usize], expected) {
            (ScalarOp::IsFinite(of), true) => checked_finite[of as usize] = true,
            // The full recording asks once whether every coordinate (or any) is so, which a
            // question to each coordinate apart does not decide.
            (ScalarOp::And(..), false) | (ScalarOp::Or(..), true)
                if numbered.on[mask as usize] != 0 =>
            {
                return Err("a decision on every coordinate at once is not a conjunction".into())
            }
            _ => {
                guards.push((mask, expected));
                needed[mask as usize] = true;
            }
        }
    }
    // Operands come before the operations that read them, so one pass backwards sees every
    // reader first. The covering reader must itself run wherever the operand does: one on the
    // operand's own coordinates does, and so does one on more where the operand is on none (no
    // loop is empty); one on a pair is no cover for a coordinate, which may be first in no pair.
    let mut covered = vec![false; count];
    let mut finite = Vec::new();
    for index in (0..count).rev() {
        if checked_finite[index] && !covered[index] {
            finite.push(index as u32);
        }
        if checked_finite[index] || covered[index] {
            for operand in carries_not_finite(&numbered.ops[index])
                .into_iter()
                .flatten()
            {
                let on = numbered.on[operand as usize];
                if (on == 0 || on == numbered.on[index]) && !stands_apart(numbered.on[index]) {
                    covered[operand as usize] = true;
                }
            }
        }
    }
    finite.reverse();
    for &index in &finite {
        needed[index as usize] = true;
    }
    // An operation the second representative alone needs is the first's.
    for index in (0..count).rev() {
        if !needed[index] {
            continue;
        }
        if stands_apart(numbered.on[index]) {
            let first = numbered.first[index]
                .ok_or("the second representative takes a formula of its own")?;
            // The counterpart may lie after this operation: its operands are marked below by
            // a second pass.
            needed[first as usize] = true;
            continue;
        }
        with_operands(&numbered.ops[index], |operand| {
            needed[operand as usize] = true;
            operand
        });
    }
    let mut published: Vec<(u32, usize)> = Vec::new();
    let mut read_families = vec![false; reduced.workspace];
    loop {
        let before = needed.iter().filter(|needed| **needed).count() + published.len();
        // A published value is needed where a loop reads its family.
        for (index, op) in numbered.ops.iter().enumerate() {
            let ScalarOp::Input(input) = op else { continue };
            let place = &reduced.inputs[*input as usize].place;
            if needed[index] && place.area == Area::Workspace {
                let columns = &reduced.loops[numbered.on[index].trailing_zeros() as usize];
                for iteration in 0..columns[LOOP_ITERATION].len() {
                    read_families[place.at(columns, iteration)] = true;
                }
            }
        }
        published.clear();
        for &(at, position) in &numbered.published {
            if read_families[position] {
                published.push((at, position));
                needed[at as usize] = true;
            }
        }
        for index in (0..count).rev() {
            if !needed[index] {
                continue;
            }
            if stands_apart(numbered.on[index]) {
                if let Some(first) = numbered.first[index] {
                    needed[first as usize] = true;
                }
            } else {
                with_operands(&numbered.ops[index], |operand| {
                    needed[operand as usize] = true;
                    operand
                });
            }
        }
        if needed.iter().filter(|needed| **needed).count() + published.len() == before {
            break;
        }
    }

    let mut homes = Vec::with_capacity(count);
    // What each body holds so far: the straight one, a loop per class, the pairs.
    let mut straight_operations = 0;
    let mut loop_operations = vec![0; reduced.loops.len()];
    let mut pair_operations = 0;
    let part = |operations: &mut usize, needed: bool| {
        let part = *operations / BLOCK_OPERATIONS;
        *operations += usize::from(needed);
        part
    };
    let parts = |operations: usize| 0..=operations.saturating_sub(1) / BLOCK_OPERATIONS;
    for (index, op) in numbered.ops.iter().enumerate() {
        let on = numbered.on[index];
        let runs = needed[index] && !stands_apart(on);
        homes.push(match (on.count_ones(), op) {
            (0, ScalarOp::Const(_) | ScalarOp::MaskConst(_) | ScalarOp::Input(_)) => Home::Anywhere,
            (0, _) => Home::Straight(part(&mut straight_operations, runs)),
            (1, _) => {
                let class = if paired {
                    0
                } else {
                    on.trailing_zeros() as usize
                };
                Home::Loop(class, part(&mut loop_operations[class], runs))
            }
            (2, _) if paired => Home::Pairs(part(&mut pair_operations, runs)),
            _ if needed[index] => {
                return Err("an operation reads two classes of coordinates".into())
            }
            // Never run, so its home is never asked for.
            _ => Home::Pairs(0),
        });
    }
    let mut folding = Folding {
        reduced,
        numbered: &numbered,
        homes,
        straight: parts(straight_operations)
            .map(|_| Filling::new(1, Vec::new()))
            .collect(),
        loops: reduced
            .loops
            .iter()
            .zip(&loop_operations)
            .map(|(columns, &operations)| {
                parts(operations)
                    .map(|_| Filling::new(columns[LOOP_ITERATION].len(), columns.clone()))
                    .collect()
            })
            .collect(),
        pairs: reduced
            .pairs
            .iter()
            .flat_map(|columns| {
                parts(pair_operations)
                    .map(|_| Filling::new(columns[PAIR_FIRST].len(), columns.clone()))
            })
            .collect(),
        kept: HashMap::new(),
        workspace: reduced.workspace,
    };
    for (index, &runs) in needed.iter().enumerate() {
        let home = folding.homes[index];
        if !runs || home == Home::Anywhere || stands_apart(numbered.on[index]) {
            continue;
        }
        let at = if let ScalarOp::Input(input) = numbered.ops[index] {
            let place = reduced.inputs[input as usize].place.clone();
            folding.filling(home).load(place)
        } else {
            let mut refused = None;
            let op = with_operands(&numbered.ops[index], |operand| {
                folding.read(home, operand).unwrap_or_else(|reason| {
                    refused.get_or_insert(reason);
                    0
                })
            });
            if let Some(reason) = refused {
                return Err(reason);
            }
            folding.filling(home).push(op)
        };
        folding.filling(home).local.insert(index as u32, at);
    }
    let last = Home::Straight(folding.straight.len() - 1);
    let last_of_loop: Vec<usize> = folding.loops.iter().map(|parts| parts.len() - 1).collect();
    let last_of_pairs = folding.pairs.len().saturating_sub(1);
    let body_of = |on: u64| match on.count_ones() {
        0 => last,
        1 => {
            let class = if paired {
                0
            } else {
                on.trailing_zeros() as usize
            };
            Home::Loop(class, last_of_loop[class])
        }
        _ => Home::Pairs(last_of_pairs),
    };
    for index in finite {
        let home = match folding.homes[index as usize] {
            Home::Anywhere => last,
            home => home,
        };
        let of = folding.read(home, index)?;
        let filling = folding.filling(home);
        let mask = filling.push(ScalarOp::IsFinite(of));
        filling.check(mask, true);
    }
    for (mask, expected) in guards {
        let home = match folding.homes[mask as usize] {
            Home::Anywhere => last,
            home => home,
        };
        let mask = folding.read(home, mask)?;
        folding.filling(home).check(mask, expected);
    }
    for (at, position) in published {
        if numbered.on[at as usize] != 0 {
            return Err("a loop reads another loop's value by an index".into());
        }
        let home = match folding.homes[at as usize] {
            Home::Anywhere => last,
            home => home,
        };
        let at = folding.read(home, at)?;
        folding
            .filling(home)
            .store(at, Place::fixed(Area::Workspace, position));
    }
    for (output, &at) in reduced.outputs.iter().zip(&numbered.outputs) {
        if output.counterpart.is_some() {
            continue;
        }
        // From the part that forms it, where that is in the output's own body.
        let formed = folding.homes[at as usize];
        let body = body_of(output.on);
        let home = if formed.beside(body) { formed } else { body };
        let at = folding.read(home, at)?;
        folding.filling(home).store(at, output.place.clone());
    }
    let workspace = folding.workspace;
    let mut bodies = vec![folding.straight];
    bodies.extend(folding.loops);
    bodies.push(folding.pairs);
    let finished = |parts: Vec<Filling>| {
        let mut begun = false;
        let parts = parts.into_iter().map(|mut filling| {
            if let Some(mask) = filling.checks {
                filling.push(ScalarOp::Guard {
                    mask,
                    expected: true,
                });
            }
            filling.block
        });
        let does_something = |block: &Block| {
            block.iterations != 0 && !(block.stores.is_empty() && block.program.guards() == 0)
        };
        parts
            .filter(does_something)
            .map(|mut block| {
                block.continues = std::mem::replace(&mut begun, true);
                block
            })
            .collect::<Vec<_>>()
    };
    let blocks = bodies.into_iter().flat_map(finished).collect();
    Ok(LoopedProgram {
        inputs: reduced.full_inputs,
        outputs: reduced.full_outputs,
        workspace,
        blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn along(area: Area, base: usize, column: usize) -> Place {
        Place {
            area,
            base,
            strides: vec![(column, 1)],
        }
    }

    /// Three coordinates and their pairs: `x_t` and `y_ab` in, `x_a y_ab` out for each pair `a < b`,
    /// every number checked finite as the walk checks its own.
    fn paired(extra: impl Fn(&mut Vec<ScalarOp>)) -> Result<LoopedProgram, String> {
        let mut ops = vec![
            ScalarOp::Input(0),
            ScalarOp::Input(1),
            ScalarOp::Input(2),
            ScalarOp::Mul(0, 2),
        ];
        for of in [0, 1, 2, 3] {
            let mask = ops.len() as u32;
            ops.push(ScalarOp::IsFinite(of));
            ops.push(ScalarOp::Guard {
                mask,
                expected: true,
            });
        }
        extra(&mut ops);
        fold(&Reduced {
            program: ScalarProgram {
                inputs: 3,
                ops,
                outputs: vec![3],
            },
            inputs: vec![
                Entry {
                    on: 1,
                    place: along(Area::Input, 0, LOOP_ITERATION),
                    counterpart: None,
                },
                Entry {
                    on: 2,
                    place: along(Area::Input, 0, LOOP_ITERATION),
                    counterpart: Some(0),
                },
                Entry {
                    on: 3,
                    place: along(Area::Input, 3, 2),
                    counterpart: None,
                },
            ],
            outputs: vec![Entry {
                on: 3,
                place: along(Area::Output, 0, 2),
                counterpart: None,
            }],
            loops: vec![vec![vec![0, 1, 2]]],
            pairs: Some(vec![vec![0, 0, 1], vec![1, 2, 2], vec![0, 1, 2]]),
            published: Vec::new(),
            workspace: 0,
            full_inputs: 6,
            full_outputs: 3,
        })
    }

    fn run(program: &LoopedProgram, inputs: &[f64]) -> Option<Vec<f64>> {
        let mut out = vec![0.0; program.outputs];
        program
            .evaluate(inputs, &mut out, &mut LoopedScratch::default())
            .then_some(out)
    }

    /// Each coordinate's own check runs at every coordinate. Fails where a pair's check stands in
    /// for it: the last coordinate is first in no pair.
    #[test]
    fn a_pairs_check_covers_no_coordinate() {
        let program = paired(|_| {}).unwrap();
        let point = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0];
        assert_eq!(run(&program, &point), Some(vec![14.0, 22.0, 39.0]));
        for at in 0..6 {
            let mut inputs = point;
            inputs[at] = f64::NAN;
            assert_eq!(run(&program, &inputs), None, "input {at}");
        }
    }

    /// A quotient is finite over an infinite denominator, so its check is no check of that.
    #[test]
    fn a_quotients_check_does_not_cover_its_denominator() {
        assert_eq!(
            carries_not_finite(&ScalarOp::Div(4, 7)),
            [Some(4), None],
            "1 / inf is 0"
        );
    }

    /// "Is any coordinate nonzero" is one question about all of them; asked of each apart it is
    /// another. Fails where such a decision is put in the loop.
    #[test]
    fn a_decision_that_is_no_conjunction_is_refused() {
        let not_all = |ops: &mut Vec<ScalarOp>| {
            let zero = ops.len() as u32;
            ops.extend([
                ScalarOp::Const(0.0),
                ScalarOp::Equals(0, zero),
                ScalarOp::IsPositiveZero(0),
                ScalarOp::And(zero + 1, zero + 2),
                ScalarOp::Guard {
                    mask: zero + 3,
                    expected: false,
                },
            ]);
        };
        assert!(paired(not_all).unwrap_err().contains("not a conjunction"));
    }
}
