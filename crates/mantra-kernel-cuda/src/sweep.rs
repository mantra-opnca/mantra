//! A right-hand side's walk and its transpose as source text (issue #484): the operations of
//! `mantra-model`'s [`SweepProgram`] in its order, over `sweep.h`'s jets. As with [`crate::emit`],
//! the text is C that is also CUDA C++.
//!
//! The transpose takes the walk's operations from last to first and passes over one whose own
//! cotangent is zero, by the same test at the same place as the engine's, so it adds what the
//! engine adds and nothing else. What does not read the state is walked once by `NAME_begin` and
//! swept once by `NAME_end`; between them its slots and accumulators are the lane's.
//!
//! Neighbouring operations that repeat with their slots at even distances (a network's neurons,
//! its weights) are written as one loop over the repeats, in the same order.

use std::fmt::Write;

use mantra_model::lanes::recorded::ScalarProgram;
use mantra_model::{SweepFunction, SweepOp, SweepProgram};

use crate::emit::{body, literal, EmitRefusal};

/// The jets and their rules; `JET_C` is defined before it.
pub const JETS: &str = include_str!("sweep.h");

/// The longest run of operations looked at as one repeat.
const LONGEST_REPEAT: usize = 8;

/// The room one right-hand side takes in a lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Room {
    /// Jets a segment's own operations leave, then numbers beside them; and as many jets of
    /// accumulators, zero where a segment's sweep begins.
    pub jets: usize,
    pub numbers: usize,
    /// Jets of one stage's walk, then numbers beside them; and as many jets of cotangents.
    pub stage_jets: usize,
    pub stage_numbers: usize,
}

/// How many numbers beside its jet the walk leaves for an operation's transpose.
fn left(op: &SweepOp, directions: bool) -> usize {
    match op {
        SweepOp::Unary(SweepFunction::Softplus, _) => 1,
        SweepOp::Unary(SweepFunction::Recorded(_), _) => [1, 3][usize::from(directions)],
        SweepOp::Binary(..) => [2, 9][usize::from(directions)],
        _ => 0,
    }
}

/// An operation's slots: its own, the first number it leaves, then what it reads.
fn slots(op: &SweepOp, at: usize, left_at: usize) -> Vec<i64> {
    let mut slots = vec![at as i64, left_at as i64];
    let mut push = |slot: &u32| slots.push(i64::from(*slot));
    match op {
        SweepOp::Constant(_) => {}
        SweepOp::Fixed(a)
        | SweepOp::Random(a)
        | SweepOp::State(a)
        | SweepOp::Negate(a)
        | SweepOp::Unary(_, a) => push(a),
        SweepOp::Subtract(a, b)
        | SweepOp::Scale(a, b)
        | SweepOp::Multiply(a, b)
        | SweepOp::Binary(_, a, b) => {
            push(a);
            push(b);
        }
        SweepOp::Sum { terms, pairs } => {
            terms.iter().for_each(&mut push);
            for (a, b) in pairs {
                push(a);
                push(b);
            }
        }
    }
    slots
}

/// Whether two operations are one but for their slots.
fn alike(a: &SweepOp, b: &SweepOp) -> bool {
    match (a, b) {
        (SweepOp::Constant(a), SweepOp::Constant(b)) => a.to_bits() == b.to_bits(),
        (
            SweepOp::Sum { terms, pairs },
            SweepOp::Sum {
                terms: other_terms,
                pairs: other_pairs,
            },
        ) => terms.len() == other_terms.len() && pairs.len() == other_pairs.len(),
        (SweepOp::Unary(f, _), SweepOp::Unary(g, _)) => f == g,
        (SweepOp::Binary(f, ..), SweepOp::Binary(g, ..)) => f == g,
        _ => std::mem::discriminant(a) == std::mem::discriminant(b),
    }
}

/// `operations[at + q + k * length]` for `q < length` and `k < count`.
struct Repeat {
    at: usize,
    length: usize,
    count: usize,
}

/// A slot an operation names, at iteration `k` of its repeat and `j` of a list inside it:
/// `first + k * step + j * along`.
#[derive(Clone, Copy, PartialEq)]
struct Place {
    first: i64,
    step: i64,
    along: i64,
}

impl Place {
    fn minus(self, offset: usize) -> Self {
        Self {
            first: self.first - offset as i64,
            ..self
        }
    }

    fn text(self) -> String {
        let mut text = self.first.to_string();
        for (index, step) in [("k", self.step), ("j", self.along)] {
            if step != 0 {
                write!(text, "+{index}*({step})").expect("a string");
            }
        }
        text
    }
}

struct Writer<'a> {
    name: &'a str,
    program: &'a SweepProgram,
    directions: bool,
    /// Where each operation's numbers begin, among its own side's.
    left_at: Vec<usize>,
    text: String,
}

impl Writer<'_> {
    fn line(&mut self, line: &str) {
        self.text.push_str(line);
        self.text.push('\n');
    }

    fn held(&self, slot: i64) -> bool {
        (slot as usize) < self.program.first_stage
    }

    fn slots(&self, at: usize) -> Vec<i64> {
        slots(&self.program.operations[at], at, self.left_at[at])
    }

    /// `range` as repeats, longest cover first at each position.
    fn repeats(&self, range: std::ops::Range<usize>) -> Vec<Repeat> {
        let mut out = Vec::new();
        let mut at = range.start;
        while at < range.end {
            let mut best = Repeat {
                at,
                length: 1,
                count: 1,
            };
            for length in 1..=LONGEST_REPEAT.min((range.end - at) / 2) {
                let count = self.count(at, length, range.end);
                if count > 2 && count * length > best.count * best.length {
                    best = Repeat { at, length, count };
                }
            }
            at += best.length * best.count;
            out.push(best);
        }
        out
    }

    /// How many times the `length` operations at `at` repeat, every slot at an even distance and
    /// on one side of the first stage.
    fn count(&self, at: usize, length: usize, end: usize) -> usize {
        let mut count = usize::MAX;
        for q in 0..length {
            let first = self.slots(at + q);
            let mut steps: Option<Vec<i64>> = None;
            let mut here = 1;
            while at + q + here * length < end {
                let next = at + q + here * length;
                let (a, b) = (
                    &self.program.operations[at + q],
                    &self.program.operations[next],
                );
                if !alike(a, b) {
                    break;
                }
                let slots = self.slots(next);
                let moved: Vec<i64> = slots.iter().zip(&first).map(|(b, a)| b - a).collect();
                let steps = steps.get_or_insert_with(|| moved.clone());
                let even = moved
                    .iter()
                    .zip(steps.iter())
                    .all(|(m, s)| *m == here as i64 * s);
                let leaf = matches!(
                    a,
                    SweepOp::Fixed(_) | SweepOp::Random(_) | SweepOp::State(_)
                );
                let one_side = leaf
                    || slots[2..]
                        .iter()
                        .zip(&first[2..])
                        .all(|(b, a)| self.held(*a) == self.held(*b));
                if !even || !one_side {
                    break;
                }
                here += 1;
            }
            count = count.min(here);
        }
        count
    }

    fn places(&self, repeat: &Repeat, q: usize) -> Vec<Place> {
        let first = self.slots(repeat.at + q);
        let next = match repeat.count {
            1 => first.clone(),
            _ => self.slots(repeat.at + q + repeat.length),
        };
        first
            .into_iter()
            .zip(next)
            .map(|(first, next)| Place {
                first,
                step: next - first,
                along: 0,
            })
            .collect()
    }

    fn jet(&self, slot: Place) -> String {
        if self.held(slot.first) {
            format!("jet_load(h,hs,{})", slot.text())
        } else {
            format!("s[{}]", slot.minus(self.program.first_stage).text())
        }
    }

    fn value(&self, slot: Place) -> String {
        if self.held(slot.first) {
            format!("h[(long long)({})*JET_C*hs]", slot.text())
        } else {
            format!("s[{}].v[0]", slot.minus(self.program.first_stage).text())
        }
    }

    fn add_back(&self, slot: Place, cotangent: &str) -> String {
        if self.held(slot.first) {
            format!("jet_store_add(b,bs,{},{cotangent});", slot.text())
        } else {
            let at = slot.minus(self.program.first_stage).text();
            format!("t[{at}]=jet_add(t[{at}],{cotangent});")
        }
    }

    /// `write` of each `width` neighbours of `places` in order, as a loop where they stand at even
    /// distances.
    fn each(&self, places: &[Place], width: usize, write: impl Fn(&[Place]) -> String) -> String {
        let items: Vec<&[Place]> = places.chunks(width).collect();
        let distance = |at: usize| -> Vec<i64> {
            let (a, b) = (items[at], items[at + 1]);
            a.iter().zip(b).map(|(a, b)| b.first - a.first).collect()
        };
        let follows = |at: usize, first: usize| {
            items[at]
                .iter()
                .zip(items[first])
                .all(|(b, a)| b.step == a.step && self.held(a.first) == self.held(b.first))
        };
        let mut out = String::new();
        let mut at = 0;
        while at < items.len() {
            let mut end = at + 1;
            while end < items.len() && follows(end, at) && distance(end - 1) == distance(at) {
                end += 1;
            }
            if end - at > 3 {
                let apart = distance(at);
                let looped: Vec<Place> = items[at]
                    .iter()
                    .zip(apart)
                    .map(|(place, along)| Place { along, ..*place })
                    .collect();
                writeln!(out, "for(j=0;j<{};j++){{{}}}", end - at, write(&looped))
                    .expect("a string");
                at = end;
            } else {
                writeln!(out, "{}", write(items[at])).expect("a string");
                at += 1;
            }
        }
        out
    }

    /// One operation of the walk.
    fn walk(&self, op: &SweepOp, at: &[Place], begins: bool) -> String {
        let own = at[0];
        let store = |value: String| {
            if begins {
                format!("jet_store(h,hs,{},{value});", own.text())
            } else {
                let slot = own.minus(self.program.first_stage).text();
                format!("s[{slot}]={value};")
            }
        };
        // What the walk leaves beside the jet goes through `f`.
        let count = left(op, self.directions);
        let leave = match (count, begins) {
            (0, _) => String::new(),
            (_, true) => format!(
                "for(i=0;i<{count};i++)h[({}*JET_C+{}+i)*(long long)hs]=f[i];",
                self.program.first_stage,
                at[1].text()
            ),
            (_, false) => format!("for(i=0;i<{count};i++)d[{}+i]=f[i];", at[1].text()),
        };
        match op {
            SweepOp::Constant(value) => store(format!("jet_of({})", literal(*value))),
            SweepOp::Fixed(_) => store(format!("jet_of(fixed[({})*(long long)fs])", at[2].text())),
            SweepOp::Random(_) => store(format!("jet_load(random,rs,{})", at[2].text())),
            SweepOp::State(_) => store(format!("y[{}]", at[2].text())),
            SweepOp::Sum { terms, .. } => {
                let (terms, pairs) = at[2..].split_at(terms.len());
                let mut text = String::from("{Jet sum=jet_of(0.0);\n");
                text += &self.each(terms, 1, |term| {
                    format!("sum=jet_add(sum,{});", self.jet(term[0]))
                });
                text += &self.each(pairs, 2, |pair| {
                    let (factor, moving) = (self.value(pair[0]), self.jet(pair[1]));
                    format!("sum=jet_add(sum,jet_scaled({factor},{moving}));")
                });
                text + &store("sum".into()) + "}"
            }
            SweepOp::Subtract(..) => store(format!(
                "jet_subtract({},{})",
                self.jet(at[2]),
                self.jet(at[3])
            )),
            SweepOp::Negate(_) => store(format!(
                "jet_add(jet_of(0.0),jet_scaled(-1.0,{}))",
                self.jet(at[2])
            )),
            SweepOp::Scale(..) => store(format!(
                "jet_add(jet_of(0.0),jet_scaled({},{}))",
                self.value(at[2]),
                self.jet(at[3])
            )),
            SweepOp::Multiply(..) => store(format!(
                "jet_multiply({},{})",
                self.jet(at[2]),
                self.jet(at[3])
            )),
            SweepOp::Unary(function, _) => {
                let value = match function {
                    SweepFunction::Exp => "v=m_exp(x.v[0]);m_exp_outer(v,f);".into(),
                    SweepFunction::Tanh => "v=m_tanh(x.v[0]);m_tanh_outer(v,f);".into(),
                    SweepFunction::Expit => "v=m_expit(x.v[0]);m_expit_outer(v,f);".into(),
                    SweepFunction::Softplus => {
                        "v=m_softplus(x.v[0]);m_softplus_outer(m_expit(x.v[0]),f);".into()
                    }
                    SweepFunction::Reciprocal => "v=1.0/x.v[0];m_reciprocal_outer(v,f);".into(),
                    SweepFunction::Recorded(at) => {
                        format!("if(!{}_f{at}(x.v[0],0.0,&v,f))return 0;", self.name)
                    }
                };
                let x = self.jet(at[2]);
                format!("{{Jet x={x};double v,f[3];{value}{}}}", store("jet_unary(x,v,f)".into()) + &leave)
            }
            SweepOp::Binary(function, ..) => format!(
                "{{Jet x={},z={};double v,f[9];if(!{}_f{function}(x.v[0],z.v[0],&v,f))return 0;{}}}",
                self.jet(at[2]),
                self.jet(at[3]),
                self.name,
                store("jet_binary(x,z,v,f)".into()) + &leave
            ),
        }
    }

    /// One operation of the transpose, where its cotangent `o` is not zero.
    fn pull(&self, op: &SweepOp, at: &[Place], ends: bool) -> String {
        let own = at[0];
        let cotangent = if ends {
            format!("jet_load(b,bs,{})", own.text())
        } else {
            format!("t[{}]", own.minus(self.program.first_stage).text())
        };
        let scaled = |slot: Place| format!("jet_scaled({},o)", self.value(slot));
        let from = |slot: Place| format!("jet_pull_factor({},o)", self.jet(slot));
        let left = |f: &str, count: usize| {
            if ends {
                format!(
                    "double {f}[9];for(i=0;i<{count};i++){f}[i]=h[({}*JET_C+{}+i)*(long long)hs];",
                    self.program.first_stage,
                    at[1].text()
                )
            } else {
                format!("const double *{f}=d+{};", at[1].text())
            }
        };
        let text = match op {
            SweepOp::Constant(_) => return String::new(),
            SweepOp::Fixed(_) => format!("jet_store_add(fixed,fs,{},o);", at[2].text()),
            SweepOp::Random(_) => format!("jet_store_add(random,rs,{},o);", at[2].text()),
            SweepOp::State(_) => {
                let slot = at[2].text();
                format!("y[{slot}]=jet_add(y[{slot}],o);")
            }
            SweepOp::Sum { terms, .. } => {
                let (terms, pairs) = at[2..].split_at(terms.len());
                self.each(terms, 1, |term| self.add_back(term[0], "o"))
                    + &self.each(pairs, 2, |pair| {
                        self.add_back(pair[0], &from(pair[1]))
                            + &self.add_back(pair[1], &scaled(pair[0]))
                    })
            }
            SweepOp::Subtract(..) => {
                self.add_back(at[2], "o") + &self.add_back(at[3], "jet_scaled(-1.0,o)")
            }
            SweepOp::Negate(_) => self.add_back(at[2], "jet_scaled(-1.0,o)"),
            SweepOp::Scale(..) => {
                self.add_back(at[2], &from(at[3])) + &self.add_back(at[3], &scaled(at[2]))
            }
            SweepOp::Multiply(..) => {
                self.add_back(at[2], &from(at[3])) + &self.add_back(at[3], &from(at[2]))
            }
            SweepOp::Unary(function, _) => {
                let outer = |name: &str, slot: Place| {
                    format!("double f[3];m_{name}_outer({},f);", self.value(slot))
                };
                let f = match function {
                    SweepFunction::Exp => outer("exp", own),
                    SweepFunction::Tanh => outer("tanh", own),
                    SweepFunction::Expit => outer("expit", own),
                    SweepFunction::Reciprocal => outer("reciprocal", own),
                    SweepFunction::Softplus => {
                        let slope = left("g", 1);
                        format!("double f[3];{slope}m_softplus_outer(g[0],f);")
                    }
                    SweepFunction::Recorded(_) => left("f", [1, 3][usize::from(self.directions)]),
                };
                let x = self.jet(at[2]);
                format!(
                    "{{{f}{}}}",
                    self.add_back(at[2], &format!("jet_pull_unary({x},f,o)"))
                )
            }
            SweepOp::Binary(..) => {
                let (x, z) = (self.jet(at[2]), self.jet(at[3]));
                format!(
                    "{{{}Jet x={x},z={z};{}{}}}",
                    left("f", [2, 9][usize::from(self.directions)]),
                    self.add_back(at[2], "jet_pull_binary(0,x,z,f,o)"),
                    self.add_back(at[3], "jet_pull_binary(1,x,z,f,o)")
                )
            }
        };
        format!("{{Jet o={cotangent};if(!jet_is_zero(o)){{\n{text}}}}}")
    }

    fn walk_all(&mut self, range: std::ops::Range<usize>, begins: bool) {
        for repeat in self.repeats(range) {
            let mut text: String = (0..repeat.length)
                .map(|q| {
                    let op = &self.program.operations[repeat.at + q];
                    self.walk(op, &self.places(&repeat, q), begins) + "\n"
                })
                .collect();
            if repeat.count > 1 {
                text = format!("for(k=0;k<{};k++){{\n{text}}}", repeat.count);
            }
            self.line(&text);
        }
    }

    fn pull_all(&mut self, range: std::ops::Range<usize>, ends: bool) {
        for repeat in self.repeats(range).into_iter().rev() {
            let mut text: String = (0..repeat.length)
                .rev()
                .map(|q| {
                    let op = &self.program.operations[repeat.at + q];
                    self.pull(op, &self.places(&repeat, q), ends) + "\n"
                })
                .collect();
            if repeat.count > 1 {
                text = format!("for(k={};k>=0;k--){{\n{text}}}", repeat.count - 1);
            }
            self.line(&text);
        }
    }
}

/// `function` as `int NAME_f(double x, double z, double *value, double *f)`: 0 where the walk has
/// no value there or takes another path.
fn function_source(
    name: &str,
    function: &ScalarProgram,
    directions: bool,
) -> Result<String, EmitRefusal> {
    let mut kept = function.clone();
    if !directions {
        kept.outputs.truncate(1 + function.inputs);
    }
    body(
        format!(
            "FN_CALLED int {name}(double x, double z, double *value, double *f) {{\nint stop=0;\n"
        ),
        &kept,
        |input| ["x", "z"][input as usize].into(),
        |output| match output {
            0 => "*value".into(),
            output => format!("f[{}]", output - 1),
        },
    )
}

/// The source of `program` over [`JETS`] with `directions` where `JET_C` exceeds one, and what a
/// lane holds for it. `h` and `b` are the lane's ([`Room`]), strided like every array here but a
/// stage's own; each walk returns 0 where the engine's walk fails or takes another path.
///
/// - `int NAME_begin(fixed, fs, random, rs, h, hs)`: the leaves of a segment;
/// - `int NAME_stage(h, hs, y, s, d, out)`: a stage's walk into `s` and `d`, its outputs in `out`;
/// - `void NAME_pull(h, hs, s, d, cotangent, t, b, bs, y)`: adds the state's cotangents to `y` and
///   what reaches the segment's own operations to `b`; `t` is the stage's room;
/// - `void NAME_end(h, hs, b, bs, fixed, fs, random, rs)`: adds the leaves' cotangents, as jets.
pub fn source(
    name: &str,
    program: &SweepProgram,
    directions: bool,
) -> Result<(String, Room), EmitRefusal> {
    let mut left_at = Vec::with_capacity(program.operations.len());
    let mut numbers = [0, 0];
    for (at, op) in program.operations.iter().enumerate() {
        let side = &mut numbers[usize::from(at >= program.first_stage)];
        left_at.push(*side);
        *side += left(op, directions);
    }
    let mut writer = Writer {
        name,
        program,
        directions,
        left_at,
        text: String::new(),
    };
    for (at, function) in program.functions.iter().enumerate() {
        let text = function_source(&format!("{name}_f{at}"), function, directions)?;
        writer.line(&text);
    }
    let (first, all) = (program.first_stage, program.operations.len());
    const INDICES: &str = "int i,j,k;(void)i;(void)j;(void)k;";
    writer.line(&format!(
        "FN_CALLED int {name}_begin(const double *fixed, int fs, const double *random, int rs, \
         double *h, int hs) {{ {INDICES}"
    ));
    writer.walk_all(0..first, true);
    writer.line(&format!(
        "return 1;\n}}\nFN_CALLED int {name}_stage(const double *h, int hs, const Jet *y, Jet *s, \
         double *d, Jet *out) {{ {INDICES}"
    ));
    writer.walk_all(first..all, false);
    let place = |slot: u32| Place {
        first: i64::from(slot),
        step: 0,
        along: 0,
    };
    for (at, &slot) in program.outputs.iter().enumerate() {
        let value = writer.jet(place(slot));
        writer.line(&format!("out[{at}]={value};"));
    }
    writer.line(&format!(
        "return 1;\n}}\nFN_CALLED void {name}_pull(const double *h, int hs, const Jet *s, \
         const double *d, const Jet *cotangent, Jet *t, double *b, int bs, Jet *y) {{ {INDICES}\n\
         for(i=0;i<{};i++)t[i]=jet_of(0.0);",
        all - first
    ));
    for (at, &slot) in program.outputs.iter().enumerate() {
        let add = writer.add_back(place(slot), &format!("cotangent[{at}]"));
        writer.line(&add);
    }
    writer.pull_all(first..all, false);
    writer.line(&format!(
        "}}\nFN_CALLED void {name}_end(const double *h, int hs, double *b, int bs, \
         double *fixed, int fs, double *random, int rs) {{ {INDICES}"
    ));
    writer.pull_all(0..first, true);
    writer.line("}");
    Ok((
        writer.text,
        Room {
            jets: first,
            numbers: numbers[0],
            stage_jets: all - first,
            stage_numbers: numbers[1],
        },
    ))
}
