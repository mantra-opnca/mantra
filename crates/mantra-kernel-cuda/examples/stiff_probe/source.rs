//! The solver of one problem as text that is C and CUDA C++: the recorded right-hand side, the
//! differences over the compiled pattern and the elimination in the row orders met, written out
//! over `drive.h`.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

use mantra_engine::ode_batch::OdeBatchProblem;
use mantra_kernel_cuda::emit::{function_source, EmitRefusal, MATH};
use mantra_model::lanes::recorded::{ScalarOp, ScalarProgram, ScalarScratch};

/// `rodas4::RODAS4`'s rows; a transcription error shows in the bits.
const A: &str = "{{0,0,0,0,0},{1.544,0,0,0,0},{0.9466785280815826,0.2557011698983284,0,0,0},\
{3.314825187068521,2.896124015972201,0.9986419139977817,0,0},\
{1.221224509226641,6.019134481288629,12.53708332932087,-0.687886036105895,0},\
{1.221224509226641,6.019134481288629,12.53708332932087,-0.687886036105895,1.0}}";
const C: &str = "{{0,0,0,0,0},{-5.6688,0,0,0,0},{-2.430093356833875,-0.2063599157091915,0,0,0},\
{-0.1073529058151375,-9.594562251023355,-20.47028614809616,0,0},\
{7.496443313967647,-10.24680431464352,-33.99990352819905,11.7089089320616,0},\
{8.083246795921522,-7.981132988064893,-31.52159432874371,16.31930543123136,-6.058818238834054}}";
const H: &str = "{{10.12623508344586,-7.487995877610167,-34.80091861555747,-7.992771707568823,1.025137723295662},\
{-0.6762803392801253,6.087714651680015,16.43084320892478,24.76722511418386,-6.594389125716872}}";

/// How a text is written. No choice but `hollow` changes a result.
#[derive(Debug, Clone, Copy, Default)]
pub struct Choices {
    /// The kernel of `hollow.h`, of this many steps, which gives no result.
    pub hollow: Option<u64>,
    /// Try the recorded path that last held before the others.
    pub remember: bool,
    /// Evaluate what a path computes from the leaves alone once a lane, before the solve.
    pub hoist: bool,
    /// Hold the stage matrix and its factors in the device's memory, not in a thread's own.
    pub global_work: bool,
    /// Write the generated functions but the right-hand side into their caller.
    pub inline: bool,
    /// The phase to do twice: 1 the stages' right-hand sides, 2 the differences, 3 the
    /// elimination, 4 the solves.
    pub twice: u32,
    /// Form a stage's sums one state at a time, not one term at a time.
    pub fuse: bool,
    /// How an elimination is written out.
    pub factors: Factors,
    /// Order a path's instructions by the output that needs them, and write each output once known.
    pub sink: bool,
    /// Keep the stepper's loops as loops: less code, and more instructions run.
    pub rolled: bool,
    /// Another numerical method (`drive_fixed.h`): one fixed elimination order, no pivoting.
    pub fixed: Option<Held>,
}

/// What a fixed elimination's matrix, right-hand sides and increments are held in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Held {
    Double,
    Single,
}

/// The order an elimination is written in. An entry's own operations and their order are the same.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum Factors {
    /// Row by row under each pivot, every intermediate written to the matrix.
    #[default]
    Written,
    /// The same with the intermediates in variables, the matrix written at the end.
    Variables,
    /// Column by column, a column in variables and the factors before it read from the matrix.
    Columns,
    /// The same, those reads held to the matrix so that no compiler keeps them in registers.
    ColumnsRead,
    /// Row by row, one loop over tables for every row order; so are the solves.
    Tables,
}

/// What a recorded path computes from the leaves alone, and where its values stand among a lane's
/// leaves: `at` holds 1 where its guards hold, and its outputs follow.
pub struct Hoisted {
    program: ScalarProgram,
    at: usize,
}

/// A problem's text and what one lane does in it.
pub struct Solver {
    pub choices: Choices,
    pub hoisted: Vec<Hoisted>,
    /// Numbers a lane has in the device's memory for its matrices.
    pub work: usize,
    pub text: String,
    pub colours: usize,
    pub filled: usize,
    pub count: Count,
}

/// Double-precision operations: additions and multiplications, divisions, square roots, and calls
/// of the elementary functions.
#[derive(Debug, Clone, Copy, Default)]
pub struct Count {
    /// One evaluation of the arm recorded last, which a solve past its start is in.
    pub rhs: [u64; 3],
    /// One attempt, its right-hand sides apart.
    pub attempt: [u64; 3],
    pub evaluations: u64,
}

impl Count {
    /// An attempt's additions and multiplications, and its divisions. A call of an elementary
    /// function is 25 of the first and one of the second.
    pub fn of_attempt(&self) -> [f64; 2] {
        let of = |c: [u64; 3]| [(c[0] + 25 * c[2]) as f64, (c[1] + c[2]) as f64];
        let (rhs, rest) = (of(self.rhs), of(self.attempt));
        [0, 1].map(|at| self.evaluations as f64 * rhs[at] + rest[at])
    }
}

/// `rodas4_jet_sparse::JacobianPattern::new`'s groups.
fn colour(rows: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = rows.len();
    let mut groups: Vec<(Vec<usize>, Vec<bool>)> = Vec::new();
    for column in 0..n {
        let readers: Vec<usize> = (0..n).filter(|&row| rows[row].contains(&column)).collect();
        let free = groups
            .iter()
            .position(|(_, taken)| readers.iter().all(|&row| !taken[row]));
        let at = free.unwrap_or_else(|| {
            groups.push((Vec::new(), vec![false; n]));
            groups.len() - 1
        });
        groups[at].0.push(column);
        readers.iter().for_each(|&row| groups[at].1[row] = true);
    }
    groups.into_iter().map(|(columns, _)| columns).collect()
}

/// The solver as `choices` say. `orders` are the row orders eliminations are written out in: a lane
/// that partial pivoting gives another falls to a loop.
pub fn source(
    problem: &OdeBatchProblem,
    rows: &[Vec<usize>],
    orders: &[Vec<usize>],
    choices: Choices,
) -> Result<Solver, EmitRefusal> {
    let (n, hollow) = (problem.compartments, choices.hollow);
    let mut text = format!(
        "{}\n#define N {n}\n#define BUDGET {}\n#define RTOL {:?}\n#define A_ROWS {A}\n#define C_ROWS {C}\n#define H_ROWS {H}\n",
        match hollow {
            Some(steps) => format!("#define HOLLOW {steps}
{}", include_str!("hollow.h")),
            None => format!("{MATH}
typedef double real;"),
        },
        problem.step_budget,
        problem.relative_tolerance,
    );
    let mut line = |line: String| writeln!(text, "{line}").expect("a string");
    if choices.global_work {
        line("#define GLOBAL_WORK".into());
    }
    if choices.fuse {
        line("#define FUSED".into());
    }
    line("#ifdef __CUDACC__\n#define TABLE static __constant__ const\n#else\n#define TABLE static const\n#endif".into());
    line(if choices.rolled {
        "#ifdef __CUDACC__\n#define ROLLED _Pragma(\"unroll 1\")\n#else\n#define ROLLED\n#endif"
            .into()
    } else {
        "#define ROLLED".into()
    });
    if choices.twice > 0 {
        line(format!("#define TWICE {}", choices.twice));
    }
    line(if choices.global_work {
        "#define W(i) w[(long long)(i)*ws]\n#define B(i) b[(long long)(i)*ws]".into()
    } else {
        "#define W(i) w[i]\n#define B(i) b[i]".into()
    });
    let mut hoisted: Vec<Hoisted> = Vec::new();
    let mut leaves = problem.leaves;
    let mut first = Count::default();
    for (at, arm) in problem.arms.iter().enumerate() {
        let states = problem.state_compartments.len();
        let (arm, own) = if choices.hoist {
            let (own, rest) = split(arm, problem.leaves, states);
            let at = leaves;
            leaves += 1 + own.outputs.len();
            hoisted.push(Hoisted { program: own, at });
            (rest, Some(at))
        } else {
            (arm.clone(), None)
        };
        first.rhs = operations(&arm);
        let arm = if choices.sink { by_output(&arm) } else { arm };
        let mut body = function_source(&format!("arm{at}"), &arm)?;
        if choices.sink {
            body = outputs_when_known(&body);
        }
        if let Some(own) = own {
            // Its inputs past the states are the leaves that follow `own`.
            for value in 0..arm.inputs - problem.leaves - states {
                body = body.replace(
                    &format!("=in[{}*in_stride]", problem.leaves + states + value),
                    &format!("=in[{}*in_stride ]", own + 1 + value),
                );
            }
            body = body.replacen(
                "int stop=0;",
                &format!("int stop=0;\nif(in[{own}*in_stride ]!=(double)1.0)return 0;"),
                1,
            );
        }
        for (state, compartment) in problem.state_compartments.iter().enumerate() {
            body = body.replace(
                &format!("=in[{}*in_stride]", problem.leaves + state),
                &format!("=y[{compartment}]"),
            );
        }
        if hollow.is_some() {
            // No guard means anything over the hollow arithmetic; its test is still made.
            body = body
                .replace(")return 0;", ")stop++;")
                .replace("if(stop)stop++;", "if(stop==-1)return 0;");
        }
        line(
            body.replacen(
                "const double *in, int in_stride",
                "const double *in, int in_stride, const double *y",
                1,
            )
            .replace("*out_stride]", "]")
            .replacen(", int out_stride", "", 1),
        );
    }
    line(
        "FN_CALLED int rhs(const double *leaf, int stride, int *arm, const double *y, double *out) {"
            .into(),
    );
    if choices.remember {
        line("switch(*arm){".into());
        for at in 0..problem.arms.len() {
            line(format!(
                "case {at}:if(arm{at}(leaf, stride, y, out))return 1;break;"
            ));
        }
        line("}".into());
    }
    for at in 0..problem.arms.len() {
        let test = if choices.remember {
            format!("*arm!={at}&&")
        } else {
            String::new()
        };
        line(format!(
            "if({test}arm{at}(leaf, stride, y, out)){{*arm={at};return 1;}}"
        ));
    }
    line("return 0;\n}".into());
    if let Some(held) = choices.fixed {
        line(format!(
            "typedef {} num;",
            match held {
                Held::Double => "double",
                Held::Single => "float",
            }
        ));
    }
    line("FN double atol_of(int i) { switch (i) {".into());
    for (i, tolerance) in problem.absolute_tolerances.iter().enumerate() {
        line(format!("case {i}: return {tolerance:?};"));
    }
    line("} return 0.0; }".into());
    line("FN double m_max(double a, double b) { return a > b ? a : (b == b ? b : a); }".into());
    line("FN double m_min(double a, double b) { return a < b ? a : (b == b ? b : a); }".into());

    // The stage matrix: the pattern and the diagonal.
    let own: Vec<BTreeSet<usize>> = rows
        .iter()
        .enumerate()
        .map(|(at, row)| row.iter().copied().chain([at]).collect())
        .collect();
    let (base, base_count) = numbered(&own);
    line(format!("#define BASE {base_count}"));
    let mut attempt = [0u64; 3];
    if choices.fixed.is_some() {
        let groups = colour(rows);
        // Double precision keeps ten digits at 1e-6; single keeps five at 1e-2.
        let floor = std::env::var("PIVOT_FLOOR").map_or(
            if choices.fixed == Some(Held::Double) {
                1e-6
            } else {
                1e-2
            },
            |text| text.parse().unwrap(),
        );
        line("#define BASE 0".into());
        let (written, filled) = fixed(rows, &own, &groups, floor);
        line(written);
        line(format!("#define FILLED {filled}"));
        let drive = include_str!("drive.h");
        let shared = drive.split("/* `JetLu::factor`").next().expect("a drive");
        text.push_str(shared);
        text.push_str(include_str!("drive_fixed.h"));
        return Ok(Solver {
            text,
            choices,
            hoisted,
            work: 1,
            colours: groups.len(),
            filled,
            count: Count {
                rhs: first.rhs,
                attempt,
                evaluations: 1 + groups.len() as u64 + 5,
            },
        });
    }

    // `-J`: `0 * -1` where the pattern has no entry.
    let groups = colour(rows);
    line("FN_CALLED int jacobian(const double *leaf, int stride, int *arm, double *y, const double *f0, double *w, int ws) {\ndouble f1[N];".into());
    for column in 0..n {
        line(format!("const double b{column}=y[{column}],s{column}=(double)1.4901161193847656e-8*m_max(m_abs(b{column}),1e-8),q{column}=(double)1.0/s{column};"));
    }
    for (row, columns) in own.iter().enumerate() {
        for column in columns.iter().filter(|column| !rows[row].contains(column)) {
            line(format!("W({})=-0.0;", base[row][*column]));
        }
    }
    for columns in &groups {
        for column in columns {
            line(format!("y[{column}]=b{column}+s{column};"));
        }
        line("if(!rhs(leaf,stride,arm,y,f1))return 0;".into());
        for column in columns {
            line(format!("y[{column}]=b{column};"));
            for (row, _) in rows
                .iter()
                .enumerate()
                .filter(|(_, row)| row.contains(column))
            {
                line(format!(
                    "W({})=((f1[{row}]-f0[{row}])*q{column})*-1.0;",
                    base[row][*column]
                ));
                attempt[0] += 3;
            }
        }
    }
    line("return 1;\n}".into());
    attempt[0] += 2 * n as u64;
    attempt[1] += n as u64;

    line("FN void add_diagonal(double *w, double value, int ws) {".into());
    for (i, slots) in base.iter().enumerate() {
        line(format!("W({0})=W({0})+value;", slots[i]));
    }
    line("}".into());
    attempt[0] += n as u64;
    let written: Vec<Elimination> = orders
        .iter()
        .enumerate()
        .map(|(at, order)| elimination(at, order, &own, &base, hollow.is_some(), choices.factors))
        .collect();
    let tables = choices.factors == Factors::Tables;
    if tables {
        line(tabled(orders, &own, &base));
    } else {
        written.iter().for_each(|one| line(one.text.clone()));
    }
    let filled = written.iter().map(|one| one.filled).max().unwrap_or(1);
    line(format!("#define FILLED {filled}"));
    line("FN int factor(const double *b, double *w, int hint, int ws) {".into());
    if hollow.is_some() {
        line("return factor0(b,w,ws);\n}".into());
    } else {
        line("switch(hint){".into());
        for at in (0..orders.len()).filter(|_| !tables) {
            line(format!(
                "case {at}:if(factor{at}(b,w,ws))return {at};break;"
            ));
        }
        line("}".into());
        for at in (0..orders.len()).filter(|_| !tables) {
            line(format!("if(hint!={at}&&factor{at}(b,w,ws))return {at};"));
        }
        if tables {
            let count = orders.len();
            line(format!(
                "int at;if(hint<{count}&&factor_by(b,w,ws,hint))return hint;\n\
                 for(at=0;at<{count};at++)if(at!=hint&&factor_by(b,w,ws,at))return at;"
            ));
        }
        line("return -1;\n}".into());
    }
    line("FN void solve(const double *w, double *b, int order, int ws) {\nswitch(order){".into());
    for at in (0..orders.len()).filter(|_| !tables) {
        line(format!("case {at}:solve{at}(w,b,ws);break;"));
    }
    if tables {
        line("default:solve_by(w,b,ws,order);".into());
    }
    line(
        "}\n}\nFN void spread(const double *w, double *a, int ws) {\nint i;for(i=0;i<N*N;i++)a[i]=-0.0;"
            .into(),
    );
    for (row, columns) in own.iter().enumerate() {
        for &col in columns {
            line(format!("a[{}]=W({});", row * n + col, base[row][col]));
        }
    }
    line("}".into());
    // The first order's, or a dense elimination's.
    let dense = (n * n - n) as u64;
    let [sums, divisions, off_diagonal] = written
        .first()
        .map_or([dense * (2 * n as u64 - 1) / 3, dense / 2, dense], |one| {
            one.count
        });
    attempt[0] += sums;
    attempt[1] += divisions;
    attempt[0] += 6 * 2 * off_diagonal;
    attempt[1] += 6 * n as u64;
    // Stage points and right-hand sides (15 products and sums each), the end, the norm.
    attempt[0] += n as u64 * (4 * 14 + 1 + 5) + 6;
    attempt[1] += n as u64 + 16;
    attempt[2] += 2;

    text.push_str(&include_str!("drive.h").replace("#define PIVOT_FLOOR 1e-300\n", ""));
    let text = text.replacen("#define N ", "#define PIVOT_FLOOR 1e-300\n#define N ", 1);
    let text = if choices.inline {
        let generated = ["jacobian", "factor", "solve"];
        generated.iter().fold(text, |text, name| {
            ["int", "void"].iter().fold(text, |text, kind| {
                let called = format!("FN_CALLED {kind} {name}");
                text.replace(&called, &format!("FN __forceinline__ {kind} {name}"))
            })
        })
    } else {
        text
    };
    Ok(Solver {
        text,
        choices,
        hoisted,
        work: base_count + filled,
        colours: groups.len(),
        filled,
        count: Count {
            rhs: first.rhs,
            attempt,
            evaluations: 1 + groups.len() as u64 + 5,
        },
    })
}

/// `jacobian`, `factor` and `solve` of `drive_fixed.h`: rows and columns in one order, the state
/// that couples the fewest others left next, and no exchange.
fn fixed(
    rows: &[Vec<usize>],
    own: &[BTreeSet<usize>],
    groups: &[Vec<usize>],
    floor: f64,
) -> (String, usize) {
    let n = rows.len();
    let mut couples: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for (row, columns) in own.iter().enumerate() {
        for &column in columns.iter().filter(|&&column| column != row) {
            couples[row].insert(column);
            couples[column].insert(row);
        }
    }
    let mut left: BTreeSet<usize> = (0..n).collect();
    let mut order = Vec::new();
    while let Some(&next) = left.iter().min_by_key(|&&state| couples[state].len()) {
        left.remove(&next);
        order.push(next);
        let around = std::mem::take(&mut couples[next]);
        for &one in &around {
            couples[one].extend(around.iter().filter(|&&other| other != one));
            couples[one].remove(&next);
        }
    }
    let mut place = vec![0; n];
    order
        .iter()
        .enumerate()
        .for_each(|(at, &state)| place[state] = at);
    let ordered: Vec<BTreeSet<usize>> = order
        .iter()
        .map(|&state| own[state].iter().map(|&column| place[column]).collect())
        .collect();
    let filled = fill(&(0..n).collect::<Vec<_>>(), &ordered);
    let (slots, count) = numbered(&filled);
    let mut text = String::new();
    let mut line = |line: String| writeln!(text, "{line}").expect("a string");
    line("FN_CALLED int jacobian(const double *leaf, int stride, int *arm, double *y, const double *f0, num *w) {\ndouble f1[N];".into());
    for column in 0..n {
        line(format!("const double b{column}=y[{column}],s{column}=(double)1.4901161193847656e-8*m_max(m_abs(b{column}),1e-8),q{column}=(double)1.0/s{column};"));
    }
    line(format!("int i;for(i=0;i<{count};i++)w[i]=(num)0;"));
    for columns in groups {
        for column in columns {
            line(format!("y[{column}]=b{column}+s{column};"));
        }
        line("if(!rhs(leaf,stride,arm,y,f1))return 0;".into());
        for column in columns {
            line(format!("y[{column}]=b{column};"));
            for (row, _) in rows
                .iter()
                .enumerate()
                .filter(|(_, row)| row.contains(column))
            {
                line(format!(
                    "w[{}]=(num)(((f1[{row}]-f0[{row}])*q{column})*-1.0);",
                    slots[place[row]][place[*column]]
                ));
            }
        }
    }
    // A pivot is refused where `floor` of the digits are lost: in making it (it is small beside the
    // terms it is the sum of), or from the entry it replaces (they are large beside that entry, as
    // after a small pivot). Neither ratio depends on the units of the states.
    line(format!(
        "return 1;\n}}\nFN_CALLED int factor(num *w, double shift) {{\nnum m,v,e;const num floor=(num){floor:e};"
    ));
    for (i, slots) in slots.iter().enumerate() {
        line(format!(
            "num d{i}=(num)(shift+m_abs((double)w[{0}])),g{i}=(num)0;w[{0}]=(num)((double)w[{0}]+shift);const num o{i}=w[{0}];",
            slots[i]
        ));
    }
    for col in 0..n {
        let pivot = slots[col][col];
        line(format!(
            "v=w[{pivot}];if(!((num)m_abs((double)v)>floor*(d{col}+g{col})&&(num)m_abs((double)o{col})>=floor*g{col}))return 0;"
        ));
        for row in (col + 1..n).filter(|&row| filled[row].contains(&col)) {
            line(format!("m=w[{0}]/v;w[{0}]=m;", slots[row][col]));
            for &k in filled[col].range(col + 1..) {
                if k == row {
                    line(format!(
                        "e=m*w[{1}];g{row}=g{row}+(num)m_abs((double)e);w[{0}]=w[{0}]-e;",
                        slots[row][k], slots[col][k]
                    ));
                } else {
                    line(format!(
                        "w[{0}]=w[{0}]-m*w[{1}];",
                        slots[row][k], slots[col][k]
                    ));
                }
            }
        }
    }
    line("return 1;\n}\nFN_CALLED void solve(const num *w, num *b) {".into());
    for row in 0..n {
        line(format!("num x{row}=b[{}];", order[row]));
        for &col in filled[row].range(..row) {
            line(format!("x{row}=x{row}-w[{}]*x{col};", slots[row][col]));
        }
    }
    for row in (0..n).rev() {
        for &col in filled[row].range(row + 1..) {
            line(format!("x{row}=x{row}-w[{}]*x{col};", slots[row][col]));
        }
        line(format!("x{row}=x{row}/w[{}];", slots[row][row]));
    }
    for row in 0..n {
        line(format!("b[{}]=x{row};", order[row]));
    }
    line("}".into());
    (text, count)
}

/// A number for every entry of a pattern, row by row, and how many.
fn numbered(pattern: &[BTreeSet<usize>]) -> (Vec<Vec<usize>>, usize) {
    let mut slots = vec![vec![usize::MAX; pattern.len()]; pattern.len()];
    let mut count = 0;
    for (row, columns) in pattern.iter().enumerate() {
        for &column in columns {
            slots[row][column] = count;
            count += 1;
        }
    }
    (slots, count)
}

struct Elimination {
    text: String,
    filled: usize,
    /// Additions and multiplications, divisions, and entries off the diagonal.
    count: [u64; 3],
}

/// The rows of `own` in `order` with what elimination fills in.
fn fill(order: &[usize], own: &[BTreeSet<usize>]) -> Vec<BTreeSet<usize>> {
    let mut filled: Vec<BTreeSet<usize>> = order.iter().map(|&row| own[row].clone()).collect();
    for col in 0..order.len() {
        let pivot: Vec<usize> = filled[col].range(col + 1..).copied().collect();
        let below = filled.iter_mut().skip(col + 1);
        below
            .filter(|row| row.contains(&col))
            .for_each(|row| row.extend(&pivot));
    }
    filled
}

/// `factor_by` and `solve_by`: [`elimination`]'s operations in its order, from tables with a part for
/// every row order, so that lanes of different orders run the same instructions.
fn tabled(orders: &[Vec<usize>], own: &[BTreeSet<usize>], base: &[Vec<usize>]) -> String {
    let n = own.len();
    // Where an order's part of each table starts; then its slots' sources and columns, its rows'
    // first and diagonal slots, its pivots' entries below, and where each update lands.
    let mut starts = Vec::new();
    let (mut from, mut column, mut first, mut diagonal) = (vec![], vec![], vec![], vec![]);
    let (mut rows, mut below, mut entries, mut updates) = (vec![], vec![], vec![], vec![]);
    for order in orders {
        let filled = fill(order, own);
        let (slots, count) = numbered(&filled);
        starts.extend([from.len(), entries.len(), updates.len(), count]);
        let mut places: Vec<usize> = (0..n).collect();
        for (row, columns) in filled.iter().enumerate() {
            rows.push(order[row]);
            first.push(slots[row][*columns.first().expect("a diagonal")]);
            diagonal.push(slots[row][row]);
            for &col in columns {
                let source = base[order[row]][col];
                from.push(if source == usize::MAX { 65535 } else { source });
                column.push(col);
            }
        }
        for col in 0..n {
            let place = places.iter().position(|&row| row == order[col]);
            let place = place.expect("a row");
            let under: Vec<usize> = (col + 1..n)
                .filter(|&row| filled[row].contains(&col))
                .collect();
            below.push(under.len());
            for row in under {
                // A row that stood above the pivot's comes up when it is as large.
                let stood = places.iter().position(|&at| at == order[row]);
                let earlier = usize::from(stood.expect("a row") < place);
                entries.push(slots[row][col] | earlier << 15);
                updates.extend(filled[col].range(col + 1..).map(|&k| slots[row][k]));
            }
            places.swap(col, place);
        }
    }
    let table = |name: &str, values: &[usize]| {
        let values: Vec<String> = values.iter().chain([&0]).map(usize::to_string).collect();
        format!("TABLE unsigned short {name}[]={{{}}};\n", values.join(","))
    };
    [
        table("T_START", &starts),
        table("T_FROM", &from),
        table("T_COL", &column),
        table("T_FIRST", &first),
        table("T_DIAG", &diagonal),
        table("T_ROW", &rows),
        table("T_BELOW", &below),
        table("T_ENTRY", &entries),
        table("T_UPDATE", &updates),
    ]
    .concat()
        + r"
FN_CALLED int factor_by(const double *b, double *w, int ws, int at) {
    const int slots = T_START[4 * at], count = T_START[4 * at + 3];
    int entry = T_START[4 * at + 1], update = T_START[4 * at + 2], i, col, k;
    ROLLED for (i = 0; i < count; i++) {
        const int from = T_FROM[slots + i];
        W(i) = from == 65535 ? -0.0 : B(from);
    }
    ROLLED for (col = 0; col < N; col++) {
        const int d = T_DIAG[at * N + col], below = T_BELOW[at * N + col];
        const int right = (col + 1 < N ? T_FIRST[at * N + col + 1] : count) - d;
        const double pivot = W(d), v = m_abs(pivot);
        int other = !(v > PIVOT_FLOOR);
        ROLLED for (i = 0; i < below; i++) {
            const int one = T_ENTRY[entry + i];
            const double size = m_abs(W(one & 32767));
            other |= one >> 15 ? size >= v : size > v;
        }
        if (other) return 0;
        ROLLED for (i = 0; i < below; i++) {
            const int one = T_ENTRY[entry + i] & 32767;
            const double f = W(one) / pivot;
            W(one) = f;
            ROLLED for (k = 1; k < right; k++) {
                const int into = T_UPDATE[update++];
                W(into) = W(into) - f * W(d + k);
            }
        }
        entry += below;
    }
    return 1;
}
FN_CALLED void solve_by(const double *w, double *b, int ws, int at) {
    const int slots = T_START[4 * at], count = T_START[4 * at + 3];
    double x[N];
    int row, i;
    ROLLED for (row = 0; row < N; row++) {
        const int d = T_DIAG[at * N + row];
        double v = b[T_ROW[at * N + row]];
        ROLLED for (i = T_FIRST[at * N + row]; i < d; i++) v = v - W(i) * x[T_COL[slots + i]];
        x[row] = v;
    }
    ROLLED for (row = N - 1; row >= 0; row--) {
        const int d = T_DIAG[at * N + row], end = row + 1 < N ? T_FIRST[at * N + row + 1] : count;
        double v = x[row];
        ROLLED for (i = d + 1; i < end; i++) v = v - W(i) * x[T_COL[slots + i]];
        x[row] = v / W(d);
    }
    ROLLED for (row = 0; row < N; row++) b[row] = x[row];
}
"
}

/// `factor{at}`, which gives 1 where partial pivoting takes row `order[c]` for every column `c`,
/// and `solve{at}`.
fn elimination(
    at: usize,
    order: &[usize],
    own: &[BTreeSet<usize>],
    base: &[Vec<usize>],
    hollow: bool,
    factors: Factors,
) -> Elimination {
    let n = order.len();
    let filled = fill(order, own);
    let (slots, slot_count) = numbered(&filled);
    let mut text = String::new();
    let mut line = |line: String| writeln!(text, "{line}").expect("a string");
    let mut count = [0u64; 3];
    line(format!(
        "FN_CALLED int factor{at}(const double *b, double *w, int ws) {{\ndouble v;int found=1;"
    ));
    let by_column = matches!(factors, Factors::Columns | Factors::ColumnsRead);
    // Where an entry stands while the elimination runs.
    let w = |slot: usize| match factors {
        Factors::Written => format!("W({slot})"),
        _ => format!("w{slot}"),
    };
    let start = |row: usize, col: usize| match base[order[row]][col] {
        usize::MAX => "-0.0".to_string(),
        from => format!("B({from})"),
    };
    let declared = if factors == Factors::Written {
        ""
    } else {
        "double "
    };
    if !by_column {
        for (row, columns) in filled.iter().enumerate() {
            for &col in columns {
                line(format!(
                    "{declared}{}={};",
                    w(slots[row][col]),
                    start(row, col)
                ));
            }
        }
    }
    // Where the exchanges so far have put each row.
    let mut places: Vec<usize> = (0..n).collect();
    for col in 0..n {
        let place = places
            .iter()
            .position(|&row| row == order[col])
            .expect("a row");
        if by_column {
            // The column as the pivots before it leave it, from the top: an entry above the
            // diagonal is done when the next reads it.
            for row in (0..n).filter(|&row| filled[row].contains(&col)) {
                let entry = w(slots[row][col]);
                line(format!("double {entry}={};", start(row, col)));
                for &k in filled[row].range(..row.min(col)) {
                    if filled[k].contains(&col) {
                        let factor = slots[row][k];
                        let factor = if factors == Factors::ColumnsRead {
                            format!("((const volatile double*)w)[{factor}]")
                        } else {
                            format!("W({factor})")
                        };
                        line(format!("{entry}={entry}-{factor}*{};", w(slots[k][col])));
                    }
                }
            }
        }
        line(format!("v=m_abs({});", w(slots[col][col])));
        // The first of the largest comes up.
        let other: String = (col..n)
            .filter(|&other| other != place)
            .filter_map(|other| {
                let row = order.iter().position(|&row| row == places[other])?;
                let slot = slots[row][col];
                (slot != usize::MAX).then(|| {
                    let test = if other < place { ">=" } else { ">" };
                    format!("||m_abs({}){test}v", w(slot))
                })
            })
            .collect();
        line(if hollow {
            format!("if(!(v>PIVOT_FLOOR){other})found++;")
        } else {
            format!("if(!(v>PIVOT_FLOOR){other})return 0;")
        });
        places.swap(col, place);
        for row in (col + 1..n).filter(|&row| filled[row].contains(&col)) {
            let factor = slots[row][col];
            line(format!("{0}={0}/{1};", w(factor), w(slots[col][col])));
            count[1] += 1;
            count[2] += 1;
            for &k in filled[col].range(col + 1..) {
                if !by_column {
                    line(format!(
                        "{0}={0}-{1}*{2};",
                        w(slots[row][k]),
                        w(factor),
                        w(slots[col][k])
                    ));
                }
                count[0] += 2;
            }
        }
        if by_column {
            for row in (0..n).filter(|&row| filled[row].contains(&col)) {
                line(format!("W({0})={1};", slots[row][col], w(slots[row][col])));
            }
        }
        count[2] += filled[col].range(col + 1..).count() as u64;
    }
    if factors == Factors::Variables {
        (0..slot_count).for_each(|slot| line(format!("W({slot})=w{slot};")));
    }
    line(format!(
        "return found;\n}}\nFN_CALLED void solve{at}(const double *w, double *b, int ws) {{"
    ));
    for row in 0..n {
        line(format!("double x{row}=b[{}];", order[row]));
        for &col in filled[row].range(..row) {
            line(format!("x{row}=x{row}-W({})*x{col};", slots[row][col]));
        }
    }
    for row in (0..n).rev() {
        for &col in filled[row].range(row + 1..) {
            line(format!("x{row}=x{row}-W({})*x{col};", slots[row][col]));
        }
        line(format!("x{row}=x{row}/W({});", slots[row][row]));
    }
    for row in 0..n {
        line(format!("b[{row}]=x{row};"));
    }
    line("}".into());
    Elimination {
        text,
        filled: slot_count,
        count,
    }
}

/// What a compiler leaves of a program: an instruction with the operands of an earlier one is that
/// one (a network divides a state by its compartment in every reaction that reads it).
fn operations(program: &ScalarProgram) -> [u64; 3] {
    let mut count = [0u64; 3];
    let mut known: HashMap<String, u32> = HashMap::new();
    let mut same: Vec<u32> = Vec::with_capacity(program.ops.len());
    for (at, op) in program.ops.iter().enumerate() {
        let key = format!("{:?}", renamed(op, &mut |x| same[x as usize]));
        let first = *known.entry(key).or_insert(at as u32);
        same.push(first);
        if first != at as u32 {
            continue;
        }
        match op {
            ScalarOp::Add(..) | ScalarOp::Sub(..) | ScalarOp::Mul(..) | ScalarOp::Squared(_) => {
                count[0] += 1
            }
            ScalarOp::Div(..) => count[1] += 1,
            ScalarOp::Exp(_) | ScalarOp::Ln(_) | ScalarOp::Host { .. } => count[2] += 1,
            _ => {}
        }
    }
    count
}

/// `op` with every operand replaced by `to` of it.
fn renamed(op: &ScalarOp, to: &mut dyn FnMut(u32) -> u32) -> ScalarOp {
    use ScalarOp::*;
    match *op {
        Input(_) | Const(_) | MaskConst(_) => *op,
        Add(x, y) => Add(to(x), to(y)),
        Sub(x, y) => Sub(to(x), to(y)),
        Mul(x, y) => Mul(to(x), to(y)),
        Div(x, y) => Div(to(x), to(y)),
        Less(x, y) => Less(to(x), to(y)),
        AtMost(x, y) => AtMost(to(x), to(y)),
        Equals(x, y) => Equals(to(x), to(y)),
        And(x, y) => And(to(x), to(y)),
        Or(x, y) => Or(to(x), to(y)),
        Neg(x) => Neg(to(x)),
        Exp(x) => Exp(to(x)),
        Ln(x) => Ln(to(x)),
        Squared(x) => Squared(to(x)),
        Abs(x) => Abs(to(x)),
        IsFinite(x) => IsFinite(to(x)),
        IsPositiveZero(x) => IsPositiveZero(to(x)),
        Not(x) => Not(to(x)),
        Select {
            mask,
            when_set,
            otherwise,
        } => Select {
            mask: to(mask),
            when_set: to(when_set),
            otherwise: to(otherwise),
        },
        Guard { mask, expected } => Guard {
            mask: to(mask),
            expected,
        },
        Host { function, arg } => Host {
            function,
            arg: to(arg),
        },
        HostTest { test, arg } => HostTest { test, arg: to(arg) },
    }
}

/// A program as what it computes from its first `leaves` inputs alone, guards included, and the
/// rest, which reads that part's outputs as inputs after its own.
fn split(program: &ScalarProgram, leaves: usize, states: usize) -> (ScalarProgram, ScalarProgram) {
    let ops = &program.ops;
    let mut moves = vec![false; ops.len()];
    for (at, op) in ops.iter().enumerate() {
        moves[at] = match op {
            ScalarOp::Input(input) => *input as usize >= leaves,
            _ => {
                let mut any = false;
                renamed(op, &mut |x| {
                    any |= moves[x as usize];
                    x
                });
                any
            }
        };
    }
    // What the rest keeps for itself: its own instructions, and constants and truth values.
    let mut kept = moves.clone();
    let mut outputs: Vec<u32> = Vec::new();
    let mut asked: Vec<u32> = program.outputs.clone();
    for (at, op) in ops.iter().enumerate() {
        if moves[at] {
            renamed(op, &mut |x| {
                asked.push(x);
                x
            });
        }
    }
    while let Some(at) = asked.pop() {
        let index = at as usize;
        if kept[index] || outputs.contains(&at) {
            continue;
        }
        let op = &ops[index];
        if op.is_mask() || matches!(op, ScalarOp::Const(_) | ScalarOp::Input(_)) {
            kept[index] = true;
            renamed(op, &mut |x| {
                asked.push(x);
                x
            });
        } else {
            outputs.push(at);
        }
    }
    let take = |chosen: &dyn Fn(usize) -> bool, given: &[u32], outputs: &[u32]| {
        let mut place = vec![u32::MAX; ops.len()];
        let mut taken: Vec<ScalarOp> = Vec::new();
        for (value, &at) in given.iter().enumerate() {
            place[at as usize] = taken.len() as u32;
            taken.push(ScalarOp::Input((leaves + states + value) as u32));
        }
        for (at, op) in ops.iter().enumerate().filter(|&(at, _)| chosen(at)) {
            place[at] = taken.len() as u32;
            taken.push(renamed(op, &mut |x| place[x as usize]));
        }
        ScalarProgram {
            inputs: leaves + states + given.len(),
            ops: taken,
            outputs: outputs.iter().map(|&at| place[at as usize]).collect(),
        }
    };
    let own = take(&|at| !moves[at], &[], &outputs);
    let rest = take(&|at| kept[at], &outputs, &program.outputs);
    (own, rest)
}

/// `program` with its guards first and each output's instructions together, the output that needs
/// the fewest more next. No instruction reads anything but its operands, so no value changes.
fn by_output(program: &ScalarProgram) -> ScalarProgram {
    fn needs(ops: &[ScalarOp], at: u32, placed: &[u32], into: &mut Vec<u32>) {
        if placed[at as usize] != u32::MAX || into.contains(&at) {
            return;
        }
        let mut operands = Vec::new();
        renamed(&ops[at as usize], &mut |x| {
            operands.push(x);
            x
        });
        operands.iter().for_each(|&x| needs(ops, x, placed, into));
        into.push(at);
    }
    let ops = &program.ops;
    let mut placed = vec![u32::MAX; ops.len()];
    let mut taken: Vec<ScalarOp> = Vec::new();
    let mut place = |wanted: Vec<u32>, placed: &mut Vec<u32>| {
        for at in wanted {
            placed[at as usize] = taken.len() as u32;
            let op = renamed(&ops[at as usize], &mut |x| placed[x as usize]);
            taken.push(op);
        }
    };
    let guards = ops.iter().enumerate();
    for (at, _) in guards.filter(|(_, op)| matches!(op, ScalarOp::Guard { .. })) {
        let mut wanted = Vec::new();
        needs(ops, at as u32, &placed, &mut wanted);
        place(wanted, &mut placed);
    }
    let mut left: Vec<u32> = program.outputs.clone();
    while !left.is_empty() {
        let next = left.iter().map(|&at| {
            let mut wanted = Vec::new();
            needs(ops, at, &placed, &mut wanted);
            wanted
        });
        let next: Vec<Vec<u32>> = next.collect();
        let least = (0..left.len()).min_by_key(|&at| next[at].len()).unwrap();
        place(next[least].clone(), &mut placed);
        left.remove(least);
    }
    ScalarProgram {
        inputs: program.inputs,
        ops: taken,
        outputs: program
            .outputs
            .iter()
            .map(|&at| placed[at as usize])
            .collect(),
    }
}

/// A path's text with each output written on the line after its value. A path whose guard fails
/// has then written some: its caller reads none of them.
fn outputs_when_known(body: &str) -> String {
    let (head, tail) = body.split_once("if(stop)return 0;\n").expect("a path");
    let mut text = String::new();
    let writes: Vec<(&str, &str)> = tail
        .lines()
        .filter(|line| line.starts_with("out["))
        .map(|line| (line, line.rsplit_once('=').unwrap().1.trim_end_matches(';')))
        .collect();
    for line in head.lines() {
        writeln!(text, "{line}").expect("a string");
        let defined = line
            .strip_prefix("const double ")
            .and_then(|rest| rest.split_once('='));
        if let Some((value, _)) = defined {
            for (write, _) in writes.iter().filter(|(_, of)| *of == value) {
                writeln!(text, "{write}").expect("a string");
            }
        }
    }
    text + "if(stop)return 0;\nreturn 1;\n}\n"
}

impl Solver {
    /// A lane's leaves with what its paths compute from them.
    pub fn leaves(&self, leaves: &[f64], states: usize) -> Vec<f64> {
        let mut all = leaves.to_vec();
        let mut inputs = leaves.to_vec();
        inputs.resize(leaves.len() + states, 0.0);
        for one in &self.hoisted {
            let mut out = vec![0.0; one.program.outputs.len()];
            let mut scratch = ScalarScratch::default();
            let holds = one.program.evaluate(&inputs, &mut out, &mut scratch);
            debug_assert_eq!(all.len(), one.at);
            all.push(f64::from(u8::from(holds)));
            all.extend(out);
        }
        all
    }
}
