//! The candidate library: each term a dimensionless function of the inputs that is zero at their
//! references, its column over the rows in use, its equivalence class and its typed expression.

use crate::request::{
    Heredity, InputChart, Library, ProposalRequest, RowSelection, TermSpec, Weights,
};
use crate::samples::{
    EffectSamples, InputDeclaration, InputProvenance, InputValue, Output, RowContext, SampleRow,
};
use mantra_model::Expression;
use mantra_types::{math, MantraError, Result, SemanticId};
use std::collections::{BTreeMap, BTreeSet};

/// One function of one input.
#[derive(Debug, Clone, PartialEq)]
pub enum Function {
    /// `(z - reference) / scale`.
    Scaled,
    /// `ln(z / reference)`.
    LogRatio,
    /// `(z / reference)^p - 1`.
    Power(f64),
    /// `sqrt(z / reference) - 1`.
    Sqrt,
    /// `exp(rate (z - reference) / scale) - 1`.
    Exp(f64),
    /// `x / (kappa + x) - 1 / (kappa + 1)`, `x = z / reference`.
    Saturating(f64),
    /// `ln(x / (kappa + x)) + ln(kappa + 1)`, `x = z / reference`.
    LogSaturating(f64),
    /// 1 at the level, else 0.
    Indicator(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Factor {
    /// Index of the input in the samples' declaration order.
    pub input: usize,
    pub function: Function,
    pub reference: f64,
    pub scale: f64,
}

impl Factor {
    /// The function's value, or why the input lies outside its domain.
    fn value(&self, input: &InputValue) -> std::result::Result<f64, &'static str> {
        match (&self.function, input) {
            (Function::Indicator(level), InputValue::Level { level: found }) => {
                Ok(if level == found { 1.0 } else { 0.0 })
            }
            (_, InputValue::Value { value: z }) => {
                let x = z / self.reference;
                let u = (z - self.reference) / self.scale;
                match self.function {
                    Function::Scaled => Ok(u),
                    Function::LogRatio if x > 0.0 => Ok(math::ln(x)),
                    Function::Power(p) if x > 0.0 => Ok(math::powf(x, p) - 1.0),
                    Function::Sqrt if x >= 0.0 => Ok(x.sqrt() - 1.0),
                    Function::Exp(rate) => Ok(math::exp(rate * u) - 1.0),
                    Function::Saturating(kappa) if x >= 0.0 => {
                        Ok(x / (kappa + x) - 1.0 / (kappa + 1.0))
                    }
                    Function::LogSaturating(kappa) if x > 0.0 => {
                        Ok(math::ln(x * (kappa + 1.0) / (kappa + x)))
                    }
                    Function::LogRatio | Function::Power(_) | Function::LogSaturating(_) => {
                        Err("needs a positive input")
                    }
                    Function::Sqrt | Function::Saturating(_) => {
                        Err("needs an input that is not negative")
                    }
                    Function::Indicator(_) => Err("reads a level"),
                }
            }
            _ => Err("has no value at this row"),
        }
    }
}

/// A library term: one factor, or the product of two (an interaction).
#[derive(Debug, Clone, PartialEq)]
pub struct Term {
    pub label: String,
    pub factors: Vec<Factor>,
    /// An interaction's main terms.
    pub parents: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledLibrary {
    pub terms: Vec<Term>,
    pub heredity: Heredity,
    /// The first term each term duplicates over the rows, once a design has found them; until
    /// then each term is its own. A parent is present where the term it duplicates is.
    pub class: Vec<usize>,
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

impl CompiledLibrary {
    /// The request's library resolved against the samples' declared inputs.
    pub fn build(inputs: &[InputDeclaration], request: &ProposalRequest) -> Result<Self> {
        Self::of(inputs, &request.library)
    }

    /// A library resolved against declared inputs.
    pub fn of(inputs: &[InputDeclaration], declared: &Library) -> Result<Self> {
        let mut terms = Vec::new();
        for entry in &declared.inputs {
            let input = inputs
                .iter()
                .position(|i| i.id == entry.input)
                .ok_or_else(|| {
                    invalid(format!(
                        "the library names input {:?}, which is not declared",
                        entry.input
                    ))
                })?;
            let reference = entry.reference.unwrap_or(1.0);
            let scale = entry.scale.unwrap_or(1.0);
            for spec in &entry.terms {
                let label = format!("{}:{}", entry.input, spec.word());
                let single = |function: Function, label: String| Term {
                    label,
                    factors: vec![Factor {
                        input,
                        function,
                        reference,
                        scale,
                    }],
                    parents: Vec::new(),
                };
                match spec {
                    TermSpec::Linear {
                        chart: InputChart::Identity,
                    } => terms.push(single(Function::Scaled, label)),
                    TermSpec::Linear {
                        chart: InputChart::Log,
                    }
                    | TermSpec::Log => terms.push(single(Function::LogRatio, label)),
                    TermSpec::Power { p } => terms.push(single(Function::Power(*p), label)),
                    TermSpec::Sqrt => terms.push(single(Function::Sqrt, label)),
                    TermSpec::Exp { rate } => terms.push(single(Function::Exp(*rate), label)),
                    TermSpec::Saturating { kappa } => {
                        terms.push(single(Function::Saturating(*kappa), label))
                    }
                    TermSpec::LogSaturating { kappa } => {
                        terms.push(single(Function::LogSaturating(*kappa), label))
                    }
                    TermSpec::Contrasts => {
                        let crate::samples::InputKind::Categorical { levels } =
                            &inputs[input].domain
                        else {
                            unreachable!("validated")
                        };
                        let reference_level = entry.reference_level.as_ref().expect("validated");
                        for level in levels.iter().filter(|l| *l != reference_level) {
                            terms.push(single(
                                Function::Indicator(level.clone()),
                                format!("{label}[{level}]"),
                            ));
                        }
                    }
                }
            }
        }
        let mains = terms.len();
        for interaction in &declared.interactions {
            let find = |name: &str| {
                terms[..mains]
                    .iter()
                    .position(|t| t.label == name)
                    .ok_or_else(|| {
                        invalid(format!(
                            "an interaction names term {name:?}, which the library does not declare"
                        ))
                    })
            };
            let (left, right) = (find(&interaction.left)?, find(&interaction.right)?);
            if terms[left].factors[0].input == terms[right].factors[0].input {
                return Err(invalid(format!(
                    "the interaction {} * {} is of one input with itself",
                    interaction.left, interaction.right
                )));
            }
            let label = format!("{}*{}", interaction.left, interaction.right);
            if terms.iter().any(|t| t.label == label) {
                return Err(invalid(format!("the library lists {label} twice")));
            }
            let factors = vec![
                terms[left].factors[0].clone(),
                terms[right].factors[0].clone(),
            ];
            terms.push(Term {
                label,
                factors,
                parents: vec![left, right],
            });
        }
        Ok(Self {
            class: (0..terms.len()).collect(),
            terms,
            heredity: declared.heredity.unwrap_or(Heredity::None),
        })
    }

    /// Every term's value at a row, or the label of the first term whose domain the row leaves.
    pub fn evaluate(&self, row: &SampleRow) -> std::result::Result<Vec<f64>, String> {
        self.evaluate_inputs(&row.inputs)
    }

    /// Every term's value at declared-order input values, or the label of the first term whose
    /// domain they leave.
    pub fn evaluate_inputs(&self, inputs: &[InputValue]) -> std::result::Result<Vec<f64>, String> {
        self.terms
            .iter()
            .map(|term| {
                term.factors.iter().try_fold(1.0, |product, factor| {
                    factor
                        .value(&inputs[factor.input])
                        .map(|v| product * v)
                        .map_err(|_| term.label.clone())
                })
            })
            .collect()
    }

    /// The terms that have no value at a row whose inputs all have one.
    pub fn undefined_terms(&self, row: &SampleRow) -> Vec<usize> {
        self.undefined_at(&row.inputs)
    }

    /// One term's value at declared-order input values; none outside its domain.
    pub fn term_value(&self, term: usize, inputs: &[InputValue]) -> Option<f64> {
        self.terms[term]
            .factors
            .iter()
            .try_fold(1.0, |product, factor| {
                factor.value(&inputs[factor.input]).map(|v| product * v)
            })
            .ok()
    }

    /// The library restricted to `keep` (ascending term indices that hold every kept
    /// interaction's parents), parents renumbered and each term its own class.
    pub fn restricted(&self, keep: &[usize]) -> Self {
        let position = |old: usize| keep.iter().position(|&k| k == old);
        let terms: Vec<Term> = keep
            .iter()
            .map(|&k| Term {
                label: self.terms[k].label.clone(),
                factors: self.terms[k].factors.clone(),
                parents: self.terms[k]
                    .parents
                    .iter()
                    .filter_map(|&parent| position(parent))
                    .collect(),
            })
            .collect();
        Self {
            class: (0..terms.len()).collect(),
            terms,
            heredity: self.heredity,
        }
    }

    /// The terms that have no value at input values that all have one.
    pub fn undefined_at(&self, inputs: &[InputValue]) -> Vec<usize> {
        if inputs
            .iter()
            .any(|input| matches!(input, InputValue::State { .. }))
        {
            return Vec::new();
        }
        (0..self.terms.len())
            .filter(|&k| {
                self.terms[k]
                    .factors
                    .iter()
                    .any(|factor| factor.value(&inputs[factor.input]).is_err())
            })
            .collect()
    }

    /// `support` with every interaction the heredity rule does not admit removed.
    pub fn enforce_heredity(&self, support: &mut Vec<usize>) {
        loop {
            let kept: BTreeSet<usize> = support.iter().map(|&k| self.class[k]).collect();
            let before = support.len();
            support.retain(|&k| {
                let parents = &self.terms[k].parents;
                if parents.is_empty() {
                    return true;
                }
                let present = parents
                    .iter()
                    .filter(|&&p| kept.contains(&self.class[p]))
                    .count();
                match self.heredity {
                    Heredity::Strong => present == parents.len(),
                    Heredity::Weak => present >= 1,
                    Heredity::None => true,
                }
            });
            if support.len() == before {
                return;
            }
        }
    }

    /// A term's typed expression over the model's leaves. `shape` names the parameter that
    /// replaces a saturating factor's literal `kappa`, where the refit estimates it.
    pub fn expression(
        &self,
        term: usize,
        inputs: &[InputDeclaration],
        shape: &dyn Fn(&Factor) -> Option<String>,
        typed: &dyn Fn(usize) -> Option<TypedReference>,
    ) -> Result<Expression> {
        let factors = self.terms[term]
            .factors
            .iter()
            .map(|factor| {
                factor_expression(
                    factor,
                    &inputs[factor.input],
                    shape(factor).as_deref(),
                    typed(factor.input).as_ref(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(if factors.len() == 1 {
            factors.into_iter().next().expect("one factor")
        } else {
            Expression::Multiply { args: factors }
        })
    }
}

fn constant(value: f64) -> Expression {
    Expression::Constant { value }
}

fn boxed(e: Expression) -> Box<Expression> {
    Box::new(e)
}

/// The parameters that carry a typed input's reference and scale. The grammar has no literal
/// with a unit, so a quantity with one is normalized by a parameter in its unit, which a fit
/// holds at the declared value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypedReference {
    pub reference: String,
    pub scale: String,
}

fn factor_expression(
    factor: &Factor,
    input: &InputDeclaration,
    shape: Option<&str>,
    typed: Option<&TypedReference>,
) -> Result<Expression> {
    let id = |s: &str| SemanticId(s.to_string());
    let leaf = match &input.provenance {
        InputProvenance::BaselineCovariate { covariate }
        | InputProvenance::SeriesCovariate { covariate, .. } => Expression::Covariate { id: id(covariate) },
        InputProvenance::PreEventState {
            individual_parameter,
        } => Expression::Individual {
            id: id(individual_parameter),
        },
        InputProvenance::Prediction { endpoint } => {
            return Err(invalid(format!(
                "input {:?} is the prediction of endpoint {endpoint:?}; no slot expression of the grammar reads a prediction, so a term over it cannot be lowered",
                input.id
            )))
        }
    };
    let reference = || match typed {
        Some(t) => Expression::Fixed {
            id: id(&t.reference),
        },
        None => constant(factor.reference),
    };
    let scale = || match typed {
        Some(t) => Expression::Fixed { id: id(&t.scale) },
        None => constant(factor.scale),
    };
    let x = || Expression::Divide {
        numerator: boxed(leaf.clone()),
        denominator: boxed(reference()),
    };
    let u = || Expression::Divide {
        numerator: boxed(Expression::Subtract {
            left: boxed(leaf.clone()),
            right: boxed(reference()),
        }),
        denominator: boxed(scale()),
    };
    let less = |e: Expression, c: f64| Expression::Subtract {
        left: boxed(e),
        right: boxed(constant(c)),
    };
    Ok(match &factor.function {
        Function::Scaled => u(),
        Function::LogRatio => Expression::Log { arg: boxed(x()) },
        Function::Power(p) => less(
            Expression::Pow {
                base: boxed(x()),
                exponent: boxed(constant(*p)),
            },
            1.0,
        ),
        Function::Sqrt => less(Expression::Sqrt { arg: boxed(x()) }, 1.0),
        Function::Exp(rate) => less(
            Expression::Exp {
                arg: boxed(Expression::Multiply {
                    args: vec![constant(*rate), u()],
                }),
            },
            1.0,
        ),
        Function::Saturating(kappa) => {
            let k = || match shape {
                Some(parameter) => Expression::Fixed { id: id(parameter) },
                None => constant(*kappa),
            };
            let at_reference = match shape {
                // `1 / (kappa + 1)` with the estimated kappa.
                Some(_) => Expression::Divide {
                    numerator: boxed(constant(1.0)),
                    denominator: boxed(Expression::Add {
                        args: vec![k(), constant(1.0)],
                    }),
                },
                None => constant(1.0 / (kappa + 1.0)),
            };
            Expression::Subtract {
                left: boxed(Expression::Divide {
                    numerator: boxed(x()),
                    denominator: boxed(Expression::Add {
                        args: vec![k(), x()],
                    }),
                }),
                right: boxed(at_reference),
            }
        }
        Function::LogSaturating(kappa) => {
            let k = || match shape {
                Some(parameter) => Expression::Fixed { id: id(parameter) },
                None => constant(*kappa),
            };
            let k_plus_one = match shape {
                Some(_) => Expression::Add {
                    args: vec![k(), constant(1.0)],
                },
                None => constant(kappa + 1.0),
            };
            Expression::Log {
                arg: boxed(Expression::Divide {
                    numerator: boxed(Expression::Multiply {
                        args: vec![x(), k_plus_one],
                    }),
                    denominator: boxed(Expression::Add {
                        args: vec![k(), x()],
                    }),
                }),
            }
        }
        Function::Indicator(level) => {
            let (InputProvenance::BaselineCovariate { covariate }
            | InputProvenance::SeriesCovariate { covariate, .. }) = &input.provenance
            else {
                return Err(invalid(format!(
                    "input {:?} is categorical and not a covariate; a level cannot be lowered",
                    input.id
                )));
            };
            Expression::CategoricalCovariateEquals {
                id: id(covariate),
                value: level.clone(),
            }
        }
    })
}

/// A row that is evaluated and not fitted (a design point under `rows: observed`).
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluationRow {
    pub row: usize,
    pub values: Vec<f64>,
    pub y: f64,
}

/// The regression's rows: every term's column, the output, the weights and each row's unit.
#[derive(Debug, Clone, PartialEq)]
pub struct Design {
    /// Index of each fitted row in the samples.
    pub rows: Vec<usize>,
    /// Index into `units` of each fitted row.
    pub unit: Vec<usize>,
    pub units: Vec<String>,
    /// One column per term.
    pub columns: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    pub weights: Vec<f64>,
    /// Each fitted row's `teacher_sd^2`; not a number where the row carries none.
    pub teacher_variance: Vec<f64>,
    pub evaluation: Vec<EvaluationRow>,
    /// Rows that take no part, by reason.
    pub excluded: BTreeMap<String, usize>,
    /// Each term's equivalence class: the index of the class's first term.
    pub classes: Vec<usize>,
    /// The first term whose column each term's repeats over the rows (itself where none does).
    pub duplicate_of: Vec<usize>,
    /// Per term, the sampled contexts (fitted or not, whatever the output's state) whose inputs
    /// lie outside the term's domain: where a slot holding the term would have no value.
    pub undefined_rows: Vec<usize>,
}

/// Two columns at or above this absolute correlation are the same column to rounding. A support
/// holding both has no unpenalized fit, so a search reads the first alone; the other is named
/// beside it.
pub const DUPLICATE_CORRELATION: f64 = 1.0 - 1e-12;

impl Design {
    /// The terms a search reads: every term that duplicates no earlier one.
    pub fn active(&self) -> Vec<usize> {
        (0..self.duplicate_of.len())
            .filter(|&k| self.duplicate_of[k] == k)
            .collect()
    }
}

impl Design {
    /// The fitted and evaluation rows of `samples` under the request. `discovery` restricts the
    /// units (a declared split); a row of another unit is counted as `confirmation_unit`.
    pub fn build(
        samples: &EffectSamples,
        library: &CompiledLibrary,
        request: &ProposalRequest,
        discovery: Option<&BTreeSet<String>>,
    ) -> Result<Self> {
        let mut design = Design {
            rows: Vec::new(),
            unit: Vec::new(),
            units: Vec::new(),
            columns: vec![Vec::new(); library.terms.len()],
            y: Vec::new(),
            weights: Vec::new(),
            teacher_variance: Vec::new(),
            evaluation: Vec::new(),
            excluded: BTreeMap::new(),
            classes: Vec::new(),
            duplicate_of: Vec::new(),
            undefined_rows: vec![0; library.terms.len()],
        };
        let mut unit_index: BTreeMap<&str, usize> = BTreeMap::new();
        let exclude = |design: &mut Design, reason: String| {
            *design.excluded.entry(reason).or_insert(0) += 1;
        };
        for (index, row) in samples.rows.iter().enumerate() {
            for term in library.undefined_terms(row) {
                design.undefined_rows[term] += 1;
            }
            if let Some((state, _)) = EffectSamples::row_state(row) {
                exclude(&mut design, state.word().to_string());
                continue;
            }
            let Output::Value { value: y } = row.output else {
                unreachable!("a row without a state has an output")
            };
            let values = match library.evaluate(row) {
                Ok(values) => values,
                Err(term) => {
                    exclude(&mut design, format!("out_of_bounds:{term}"));
                    continue;
                }
            };
            let is_design = matches!(row.context, RowContext::DesignPoint { .. });
            let fitted = match request.rows {
                RowSelection::Observed => !is_design,
                RowSelection::DesignPoints => is_design,
                RowSelection::All => true,
            };
            if !fitted {
                design.evaluation.push(EvaluationRow {
                    row: index,
                    values,
                    y,
                });
                continue;
            }
            if discovery.is_some_and(|units| !units.contains(&row.unit)) {
                exclude(&mut design, "confirmation_unit".into());
                continue;
            }
            let weight = match request.weights {
                Weights::None => 1.0,
                Weights::Declared => row.weight.ok_or_else(|| {
                    invalid(format!(
                        "the request weights rows by their declared weight and row {index} has none"
                    ))
                })?,
                Weights::TeacherPrecision => match row.teacher_sd {
                    Some(sd) if sd > 0.0 => 1.0 / (sd * sd),
                    _ => {
                        return Err(invalid(format!(
                            "the request weights rows by the teacher's precision and row {index} has no positive teacher_sd"
                        )))
                    }
                },
            };
            let next = unit_index.len();
            let unit = *unit_index.entry(row.unit.as_str()).or_insert(next);
            if unit == design.units.len() {
                design.units.push(row.unit.clone());
            }
            design.rows.push(index);
            design.unit.push(unit);
            design.y.push(y);
            design.weights.push(weight);
            design
                .teacher_variance
                .push(row.teacher_sd.map_or(f64::NAN, |sd| sd * sd));
            for (column, value) in design.columns.iter_mut().zip(values) {
                column.push(value);
            }
        }
        if design.rows.is_empty() {
            return Err(invalid(
                "no row of the samples is fitted under the request's row selection".into(),
            ));
        }
        design.classes = classes(&design.columns, request.library.collinearity, library)?;
        design.duplicate_of = classes(&design.columns, DUPLICATE_CORRELATION, library)?;
        Ok(design)
    }
}

fn correlation(a: &[f64], b: &[f64]) -> Option<f64> {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
        sab += (x - ma) * (y - mb);
    }
    (saa > 0.0 && sbb > 0.0).then(|| sab / (saa * sbb).sqrt())
}

/// Equivalence classes by single linkage on `|correlation| >= threshold`, numbered by their first
/// member. A column that is constant over the rows is refused by name.
pub fn classes(
    columns: &[Vec<f64>],
    threshold: f64,
    library: &CompiledLibrary,
) -> Result<Vec<usize>> {
    let p = columns.len();
    let mut class: Vec<usize> = (0..p).collect();
    for a in 0..p {
        for b in 0..a {
            let Some(r) = correlation(&columns[a], &columns[b]) else {
                let constant = if correlation(&columns[a], &columns[a]).is_none() {
                    a
                } else {
                    b
                };
                return Err(invalid(format!(
                    "library term {} is constant over the rows in use",
                    library.terms[constant].label
                )));
            };
            if r.abs() >= threshold {
                let (from, to) = (class[a].max(class[b]), class[a].min(class[b]));
                for c in class.iter_mut().filter(|c| **c == from) {
                    *c = to;
                }
            }
        }
    }
    if p == 1 && correlation(&columns[0], &columns[0]).is_none() {
        return Err(invalid(format!(
            "library term {} is constant over the rows in use",
            library.terms[0].label
        )));
    }
    Ok(class)
}
