//! SBML events and the constructs beside them (issue #479): documents written here, simulated by
//! the engine from the imported package and held to closed forms. Each case names the plausible
//! wrong reading its numbers tell apart.

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::simulate_subject;
use mantra_exchange::{import_sbml, SbmlImport, SbmlImportRequest};
use mantra_model::{load_model_package, GenericOdeSolverPolicy, GenericOdeTolerances};
use mantra_types::math::{exp, ln};
use serde_json::{json, Value};

const TIME: &str =
    r#"<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol>"#;

fn math(content: &str) -> String {
    format!(r#"<math xmlns="http://www.w3.org/1998/Math/MathML">{content}</math>"#)
}

fn apply(op: &str, arguments: &[&str]) -> String {
    format!("<apply><{op}/>{}</apply>", arguments.concat())
}

fn ci(id: &str) -> String {
    format!("<ci>{id}</ci>")
}

fn cn(value: f64) -> String {
    format!("<cn>{value}</cn>")
}

/// `S` decays at `k S` (k = 0.5, amount 8, in the compartment `V` of size 2, read as a
/// concentration); `P`, `Q` are parameters of 1 and 0 that something may change.
fn document(rules: &str, events: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments><compartment id="V" size="2" constant="false"/></listOfCompartments>
    <listOfSpecies>
      <species id="S" compartment="V" initialAmount="8" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.5" constant="true"/>
      <parameter id="P" value="1" constant="false"/>
      <parameter id="Q" value="0" constant="false"/>
    </listOfParameters>
    <listOfRules>{rules}</listOfRules>
    <listOfReactions>
      <reaction id="loss" reversible="false">
        <listOfReactants><speciesReference id="n" species="S" stoichiometry="1" constant="false"/></listOfReactants>
        <kineticLaw>{}</kineticLaw>
      </reaction>
    </listOfReactions>
    <listOfEvents>{events}</listOfEvents>
  </model>
</sbml>"#,
        math(&apply("times", &[&ci("k"), &ci("S"), &ci("V")]))
    )
}

struct Event<'a> {
    id: &'a str,
    trigger: String,
    initial: bool,
    persistent: bool,
    at_trigger: bool,
    delay: Option<String>,
    priority: Option<f64>,
    gives: Vec<(&'a str, String)>,
}

impl<'a> Event<'a> {
    fn new(id: &'a str, trigger: String, gives: Vec<(&'a str, String)>) -> Self {
        Event {
            id,
            trigger,
            initial: true,
            persistent: true,
            at_trigger: true,
            delay: None,
            priority: None,
            gives,
        }
    }

    fn xml(&self) -> String {
        let delay = self.delay.as_ref().map_or(String::new(), |delay| {
            format!("<delay>{}</delay>", math(delay))
        });
        let priority = self.priority.map_or(String::new(), |priority| {
            format!("<priority>{}</priority>", math(&cn(priority)))
        });
        let gives: String = self
            .gives
            .iter()
            .map(|(variable, value)| {
                format!(
                    r#"<eventAssignment variable="{variable}">{}</eventAssignment>"#,
                    math(value)
                )
            })
            .collect();
        format!(
            r#"<event id="{}" useValuesFromTriggerTime="{}">
  <trigger initialValue="{}" persistent="{}">{}</trigger>{delay}{priority}
  <listOfEventAssignments>{gives}</listOfEventAssignments>
</event>"#,
            self.id,
            self.at_trigger,
            self.initial,
            self.persistent,
            math(&self.trigger)
        )
    }
}

fn after(time: f64) -> String {
    apply("gt", &[TIME, &cn(time)])
}

fn import(text: &str, observe: &[&str]) -> Result<SbmlImport, String> {
    import_sbml(
        text,
        &SbmlImportRequest {
            observe: observe.iter().map(|id| id.to_string()).collect(),
            allow_lossy: true,
            time_unit: Some("h".into()),
            ..SbmlImportRequest::default()
        },
    )
}

/// The endpoint's predictions, or the solve's refusal.
fn solved(imported: &SbmlImport, endpoint: &str, times: &[f64]) -> Result<Vec<f64>, String> {
    let package = &imported.package;
    // A parameter keeps its id in the package, so its endpoint takes another.
    let endpoint = package["scientific_model"]["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|declared| declared["id"].as_str())
        .find(|id| *id == endpoint || *id == format!("{endpoint}_observed"))
        .unwrap_or_else(|| panic!("no endpoint observes {endpoint}\n{package:#}"));
    let plan = load_model_package(&serde_json::to_vec(package).unwrap())
        .and_then(|loaded| loaded.package.compile())
        .unwrap_or_else(|error| panic!("{error}\n{package:#}"));
    let records: Vec<Value> = times
        .iter()
        .enumerate()
        .map(|(row, time)| {
            json!({"subject": "s", "time": time, "order": 0, "source_row": row,
                   "kind": "observation", "endpoint": endpoint, "value": 1.0})
        })
        .collect();
    let events = json!({"schema_version": "mantra.events/v1alpha5",
                        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
                        "records": records});
    let document = load_event_document(&serde_json::to_vec(&events).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let policy = GenericOdeSolverPolicy {
        tolerances: GenericOdeTolerances {
            rtol: 1e-10,
            atol: 1e-12,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    };
    simulate_subject(&plan, &population.subjects[0], &[], policy)
        .map(|series| series.into_iter().map(|p| p.prediction).collect())
        .map_err(|error| error.to_string())
}

fn assert_series(text: &str, endpoint: &str, times: &[f64], expected: &[f64]) {
    let imported = import(text, &[endpoint]).unwrap_or_else(|error| panic!("{error}"));
    let values = solved(&imported, endpoint, times).unwrap_or_else(|error| panic!("{error}"));
    for ((time, value), expected) in times.iter().zip(&values).zip(expected) {
        assert!(
            (value - expected).abs() < 1e-7 * expected.abs().max(1.0),
            "{endpoint} at {time}: {value} against {expected}"
        );
    }
}

/// `S` in concentration with nothing else acting: `4 exp(-k t)`.
fn decay(time: f64) -> f64 {
    4.0 * exp(-0.5 * time)
}

#[test]
fn an_event_gives_a_species_a_concentration_where_its_trigger_turns_true() {
    // At `4 exp(-t / 2) = 1`, so at `2 ln 4`, the concentration is set to 3: an amount of 6.
    let fired = 2.0 * ln(4.0);
    let event = Event::new(
        "refill",
        apply("leq", &[&ci("S"), &cn(1.0)]),
        vec![("S", cn(3.0))],
    );
    let after = |time: f64| 3.0 * exp(-0.5 * (time - fired));
    let text = document("", &event.xml());
    assert_series(
        &text,
        "S",
        &[1.0, 3.0, 4.0],
        &[decay(1.0), after(3.0), after(4.0)],
    );
}

#[test]
fn a_delay_reads_its_values_where_the_event_says() {
    // Fires at 1, given at 3: `P` takes the concentration there was at 1, or the one there is at 3.
    for (at_trigger, expected) in [(true, decay(1.0)), (false, decay(3.0))] {
        let event = Event {
            delay: Some(cn(2.0)),
            at_trigger,
            ..Event::new("late", after(1.0), vec![("P", ci("S"))])
        };
        let text = document("", &event.xml());
        assert_series(&text, "P", &[2.9, 3.5], &[1.0, expected]);
    }
}

#[test]
fn an_event_that_does_not_persist_is_dropped_when_its_trigger_turns_false() {
    // True from 1 to 2, due at 3.
    let window = apply("and", &[&after(1.0), &apply("lt", &[TIME, &cn(2.0)])]);
    for (persistent, expected) in [(true, 7.0), (false, 1.0)] {
        let event = Event {
            delay: Some(cn(2.0)),
            persistent,
            ..Event::new("late", window.clone(), vec![("P", cn(7.0))])
        };
        assert_series(&document("", &event.xml()), "P", &[4.0], &[expected]);
    }
}

#[test]
fn a_trigger_true_at_the_start_fires_only_when_its_initial_value_is_false() {
    for (initial, expected) in [(true, 1.0), (false, 7.0)] {
        let event = Event {
            initial,
            ..Event::new(
                "start",
                apply("geq", &[TIME, &cn(0.0)]),
                vec![("P", cn(7.0))],
            )
        };
        assert_series(&document("", &event.xml()), "P", &[1.0], &[expected]);
    }
}

/// SBML runs the largest priority first, and what runs last is what is left. Without priorities
/// the order is left to chance, so two events that disagree are refused.
#[test]
fn events_due_together_run_from_the_largest_priority_down() {
    let text = |first: Option<f64>, second: Option<f64>| {
        let event = |id, value, priority| {
            Event {
                priority,
                ..Event::new(id, after(1.0), vec![("P", cn(value))])
            }
            .xml()
        };
        document("", &(event("a", 5.0, first) + &event("b", 9.0, second)))
    };
    assert_series(&text(Some(10.0), Some(1.0)), "P", &[2.0], &[9.0]);
    assert_series(&text(Some(1.0), Some(10.0)), "P", &[2.0], &[5.0]);
    let undecided = import(&text(None, None), &["P"]).unwrap();
    let error = solved(&undecided, "P", &[2.0]).unwrap_err();
    assert!(error.contains("precedence"), "{error}");
}

#[test]
fn an_event_sets_off_another_and_gives_its_amounts_at_once() {
    // `P` and `Q` are exchanged at 1; `Q` above 0.5 then sets `P` to 4.
    let swap = Event::new("swap", after(1.0), vec![("P", ci("Q")), ("Q", ci("P"))]);
    let next = Event::new(
        "next",
        apply("gt", &[&ci("Q"), &cn(0.5)]),
        vec![("P", cn(4.0))],
    );
    let text = document("", &swap.xml());
    assert_series(&text, "P", &[0.5, 2.0], &[1.0, 0.0]);
    assert_series(&text, "Q", &[0.5, 2.0], &[0.0, 1.0]);
    let both = document("", &(swap.xml() + &next.xml()));
    assert_series(&both, "P", &[0.5, 2.0], &[1.0, 4.0]);
}

/// A compartment an event doubles halves a concentration and keeps the amount; the reaction, in
/// amount per time, then goes on at the same relative rate.
#[test]
fn an_event_that_changes_a_compartment_keeps_the_amounts_in_it() {
    let grow = Event::new("grow", after(1.0), vec![("V", cn(4.0))]);
    let text = document("", &grow.xml());
    assert_series(&text, "S", &[0.5, 3.0], &[decay(0.5), 0.5 * decay(3.0)]);
    assert_series(&text, "V", &[0.5, 3.0], &[2.0, 4.0]);
    // A concentration given by the same event is read in the size there was: an amount of 2 x 3,
    // which is a concentration of 1.5 in the new one (the test suite's case 01779).
    let both = Event::new("grow", after(1.0), vec![("V", cn(4.0)), ("S", cn(3.0))]);
    let text = document("", &both.xml());
    assert_series(&text, "S", &[2.0], &[1.5 * exp(-0.5)]);
}

/// `V' = 1` from 2 while `S` leaves at `k S V`, `k` times its amount: `8 exp(-k t) / (2 + t)`.
#[test]
fn a_compartment_with_a_rate_rule_dilutes_what_it_holds() {
    let rule = format!(r#"<rateRule variable="V">{}</rateRule>"#, math(&cn(1.0)));
    let closed = |time: f64| 8.0 * exp(-0.5 * time) / (2.0 + time);
    let text = document(&rule, "");
    assert_series(&text, "S", &[1.0, 3.0], &[closed(1.0), closed(3.0)]);
    assert_series(&text, "V", &[1.0, 3.0], &[3.0, 5.0]);
}

/// A rate rule on a concentration in a growing compartment: `[S]' = 1`, so the amount changes at
/// `V + [S] V'`. Leaving the second term out loses `[S]`'s own growth.
#[test]
fn a_rate_rule_on_a_concentration_holds_while_its_compartment_grows() {
    let rules = format!(
        r#"<rateRule variable="V">{}</rateRule><rateRule variable="S">{}</rateRule>"#,
        math(&cn(1.0)),
        math(&cn(1.0))
    );
    let text = document(&rules, "").replace(
        r#"boundaryCondition="false" constant="false""#,
        r#"boundaryCondition="true" constant="false""#,
    );
    assert_series(&text, "S", &[1.0, 3.0], &[5.0, 7.0]);
}

/// A stoichiometry a rate rule moves: `n' = 1` from 1, so `S' = -(1 + t) k S`.
#[test]
fn a_stoichiometry_that_changes_multiplies_the_rate() {
    let rule = format!(r#"<rateRule variable="n">{}</rateRule>"#, math(&cn(1.0)));
    let closed = |time: f64| 4.0 * exp(-0.5 * (time + 0.5 * time * time));
    assert_series(
        &document(&rule, ""),
        "S",
        &[1.0, 2.0],
        &[closed(1.0), closed(2.0)],
    );
}

/// `P' = rateOf(S)` and `Q' = loss`, the reaction's own rate in amount per time.
#[test]
fn the_rate_of_a_symbol_and_of_a_reaction_are_read() {
    let rate_of = format!(
        r#"<apply><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/rateOf">rateOf</csymbol>{}</apply>"#,
        ci("S")
    );
    let rules = format!(
        r#"<rateRule variable="P">{}</rateRule><rateRule variable="Q">{}</rateRule>"#,
        math(&rate_of),
        math(&ci("loss"))
    );
    let text = document(&rules, "");
    // `P` starts at 1 and falls with the concentration, from 4: below zero, where no state may
    // start and any may go.
    assert_series(
        &text,
        "P",
        &[1.0, 3.0],
        &[decay(1.0) - 3.0, decay(3.0) - 3.0],
    );
    let gone = |time: f64| 8.0 * (1.0 - exp(-0.5 * time));
    assert_series(&text, "Q", &[1.0, 3.0], &[gone(1.0), gone(3.0)]);
}

/// A model with nothing that moves still has its values, a negative one among them.
#[test]
fn a_model_with_no_state_and_a_negative_start_are_read() {
    let text = r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m"><listOfParameters><parameter id="p" value="-3" constant="true"/></listOfParameters></model>
</sbml>"#;
    assert_series(text, "p", &[0.0, 2.0], &[-3.0, -3.0]);
    let moving = document(
        &format!(r#"<rateRule variable="P">{}</rateRule>"#, math(&cn(1.0))),
        "",
    )
    .replace(r#"id="P" value="1""#, r#"id="P" value="-2""#);
    assert_series(&moving, "P", &[1.0, 3.0], &[-1.0, 1.0]);
}

/// What says nothing under Level 3 Version 2 is left out and named, never guessed.
#[test]
fn events_and_rules_without_math_say_nothing_and_are_named() {
    let whole = Event::new("silent", after(1.0), vec![("P", cn(7.0))]).xml();
    let without = |part: &str| whole.replace(&math(part), "");
    for text in [
        document("", &without(&after(1.0))),
        document("", &without(&cn(7.0))),
        document(r#"<rateRule variable="P"/>"#, ""),
    ] {
        let imported = import(&text, &["P"]).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(solved(&imported, "P", &[2.0]).unwrap(), [1.0]);
        assert!(
            imported.certificate.entries.iter().any(|entry| {
                entry.explanation.contains("not declared") || entry.explanation.contains("no math")
            }),
            "{:?}",
            imported.certificate.entries
        );
    }
}

#[test]
fn what_an_event_may_not_do_is_refused_by_name() {
    let assigned = format!(
        r#"<assignmentRule variable="P">{}</assignmentRule>"#,
        math(&cn(2.0))
    );
    let algebraic = format!(
        r#"<algebraicRule>{}</algebraicRule>"#,
        math(&apply("minus", &[&ci("P"), &ci("S")]))
    );
    let set = |variable| Event::new("e", after(1.0), vec![(variable, cn(2.0))]).xml();
    let late = Event {
        delay: Some(cn(1.0)),
        ..Event::new("e", after(1.0), vec![("S", cn(2.0))])
    };
    let grow = Event::new("grow", after(1.5), vec![("V", cn(4.0))]);
    let cases = [
        (
            document(&assigned, &set("P")),
            "it changes `P`, which a rule sets",
        ),
        (document("", &set("nothing")), "it changes `nothing`"),
        (
            document(&algebraic, &set("Q")),
            "events beside an algebraic rule are not read",
        ),
        // The size where the event fires is 2, where it is applied 4: which one a concentration
        // computed at the trigger is multiplied by is the later, which it cannot read.
        (
            document("", &(late.xml() + &grow.xml())),
            "the size of `V` may be another where they are given",
        ),
    ];
    for (text, needle) in cases {
        let error = import(&text, &["S"]).unwrap_err();
        assert!(error.contains(needle), "{needle}: {error}");
    }
}

/// Beside parameters whose units cannot be checked the time is read as a number, so `exp(-k t)`
/// holds; an `<apply>` around another is a pair of brackets.
#[test]
fn the_time_is_read_beside_parameters_without_units() {
    let argument = apply("times", &[&apply("minus", &[&ci("k")]), TIME]);
    let rate = apply("exp", &[&format!("<apply>{argument}</apply>")]);
    let text = document(
        &format!(r#"<rateRule variable="P">{}</rateRule>"#, math(&rate)),
        "",
    );
    let expected = |time: f64| 1.0 + 2.0 * (1.0 - exp(-0.5 * time));
    assert_series(&text, "P", &[1.0, 3.0], &[expected(1.0), expected(3.0)]);
}

/// A piece may last until a time a parameter gives: `P` grows at 1 until `4 k = 2`. Without an
/// `<otherwise>`, two pieces that oppose each other leave no time undefined.
#[test]
fn a_piecewise_switches_at_a_parameters_time_and_needs_no_otherwise_where_its_pieces_cover_all() {
    let until = apply("times", &[&cn(4.0), &ci("k")]);
    let pieces = format!(
        "<piecewise><piece>{}{}</piece><piece>{}{}</piece></piecewise>",
        cn(1.0),
        apply("leq", &[TIME, &until]),
        cn(0.25),
        apply("gt", &[TIME, &until]),
    );
    let text = document(
        &format!(r#"<rateRule variable="P">{}</rateRule>"#, math(&pieces)),
        "",
    );
    assert_series(&text, "P", &[1.0, 2.0, 6.0], &[2.0, 3.0, 4.0]);
    // The same instant and pieces that leave it out: undefined there.
    let open = text.replace("<leq/>", "<lt/>");
    let error = import(&open, &["P"]).unwrap_err();
    assert!(error.contains("no <otherwise>"), "{error}");
    // A branch that jumps where a parameter crosses a number is not a switch in time.
    let jumps = text.replace(TIME, &ci("k"));
    let error = import(&jumps, &["P"]).unwrap_err();
    assert!(
        error.contains("reads the parameter `k` and not the time"),
        "{error}"
    );
}

/// Level 2 Versions 3 and 5 say what Version 4 does of everything read here.
#[test]
fn level_2_versions_3_to_5_are_read() {
    for version in 3..=5 {
        let text = format!(
            r#"<sbml xmlns="http://www.sbml.org/sbml/level2/version{version}" level="2" version="{version}">
  <model id="m">
    <listOfCompartments><compartment id="V" size="2"/></listOfCompartments>
    <listOfSpecies><species id="S" compartment="V" initialAmount="8"/></listOfSpecies>
    <listOfReactions><reaction id="loss"><listOfReactants><speciesReference species="S"/></listOfReactants>
      <kineticLaw>{}<listOfParameters><parameter id="k" value="0.5"/></listOfParameters></kineticLaw>
    </reaction></listOfReactions>
  </model>
</sbml>"#,
            math(&apply("times", &[&ci("k"), &ci("S"), &ci("V")]))
        );
        assert_series(&text, "S", &[1.0, 3.0], &[decay(1.0), decay(3.0)]);
    }
}

/// An initial assignment is evaluated once, where the simulation starts: its time is 0, whatever
/// the math around it, and never a clock that runs on. `P` starts at 1 and grows at `k = 0.25 +
/// time`, read once.
#[test]
fn an_initial_assignment_reads_the_time_once_at_the_start() {
    let text = document(
        &format!(r#"<rateRule variable="P">{}</rateRule>"#, math(&ci("k"))),
        "",
    )
    .replace(
        "<listOfRules>",
        &format!(
            r#"<listOfInitialAssignments><initialAssignment symbol="k">{}</initialAssignment></listOfInitialAssignments><listOfRules>"#,
            math(&apply("plus", &[&cn(0.25), TIME]))
        ),
    );
    assert!(text.contains("initialAssignment symbol"));
    let start = 1.0;
    assert_series(&text, "P", &[2.0, 4.0], &[start + 0.5, start + 1.0]);
}

/// A function of numbers alone is its number: `arcsin(1)` has a value and no finite derivative, and
/// a delay of it is a time like any other.
#[test]
fn a_function_of_numbers_with_no_derivative_there_is_its_value() {
    let mut late = Event::new("late", after(1.0), vec![("P", cn(5.0))]);
    late.delay = Some(apply("arcsin", &[&cn(1.0)]));
    let text = document("", &late.xml());
    assert_series(&text, "P", &[2.5, 2.6], &[1.0, 5.0]);
}

const RATE_OF: &str = r#"<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/rateOf">rateOf</csymbol>"#;

fn rate_rule(variable: &str, content: &str) -> String {
    format!(
        r#"<rateRule variable="{variable}">{}</rateRule>"#,
        math(content)
    )
}

/// Each trigger is `t > 1` written another way, so each fires at 1 and once. A negation carried
/// into `and`, `or`, a comparison or a function's body the wrong way never fires or fires at 0.
#[test]
fn a_trigger_written_with_negations_fires_where_its_plain_form_does() {
    let early = apply("leq", &[TIME, &cn(1.0)]);
    let nothing = "<false/>".to_string();
    let always = "<true/>".to_string();
    let forms = [
        apply("not", &[&early]),
        apply("not", &[&apply("lt", &[TIME, &cn(1.0)])]),
        apply("or", &[&nothing, &after(1.0)]),
        apply("and", &[&always, &after(1.0)]),
        apply("not", &[&apply("or", &[&early, &nothing])]),
        apply("not", &[&apply("and", &[&early, &always])]),
        apply("and", &[&after(1.0), &apply("not", &[&nothing])]),
        apply("xor", &[&after(1.0), &nothing]),
        apply("implies", &[&early, &nothing]),
        format!("<apply><ci>late</ci>{TIME}</apply>"),
    ];
    let late = format!(
        r#"<listOfFunctionDefinitions><functionDefinition id="late">{}</functionDefinition></listOfFunctionDefinitions><listOfCompartments>"#,
        math(&format!(
            "<lambda><bvar><ci>x</ci></bvar>{}</lambda>",
            apply("gt", &[&ci("x"), &cn(1.0)])
        ))
    );
    for form in forms {
        let event = Event::new("e", form, vec![("P", apply("plus", &[&ci("P"), &cn(6.0)]))]);
        let text = document("", &event.xml()).replace("<listOfCompartments>", &late);
        assert_series(&text, "P", &[0.9, 1.1, 4.0], &[1.0, 7.0, 7.0]);
    }
    // `Q != 0` holds on either side of zero.
    for value in [1.0, -1.0] {
        let step = Event::new("step", after(1.0), vec![("Q", cn(value))]);
        let apart = Event::new(
            "apart",
            apply("neq", &[&ci("Q"), &cn(0.0)]),
            vec![("P", cn(4.0))],
        );
        let text = document("", &(step.xml() + &apart.xml()));
        assert_series(&text, "P", &[0.5, 2.0], &[1.0, 4.0]);
    }
}

/// A trigger is written out as clauses: one that never holds is left out by name, and one of more
/// clauses than are held is refused, whether they are listed or come of a product.
#[test]
fn a_trigger_that_never_holds_is_named_and_one_of_too_many_clauses_is_refused() {
    let set = |trigger: String| document("", &Event::new("e", trigger, vec![("P", cn(7.0))]).xml());
    for never in [
        "<false/>".to_string(),
        apply("and", &[&after(1.0), "<false/>"]),
        apply("not", &["<true/>"]),
    ] {
        let imported = import(&set(never), &["P"]).unwrap();
        assert_eq!(solved(&imported, "P", &[2.0]).unwrap(), [1.0]);
        assert!(imported
            .certificate
            .entries
            .iter()
            .any(|entry| entry.explanation.contains("its trigger never holds")));
    }
    let pair = apply("or", &[&after(1.0), &after(2.0)]);
    let product = apply("and", &[pair.as_str(); 9]);
    let one = after(1.0);
    let listed = apply("or", &vec![one.as_str(); 257]);
    for trigger in [product, listed] {
        let error = import(&set(trigger), &["P"]).unwrap_err();
        assert!(error.contains("more than 256 clauses"), "{error}");
    }
    // One factor fewer is 256 clauses, which are held.
    import(&set(apply("and", &[pair.as_str(); 8])), &["P"]).unwrap();
}

/// A delay may be computed: `1 / k = 2`, so what fires at 1 is given at 3.
#[test]
fn a_delay_that_reads_a_parameter_is_its_value() {
    let event = Event {
        delay: Some(apply("divide", &[&cn(1.0), &ci("k")])),
        ..Event::new("late", after(1.0), vec![("P", cn(5.0))])
    };
    let text = document("", &event.xml().replace("<trigger", "<notes/><trigger"));
    assert_series(&text, "P", &[2.9, 3.1], &[1.0, 5.0]);
}

/// A parameter that starts below zero, or where an initial assignment says, is held as its
/// distance from there, and an event gives it the value it states and not that distance.
#[test]
fn an_event_sets_a_parameter_to_its_value_wherever_it_started() {
    let event = Event::new("e", after(1.0), vec![("Q", cn(3.0))]);
    let below = document("", &event.xml()).replace(r#"id="Q" value="0""#, r#"id="Q" value="-2""#);
    assert_series(&below, "Q", &[0.5, 2.0], &[-2.0, 3.0]);
    let assigned = document("", &event.xml()).replace(
        "<listOfRules>",
        &format!(
            r#"<listOfInitialAssignments><initialAssignment symbol="Q">{}</initialAssignment></listOfInitialAssignments><listOfRules>"#,
            math(&apply("times", &[&cn(4.0), &ci("k")]))
        ),
    );
    assert_series(&assigned, "Q", &[0.5, 2.0], &[2.0, 3.0]);
}

/// `Q' = rateOf(S)` from 0 is `S(t) - S(0)`, whatever moves `S`: a stoichiometry that grows, a
/// conversion factor, two reactions, a compartment that grows under it, or `S` read as an amount.
/// Each closed form is the one its own part left out would miss.
#[test]
fn the_rate_of_a_species_holds_everything_that_moves_it() {
    let rate_of = |id: &str| format!("<apply>{RATE_OF}{}</apply>", ci(id));
    let follow = rate_rule("Q", &rate_of("S"));
    let still = document(&follow, "");
    let grows = |id: &str| document(&(follow.clone() + &rate_rule(id, &cn(1.0))), "");
    let second = r#"<listOfReactions><reaction id="again" reversible="false">
        <listOfReactants><speciesReference species="S" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw>LAW</kineticLaw></reaction>"#
        .replace("LAW", &math(&apply("times", &[&ci("k"), &ci("S"), &ci("V")])));
    let amount = still.replace(
        r#"hasOnlySubstanceUnits="false""#,
        r#"hasOnlySubstanceUnits="true""#,
    );
    let factor = still
        .replace(
            r#"<species id="S""#,
            r#"<species conversionFactor="c" id="S""#,
        )
        .replace(
            "<listOfParameters>",
            r#"<listOfParameters><parameter id="c" value="3" constant="true"/>"#,
        );
    type Closed = fn(f64) -> f64;
    let cases: [(&str, String, Closed); 5] = [
        ("stoichiometry", grows("n"), |t| {
            4.0 * exp(-0.5 * (t + 0.5 * t * t)) - 4.0
        }),
        ("conversion", factor, |t| 4.0 * exp(-1.5 * t) - 4.0),
        (
            "two reactions",
            still.replace("<listOfReactions>", &second),
            |t| 4.0 * exp(-t) - 4.0,
        ),
        ("compartment", grows("V"), |t| {
            8.0 * exp(-0.5 * t) / (2.0 + t) - 4.0
        }),
        // The law reads the amount times `V = 2`, so the amount leaves at `2 k`.
        ("amount", amount, |t| 8.0 * exp(-t) - 8.0),
    ];
    for (name, text, closed) in cases {
        println!("{name}");
        assert_series(&text, "Q", &[1.0, 2.0], &[closed(1.0), closed(2.0)]);
    }
    // What nothing moves has a rate of zero, and what a rule sets has one only where it is still.
    let assigned = |value: String| {
        format!(
            r#"<assignmentRule variable="P">{}</assignmentRule>{}"#,
            math(&value),
            rate_rule("Q", &rate_of("P"))
        )
    };
    assert_series(&document(&assigned(cn(3.0)), ""), "Q", &[2.0], &[0.0]);
    assert_series(
        &document(&rate_rule("Q", &rate_of("k")), ""),
        "Q",
        &[2.0],
        &[0.0],
    );
    let error = import(&document(&assigned(ci("S")), ""), &["Q"]).unwrap_err();
    assert!(
        error.contains("the rate of change of `P`, which a rule or a kinetic law sets"),
        "{error}"
    );
}

/// A size a rule assigns is read where the concentration is (`8 exp(-k t) / 4`), and a model whose
/// one moving part is a compartment declares the parameter a package must have, by name.
#[test]
fn a_compartment_may_be_assigned_or_all_there_is() {
    let rule = format!(
        r#"<assignmentRule variable="V">{}</assignmentRule>"#,
        math(&cn(4.0))
    );
    assert_series(
        &document(&rule, ""),
        "S",
        &[0.0, 1.0],
        &[2.0, 2.0 * exp(-0.5)],
    );
    let alone = format!(
        r#"<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m"><listOfCompartments><compartment id="V" size="2" constant="false"/></listOfCompartments>
  <listOfRules>{}</listOfRules></model></sbml>"#,
        rate_rule("V", &cn(1.0))
    );
    assert_series(&alone, "V", &[1.0, 3.0], &[3.0, 5.0]);
    let declared = import(&alone, &["V"]).unwrap().declared;
    assert!(
        declared
            .iter()
            .any(|line| line.contains("the model has none")),
        "{declared:?}"
    );
}

#[test]
fn what_the_import_cannot_place_is_refused_by_name() {
    let event = Event::new("e", after(1.0), vec![("P", cn(7.0))]).xml();
    let whole = document("", &event);
    let algebraic = document(
        &format!(
            r#"<algebraicRule>{}</algebraicRule>"#,
            math(&apply("minus", &[&ci("V"), &cn(2.0)]))
        ),
        "",
    );
    let lawless = document(&rate_rule("Q", &ci("loss")), "");
    let law = math(&apply("times", &[&ci("k"), &ci("S"), &ci("V")]));
    for (text, needle) in [
        (
            whole.replace("<trigger", "<cause/><trigger"),
            "event `e`: the element <cause> is not read",
        ),
        (
            algebraic,
            "compartment `V`'s size is left to an algebraic rule",
        ),
        (
            lawless.replace(&format!("<kineticLaw>{law}</kineticLaw>"), ""),
            "reaction `loss` has no kinetic law with math",
        ),
    ] {
        let error = import(&text, &["S"]).unwrap_err();
        assert!(error.contains(needle), "{needle}: {error}");
    }
    let request = |covariates: &[&str], time_unit: Option<&str>| SbmlImportRequest {
        observe: vec!["S".into()],
        allow_lossy: true,
        time_unit: time_unit.map(str::to_string),
        covariates: covariates.iter().map(|id| id.to_string()).collect(),
        ..SbmlImportRequest::default()
    };
    let error = import_sbml(&whole, &request(&["P"], Some("h"))).unwrap_err();
    assert!(
        error.contains("`P` is to be read as a covariate, but an event changes it"),
        "{error}"
    );
    // A trigger that reads no time still needs its delay's unit.
    let low = Event::new(
        "low",
        apply("leq", &[&ci("S"), &cn(1.0)]),
        vec![("P", cn(7.0))],
    );
    let error = import_sbml(&document("", &low.xml()), &request(&[], None)).unwrap_err();
    assert!(error.contains("pass --time-unit"), "{error}");
}

/// Level 3 Version 2 lets an event have no trigger and an assignment no math: each says nothing.
#[test]
fn an_event_without_a_trigger_and_an_assignment_without_math_are_left_out_by_name() {
    let event = Event::new("silent", after(1.0), vec![("P", cn(7.0))]).xml();
    let start = event.find("<trigger").unwrap();
    let end = event.find("</trigger>").unwrap() + "</trigger>".len();
    let untriggered = format!("{}{}", &event[..start], &event[end..]);
    let unassigned = document("", "").replace(
        "<listOfRules>",
        r#"<listOfInitialAssignments><initialAssignment symbol="P"/></listOfInitialAssignments><listOfRules>"#,
    );
    for (text, construct) in [
        (document("", &untriggered), "event silent"),
        (unassigned, "initial assignment P"),
    ] {
        let imported = import(&text, &["P"]).unwrap();
        assert_eq!(solved(&imported, "P", &[2.0]).unwrap(), [1.0]);
        assert!(imported
            .certificate
            .entries
            .iter()
            .any(|entry| entry.construct == construct));
    }
}
