p='/Users/jprybylski/mantra-wt-events/crates/mantra-engine/tests/model_events_native.rs'
s=open(p).read()
# share the difference check between the lumped and history tests
i=s.index("/// Every derivative order of a lumped plan's rules"); j=s.index("/// The lumped plan is the occasion-level plan",i)
s=s[:i]+'''/// Every derivative order at `eta` is the difference of the order below it along `direction` (a
/// weight per effect, each of which moves a prediction), and every pass gives one answer. The
/// stencil has five points: with three transit stages an hour after a moving dose, a two-point
/// difference is short by 1e-4 at this step.
fn orders_are_differences(
    plan: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    eta: &[f64],
    direction: &[f64],
    name: &str,
) {
    assert_eq!(direction.len(), eta.len());
    let centre = joint_jets(plan, subject, eta);
    let n = centre[0].d1.len();
    let fixed = n - eta.len();
    let largest = |of: &dyn Fn(&mantra_model::HigherOrderDual) -> f64| {
        centre.iter().map(of).fold(0.0_f64, f64::max)
    };
    let most = |count: usize, at: &dyn Fn(usize) -> f64| {
        (0..count).fold(0.0_f64, |m, k| m.max(at(k).abs()))
    };
    let scale = [
        largest(&|d| most(n, &|k| d.d1[k])),
        largest(&|d| most(n * n, &|k| d.d2[k / n][k % n])),
        largest(&|d| most(n * n * n, &|k| d.d3[[k / n / n, k / n % n, k % n]])),
        largest(&|d| {
            most(n * n * n * n, &|k| {
                d.d4[[k / n / n / n, k / n / n % n, k / n % n, k % n]]
            })
        }),
    ];
    for (k, weight) in direction.iter().enumerate() {
        assert!(
            *weight == 0.0 || centre.iter().any(|d| d.d1[fixed + k].abs() > 1e-4),
            "{name}: effect {k} moves no prediction"
        );
    }
    let h = 1e-4;
    let at = |steps: f64| {
        let moved: Vec<f64> = eta
            .iter()
            .zip(direction)
            .map(|(eta, weight)| eta + steps * h * weight)
            .collect();
        joint_jets(plan, subject, &moved)
    };
    let sides = [at(-2.0), at(-1.0), at(1.0), at(2.0)];
    let along = |of: &dyn Fn(usize) -> f64| -> f64 {
        direction
            .iter()
            .enumerate()
            .map(|(k, weight)| weight * of(fixed + k))
            .sum()
    };
    for (row, jet) in centre.iter().enumerate() {
        let slope = |of: &dyn Fn(&mantra_model::HigherOrderDual) -> f64| {
            let [a, b, c, d] = [0, 1, 2, 3].map(|side| of(&sides[side][row]));
            (a - 8.0 * b + 8.0 * c - d) / (12.0 * h)
        };
        let check = |order: usize, got: f64, want: f64| {
            let what = format!("{name} order {order} of record {row}");
            close(got, want, scale[order - 1], 1e-6, &what);
        };
        check(1, along(&|s| jet.d1[s]), slope(&|d| d.value));
        for a in 0..n {
            check(2, along(&|s| jet.d2[s][a]), slope(&|d| d.d1[a]));
            for b in 0..n {
                check(3, along(&|s| jet.d3[[s, a, b]]), slope(&|d| d.d2[a][b]));
                for c in 0..n {
                    let got = along(&|s| jet.d4[[s, a, b, c]]);
                    check(4, got, slope(&|d| d.d3[[a, b, c]]));
                }
            }
        }
    }
    let values = simulate_subject(plan, subject, eta, policy()).unwrap();
    let first = simulate_subject_with_sensitivities(plan, subject, eta, policy()).unwrap();
    let second =
        simulate_subject_with_joint_second_order_sensitivities(plan, subject, eta, policy())
            .unwrap();
    for (row, jet) in centre.iter().enumerate() {
        let near = |got: f64, want: f64, scale: f64| {
            close(got, want, scale, 1e-11, &format!("{name} passes"))
        };
        near(values[row].prediction, jet.value, jet.value.abs());
        for (k, got) in first[row].eta_derivatives.iter().enumerate() {
            near(*got, jet.d1[fixed + k], scale[0]);
        }
        for a in 0..n {
            near(second[row].gradient[a], jet.d1[a], scale[0]);
            for b in 0..n {
                near(second[row].hessian[a][b], jet.d2[a][b], scale[1]);
            }
        }
    }
}

/// The instants and amounts of a lumped plan's rules move with the effects of each chain's own
/// occasion, exactly at every order.
#[test]
fn a_lumped_plans_derivatives_are_the_differences_of_the_order_below() {
    for kind in &lumped_kinds() {
        let (plan, eta) = lumped(kind);
        // Read while the zero-order kernel still holds the dose at 12 + T2 (18.06 h).
        let soon = json!({"time": 18.9, "order": 1, "source_row": 700,
                          "kind": "observation", "value": 1.0});
        let subject = &switched_subject(kind, vec![soon]);
        let mut direction = vec![0.0; eta.len()];
        let tail = eta.len() - SWITCHED.len();
        direction[tail..].copy_from_slice(&[1.0, -0.7, 0.6, 0.9, -0.8]);
        orders_are_differences(&plan, subject, &eta, &direction, kind.name);
    }
}

'''+s[j:]
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
r('''fn lumped_kinds() -> impl Iterator<Item = &'static Kind> {
    KINDS.iter().chain([&TRANSIT, &TRANSIT_ROUTES])
}
''','''/// The kernels with state alone, the stage chain, and one that folds its history at a boundary.
fn lumped_kinds() -> Vec<Kind> {
    let history = history_kinds()
        .into_iter()
        .filter(|kind| kind.name.contains("(sequential"));
    KINDS
        .iter()
        .chain([&TRANSIT, &TRANSIT_ROUTES])
        .map(|kind| Kind { ..*kind })
        .chain(history)
        .collect()
}

/// Whether the kernel's absorption state is reset whole or not at all.
fn resets_whole(kind: &Kind) -> bool {
    kind.name.starts_with("transit") || kind.name.contains("submodel")
}
''')
r('for kind in lumped_kinds() {','for kind in &lumped_kinds() {')
i=s.index('fn switched(')
s=s[:i]+s[i:].replace('let named = if kind.name.starts_with("transit") {','let named = if resets_whole(kind) {')
s=s.rstrip('\n')+'\n'+open('/Users/jprybylski/mantra-wt-events/target/handoff-drafts/history_tests.rs').read()
open(p,'w').write(s)
