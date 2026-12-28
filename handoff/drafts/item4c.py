p='/Users/jprybylski/mantra-wt-events/crates/mantra-fit/tests/occasion_em_stages.rs'
s=open(p).read()
a="""/// A sampler's target on lumped occasion effects is the model written out: two compartments solved"""
assert s.count(a)==1
s=s.replace(a,"""/// With model event rules an occasion plan of a closed form is integrated, while its single-level
/// form runs the rules on the kernel (issue #332): the two agree to the solver's error, and the
/// stage takes the steps of the lumped plan declared by hand.
#[test]
fn an_occasion_plan_with_rules_takes_the_lumped_plans_steps() {
    use kernels::{Kernel, Mode};
    let kernel = Kernel::MichaelisMenten;
    let population = kernels::population(kernel, kernels::SEED, 6);
    let fit = |mode| {
        let mut model = kernel.model(
            &kernels::start_of(kernel),
            0.2,
            2.0 * kernel.sigma(),
            mode,
        );
        let science = &mut model["scientific_model"];
        if matches!(mode, Mode::Lumped) {
            let block = &mut science["random_effects"][0];
            let effects = block["effects"].as_array().unwrap().clone();
            block["structure"] = json!({"kind": "block_diagonal",
                "blocks": effects.iter().map(|e| json!([e])).collect::<Vec<_>>()});
        }
        science["model_events"] = json!([{"id": "extra", "trigger": {"kind": "state_start"},
            "events": [{"delay": {"source": "literal", "value": 3.217}, "unit": {"symbol": "h"},
                        "action": {"kind": "dose", "administration": "iv",
                                   "amount": {"source": "literal", "value": 40.0}}}]}]);
        let plan = kernels::plan(&model);
        assert_eq!(
            matches!(plan.kernel, mantra_model::CompiledComponent::GenericOde(_)),
            matches!(mode, Mode::Occasion)
        );
        fit_iterative_two_stage(&plan, &population, &policy(4), &two_stage(3)).unwrap()
    };
    let (occasion, lumped) = (fit(Mode::Occasion), fit(Mode::Lumped));
    assert!(occasion.single_level_form.is_some() && lumped.single_level_form.is_none());
    assert_eq!(occasion.iterations.len(), lumped.iterations.len());
    for (a, b) in occasion.iterations.iter().zip(&lumped.iterations) {
        let (a, b) = (a.laplace_objective, b.laplace_objective);
        assert!((a - b).abs() < 1e-6 * a.abs().max(1.0), "{a} {b}");
    }
}

"""+a)
open(p,'w').write(s)
