//! The candidate dictionary over a bank (`docs/postre.md` section 7). The dictionary itself is
//! `mantra-screening`'s `covariate_search::dictionary`, shared with every structure fitter; a
//! bank supplies its axes as the locations the groups move.

use mantra_data::SegmentedPopulation;
use mantra_model::ScientificModel;
use mantra_types::Result;

pub use mantra_screening::covariate_search::dictionary::{
    CandidatesRequest, Column, Dictionary, Group, GroupForm, GroupRefusal, LocationAxis, Structure,
};

use crate::bank::SurfaceBank;

/// Builds the dictionary over `bank` from the base fit's model and the population.
pub fn dictionary(
    bank: &SurfaceBank,
    model: &ScientificModel,
    population: &SegmentedPopulation,
    request: &CandidatesRequest,
) -> Result<Dictionary> {
    let axes: Vec<LocationAxis> = bank
        .axes
        .iter()
        .map(|axis| LocationAxis {
            individual_parameter: axis.individual_parameter.clone(),
            coordinate: axis.coordinate.clone(),
            chart: axis.chart.clone(),
        })
        .collect();
    mantra_screening::covariate_search::dictionary::dictionary(
        &axes,
        &bank.subjects,
        model,
        population,
        request,
    )
}
