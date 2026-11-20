//! NPAG (issue #304, `docs/extended-inference.md` section 6): nonparametric maximum likelihood of
//! a discrete mixing distribution of the random effects, on support points in the plan's
//! random-effect coordinates. The fixed-grid weights by Burke's primal-dual interior point
//! ([`interior_point`]), the support by Yamada et al.'s adaptive grid ([`grid`]).

pub mod grid;
pub mod interior_point;
