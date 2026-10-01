//! Dump scrambled Sobol' points as JSON for the independent Python comparison
//! (`validation/scripts/explore_space_filling.py`): `sobol_points DIMS LOG2 REPLICATES SEED`.

use mantra_explore::ScrambledSobol;

fn main() {
    let a: Vec<u64> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let (dims, log2, reps, seed) = (a[0] as usize, a[1] as u32, a[2], a[3]);
    let mut out = Vec::new();
    for r in 0..reps {
        let s = ScrambledSobol::new(dims, seed, r, true).unwrap();
        out.push((0..1u64 << log2).map(|i| s.point(i)).collect::<Vec<_>>());
    }
    println!("{}", serde_json::to_string(&out).unwrap());
}
