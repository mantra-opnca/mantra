//! Draws one figure (two facet panels: a 90% band, a median line, observed points, a reference
//! line, a footer caption) with plotters, twice per backend, and reports what it found.
//! Usage: plotters-spike OUT_DIR FONT.ttf

use plotters::prelude::*;
use plotters::style::{register_font, FontStyle};
use sha2::{Digest, Sha256};
use std::path::Path;

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn draw<DB: DrawingBackend>(root: DrawingArea<DB, plotters::coord::Shift>) -> Result<(), Box<dyn std::error::Error>>
where
    DB::ErrorType: 'static,
{
    root.fill(&WHITE)?;
    let (body, footer) = root.split_vertically(440);
    let panels = body.split_evenly((1, 2));
    for (k, panel) in panels.iter().enumerate() {
        let scale = if k == 0 { 1.0 } else { 5.0 };
        let times = [0.5f64, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
        let conc: Vec<f64> = times.iter().map(|t| scale * 8.0 * ((-0.15 * t).exp() - (-1.2 * t).exp())).collect();
        let mut chart = ChartBuilder::on(panel)
            .caption(format!("dose: {}", if k == 0 { "10 mg" } else { "50 mg" }), ("sans-serif", 14))
            .margin(8)
            .x_label_area_size(30)
            .y_label_area_size(40)
            .build_cartesian_2d(0f64..25f64, 0f64..40f64)?;
        chart.configure_mesh().x_desc("Time (h)").y_desc("Concentration (mg/L)").draw()?;
        let band: Vec<(f64, f64)> = times.iter().zip(&conc).map(|(t, c)| (*t, c * 1.5)).chain(times.iter().zip(&conc).rev().map(|(t, c)| (*t, c * 0.6))).collect();
        chart.draw_series(std::iter::once(Polygon::new(band, RGBColor(0, 114, 178).mix(0.22))))?;
        chart.draw_series(LineSeries::new(times.iter().zip(&conc).map(|(t, c)| (*t, *c)), RGBColor(213, 94, 0)))?;
        chart.draw_series(times.iter().zip(&conc).map(|(t, c)| Circle::new((*t, c * 1.1), 3, BLACK)))?;
        chart.draw_series(LineSeries::new([(0.0, 0.05), (25.0, 0.05)], RGBColor(90, 90, 90)))?;
    }
    footer.draw(&Text::new(
        "Concentration by dose · model one_compartment_oral 3f2a9c0d1e7b · run run-20261102T101500 · draft",
        (10, 20),
        ("sans-serif", 11),
    ))?;
    root.present()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let out = Path::new(&args[1]);
    let font: &'static [u8] = Box::leak(std::fs::read(&args[2])?.into_boxed_slice());
    register_font("sans-serif", FontStyle::Normal, font).map_err(|_| "register font")?;
    std::fs::create_dir_all(out)?;
    let mut svgs = Vec::new();
    let mut pngs = Vec::new();
    for run in 0..2 {
        let mut svg = String::new();
        draw(SVGBackend::with_string(&mut svg, (720, 480)).into_drawing_area())?;
        let png = out.join(format!("plotters_{run}.png"));
        draw(BitMapBackend::new(&png, (1440, 960)).into_drawing_area())?;
        let svg_path = out.join(format!("plotters_{run}.svg"));
        std::fs::write(&svg_path, &svg)?;
        pngs.push(std::fs::read(&png)?);
        svgs.push(svg);
    }
    let svg = &svgs[0];
    let report = serde_json::json!({
        "plotters_version": "0.3.7",
        "features": ["svg_backend", "bitmap_backend", "bitmap_encoder", "ab_glyph"],
        "svg_bytes_identical_across_runs": svgs[0] == svgs[1],
        "png_bytes_identical_across_runs": pngs[0] == pngs[1],
        "svg_sha256": hex(svgs[0].as_bytes()),
        "png_sha256": hex(&pngs[0]),
        "svg_has_title": svg.contains("<title"),
        "svg_has_desc": svg.contains("<desc"),
        "svg_has_metadata": svg.contains("<metadata"),
        "svg_has_role_img": svg.contains("role=\"img\""),
        "svg_text_elements": svg.matches("<text").count(),
        "png_has_phys_chunk": pngs[0].windows(4).any(|w| w == b"pHYs"),
        "png_width_height": [1440, 960],
        "bitmap_scaling": "a bitmap is drawn at its pixel size: a 2x PNG redraws the figure at 1440x960 with every size in pixels, not the SVG at 192 dpi",
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
