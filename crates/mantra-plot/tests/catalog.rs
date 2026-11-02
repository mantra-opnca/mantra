//! Every catalog figure renders (issue #87, slice 2): SVG and PNG under each built-in theme, the
//! same bytes twice. `MANTRA_PLOT_DUMP=DIR` writes the light-theme PNGs for a look.

#[path = "support/catalog_figures.rs"]
mod catalog_figures;

use catalog_figures::catalog;
use mantra_plot_render::{render_png, RenderSettings};
use mantra_plot_spec::theme::resolve;
use mantra_plot_spec::Theme;

#[test]
fn every_catalog_figure_renders_the_same_bytes_under_every_theme() {
    let settings = RenderSettings::default();
    for name in Theme::BUILT_IN {
        let theme = resolve(&Theme::built_in(name).unwrap(), &[]).unwrap();
        for (id, figure) in catalog() {
            assert!(
                figure.problems(&[]).is_empty(),
                "{id}: {:?}",
                figure.problems(&[])
            );
            let (png, rendered) =
                render_png(&figure, &theme, &settings).unwrap_or_else(|e| panic!("{id}: {e}"));
            let (again, _) = render_png(&figure, &theme, &settings).unwrap();
            assert_eq!(png, again, "{id} under {name}");
            if name == "light" {
                if let Ok(dir) = std::env::var("MANTRA_PLOT_DUMP") {
                    std::fs::create_dir_all(&dir).unwrap();
                    std::fs::write(format!("{dir}/{id}.png"), &png).unwrap();
                    std::fs::write(format!("{dir}/{id}.svg"), rendered.svg.as_bytes()).unwrap();
                }
            }
        }
    }
}
