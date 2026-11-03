//! PNG: the SVG this crate wrote, rasterized by resvg with only the bundled font registered, so
//! the pixels do not depend on the fonts installed where it runs. The PNG carries its DPI and no
//! timestamp, so the same SVG and settings give the same bytes.

use crate::{text, RenderError};

/// Rasterizes `svg` at `dpi` (the SVG's user unit is the CSS pixel, 96 per inch).
pub fn rasterize(svg: &str, dpi: f64) -> Result<Vec<u8>, RenderError> {
    rasterize_with_text(svg, dpi, &[])
}

/// [`rasterize`], writing `text` as PNG text chunks (`tEXt`, Latin-1 keywords and values) before
/// the image data.
pub fn rasterize_with_text(
    svg: &str,
    dpi: f64,
    text: &[(&str, &str)],
) -> Result<Vec<u8>, RenderError> {
    if !(dpi.is_finite() && dpi > 0.0) {
        return Err(RenderError::Settings(format!("dpi {dpi} is not positive")));
    }
    let mut fonts = resvg::usvg::fontdb::Database::new();
    fonts.load_font_data(text::REGULAR.to_vec());
    fonts.load_font_data(text::BOLD.to_vec());
    fonts.set_sans_serif_family(text::FAMILY);
    let options = resvg::usvg::Options {
        font_family: text::FAMILY.to_string(),
        fontdb: std::sync::Arc::new(fonts),
        ..resvg::usvg::Options::default()
    };
    let tree = resvg::usvg::Tree::from_str(svg, &options)
        .map_err(|e| RenderError::Raster(format!("the SVG does not parse: {e}")))?;
    let scale = dpi / 96.0;
    let size = tree.size();
    let (w, h) = (
        (size.width() as f64 * scale).round() as u32,
        (size.height() as f64 * scale).round() as u32,
    );
    if w == 0 || h == 0 || (w as u64) * (h as u64) > 400_000_000 {
        return Err(RenderError::Settings(format!(
            "a {w}x{h} pixel image is not drawn; choose another size or dpi"
        )));
    }
    let mut pixmap = resvg::tiny_skia::Pixmap::new(w, h)
        .ok_or_else(|| RenderError::Raster(format!("no {w}x{h} canvas")))?;
    resvg::render(
        &tree,
        resvg::tiny_skia::Transform::from_scale(scale as f32, scale as f32),
        &mut pixmap.as_mut(),
    );
    // tiny-skia holds premultiplied colour; a PNG holds straight alpha.
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for pixel in pixmap.pixels() {
        let c = pixel.demultiply();
        rgba.extend_from_slice(&[c.red(), c.green(), c.blue(), c.alpha()]);
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, w, h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let per_metre = (dpi / 0.0254).round() as u32;
        encoder.set_pixel_dims(Some(png::PixelDimensions {
            xppu: per_metre,
            yppu: per_metre,
            unit: png::Unit::Meter,
        }));
        for (keyword, value) in text {
            encoder
                .add_text_chunk(keyword.to_string(), value.to_string())
                .map_err(|e| RenderError::Raster(e.to_string()))?;
        }
        let mut writer = encoder
            .write_header()
            .map_err(|e| RenderError::Raster(e.to_string()))?;
        writer
            .write_image_data(&rgba)
            .map_err(|e| RenderError::Raster(e.to_string()))?;
    }
    Ok(out)
}

/// The `tEXt` chunks of a PNG, as (keyword, text).
pub fn text_chunks(bytes: &[u8]) -> Result<Vec<(String, String)>, RenderError> {
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let reader = decoder
        .read_info()
        .map_err(|e| RenderError::Raster(format!("the PNG does not parse: {e}")))?;
    Ok(reader
        .info()
        .uncompressed_latin1_text
        .iter()
        .map(|chunk| (chunk.keyword.clone(), chunk.text.clone()))
        .collect())
}
