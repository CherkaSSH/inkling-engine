//! Nano's Pixtral image processor and prompt layout.
use std::io::{BufRead, Cursor, Seek};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage};
use serde_json::Value;

const PATCH: usize = 14 * 2; // The projector merges each 2x2 group.
const LONGEST_EDGE: u32 = 1540;
const MEAN: [f32; 3] = [0.48145467, 0.4578275, 0.40821072];
const STD: [f32; 3] = [0.26862955, 0.2613026, 0.2757771];
const MARKER: &str = "[IMG]";
const BREAK: &str = "[IMG_BREAK]";
const END: &str = "[IMG_END]";

pub(crate) struct Image {
    /// Interleaved normalized RGB, row-major.
    pub pixels: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

impl Image {
    /// One projected vector per merged patch, plus a learned break between rows.
    pub(crate) fn tokens(&self) -> usize {
        (self.width / PATCH + 1) * (self.height / PATCH) - 1
    }
}

/// Expand after chat rendering. Each patch and row break consumes a projected vector,
/// whereas [IMG_END] uses the language model's own token embedding.
pub(crate) fn expand(prompt: &str, images: &[Image]) -> Result<String, String> {
    let mut parts = prompt.split(MARKER);
    let extra = images
        .iter()
        .map(|img| {
            (img.tokens() - 1) * MARKER.len() + END.len() + (img.height / PATCH - 1) * (BREAK.len() - MARKER.len())
        })
        .sum::<usize>();
    let mut out = String::with_capacity(prompt.len() + extra);
    out.push_str(parts.next().unwrap());
    for img in images {
        let tail = parts.next().ok_or("more images than [IMG] markers in prompt")?;
        for row in 0..img.height / PATCH {
            if row > 0 {
                out.push_str(BREAK);
            }
            for _ in 0..img.width / PATCH {
                out.push_str(MARKER);
            }
        }
        out.push_str(END);
        out.push_str(tail);
    }
    if parts.next().is_some() {
        return Err("unmatched [IMG] marker in prompt".into());
    }
    Ok(out)
}

/// Only the CLI may open local files.
pub(crate) fn load(path: &str) -> Result<Image, String> {
    let reader = ImageReader::open(path)
        .and_then(|r| r.with_guessed_format())
        .map_err(|e| format!("cannot read image {path}: {e}"))?;
    decode(reader).map_err(|e| format!("invalid image {path}: {e}"))
}

/// Decode OpenAI image parts in template order, including parallel tool replies.
pub(crate) fn parse(messages: &Value) -> Result<Vec<Image>, String> {
    let parts = super::chat::image_parts(messages)?;
    let mut images = Vec::with_capacity(parts.len());
    // Limit retained float buffers independently of compressed request size.
    let mut remaining = 32 * 1024 * 1024;
    for part in parts {
        let field = part.get("image_url").unwrap_or(&part["image"]);
        let url = field["url"].as_str().or_else(|| field.as_str()).ok_or("expected image_url.url")?;
        let img = data_url(url)?;
        remaining = usize::checked_sub(remaining, img.width * img.height)
            .ok_or("combined resized images exceed 32 megapixels")?;
        images.push(img);
    }
    Ok(images)
}

fn data_url(url: &str) -> Result<Image, String> {
    const EXPECTED: &str = "image_url must be a base64 PNG or JPEG data URL";
    let (header, data) = url.split_once(',').ok_or(EXPECTED)?;
    let format = if header.eq_ignore_ascii_case("data:image/png;base64") {
        ImageFormat::Png
    } else if header.eq_ignore_ascii_case("data:image/jpeg;base64")
        || header.eq_ignore_ascii_case("data:image/jpg;base64")
    {
        ImageFormat::Jpeg
    } else {
        return Err(EXPECTED.into());
    };
    if data.len() > 128 * 1024 * 1024 {
        return Err("base64 image exceeds 128 MiB".into());
    }
    let bytes = STANDARD.decode(data).map_err(|e| format!("invalid image base64: {e}"))?;
    decode(ImageReader::with_format(Cursor::new(bytes), format))
}

fn decode(reader: ImageReader<impl BufRead + Seek>) -> Result<Image, String> {
    let decoder = reader.into_decoder().map_err(|e| format!("cannot open image: {e}"))?;
    let (w, h) = decoder.dimensions();
    if u64::from(w) * u64::from(h) > 64 * 1024 * 1024 {
        return Err("source image exceeds 64 megapixels".into());
    }
    let image = DynamicImage::from_decoder(decoder).map_err(|e| format!("cannot decode image: {e}"))?;
    Ok(preprocess(&image.into_rgb8()))
}

fn target_size(w: u32, h: u32) -> (usize, usize) {
    // First round to whole pixels like Python's round(), then round up to
    // merged patches. Small images only grow to the next patch boundary.
    let ratio = f64::from(w.max(h).max(LONGEST_EDGE)) / f64::from(LONGEST_EDGE);
    let align = |n| {
        let pixels = (f64::from(n) / ratio).round_ties_even() as usize;
        pixels.max(1).next_multiple_of(PATCH)
    };
    (align(w), align(h))
}

struct Filter {
    offsets: [usize; 4],
    weights: [f32; 4],
}

// OpenCV INTER_CUBIC on floats. The image crate's CatmullRom kernel has a
// different coefficient and antialiases downsampling, unlike this projector.
fn filters(src: u32, dst: usize, stride: usize) -> impl Iterator<Item = Filter> {
    let scale = f64::from(src) / dst as f64;
    (0..dst).map(move |i| {
        let pos = ((i as f64 + 0.5) * scale - 0.5) as f32;
        let base = pos.floor() as i32;
        let offsets = [-1, 0, 1, 2].map(|j| (base + j).clamp(0, src as i32 - 1) as usize * stride);
        let x = pos - base as f32;
        let y = 1.0 - x;
        let a = -0.75 * x * y * y;
        let b = (1.25 * x - 2.25) * x * x + 1.0;
        let c = (1.25 * y - 2.25) * y * y + 1.0;
        Filter { offsets, weights: [a, b, c, 1.0 - a - b - c] }
    })
}

fn normalize(rgb: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|c| (rgb[c] / 255.0 - MEAN[c]) / STD[c])
}

fn preprocess(src: &RgbImage) -> Image {
    let (w, h) = src.dimensions();
    let (width, height) = target_size(w, h);
    let mut pixels = Vec::with_capacity(width * height * 3);
    if (width, height) == (w as usize, h as usize) {
        for p in src.pixels() {
            pixels.extend(normalize(p.0.map(f32::from)));
        }
    } else {
        let cols: Vec<_> = filters(w, width, 3).collect();
        let bytes = src.as_raw();
        for row in filters(h, height, w as usize * 3) {
            for col in &cols {
                let mut rgb = [0.0; 3];
                for j in 0..4 {
                    for i in 0..4 {
                        let offset = row.offsets[j] + col.offsets[i];
                        let weight = row.weights[j] * col.weights[i];
                        for c in 0..3 {
                            rgb[c] += f32::from(bytes[offset + c]) * weight;
                        }
                    }
                }
                // Cubic overshoot is part of the model input. Don't clip to u8.
                pixels.extend(normalize(rgb));
            }
        }
    }
    Image { pixels, width, height }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageEncoder, Rgb, codecs::png::PngEncoder};
    use serde_json::json;

    #[test]
    fn rounds_to_pixels_before_aligning_to_merged_patches() {
        assert_eq!(target_size(1, 29), (28, 56));
        assert_eq!(target_size(1980, 1080), (1540, 840));
        assert_eq!(target_size(57, 3080), (28, 1540)); // 28.5 rounds to even
        assert_eq!(target_size(59, 3080), (56, 1540));
        assert_eq!(target_size(3081, 1), (1540, 28));
    }

    #[test]
    fn preserves_float_cubic_overshoot_and_rgb_order() {
        let src = RgbImage::from_raw(2, 1, vec![0, 255, 0, 255, 0, 0]).unwrap();
        let img = preprocess(&src);
        // Destination column 3 samples source x = -0.25, with replicated edges.
        let expected = [-0.10546875, 1.10546875, 0.0];
        for c in 0..3 {
            let value = img.pixels[3 * 3 + c] * STD[c] + MEAN[c];
            assert!((value - expected[c]).abs() < 1e-6);
        }
    }

    fn png_url(w: u32, h: u32, color: [u8; 3]) -> String {
        let mut bytes = Vec::new();
        let rgb = RgbImage::from_pixel(w, h, Rgb(color));
        PngEncoder::new(&mut bytes).write_image(rgb.as_raw(), w, h, image::ColorType::Rgb8.into()).unwrap();
        format!("data:image/png;base64,{}", STANDARD.encode(bytes))
    }

    #[test]
    fn interleaves_projected_rows_and_language_end_tokens() {
        let messages = json!([{"role":"user", "content":[
            {"type":"text", "text":"left"},
            {"type":"image_url", "image_url":{"url":png_url(56, 56, [255, 0, 0])}},
            {"type":"text", "text":"middle"},
            {"type":"input_image", "image_url":png_url(56, 28, [0, 255, 0])},
            {"type":"text", "text":"right"}
        ]}]);
        let images = parse(&messages).unwrap();
        assert!(images[0].pixels[0] > 1.9 && images[1].pixels[1] > 2.0);
        let prompt = super::super::chat::render(&messages, None, "low").unwrap();
        let expanded = expand(&prompt, &images).unwrap();
        assert!(expanded.contains("left[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]middle[IMG][IMG][IMG_END]right"));
        assert!(expand("[IMG]", &images).is_err());
        assert!(expand("[IMG][IMG][IMG]", &images).is_err());
    }

    #[test]
    fn rejects_server_paths_remote_urls_and_invalid_data() {
        for url in [
            "/tmp/x.png",
            "file:///tmp/x.png",
            "https://example.org/x.png",
            "data:image/png;base64,?",
            "data:image/jpeg;base64,YQ==",
        ] {
            assert!(data_url(url).is_err());
        }
    }
}
