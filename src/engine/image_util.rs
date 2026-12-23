use std::io::Cursor;

use base64::Engine as _;
use image::{DynamicImage, GrayImage, ImageReader, Luma, Rgb, RgbImage};

use crate::error::{AppError, AppResult};

#[derive(Debug, Clone, Copy)]
pub struct ImageLimits {
    pub max_bytes: usize,
    pub max_side: u32,
}

/// Decode a base64 image string (supports optional `data:image/...;base64,` prefix and whitespace).
pub fn decode_base64_image(input: &str, field_name: &str, max_bytes: usize) -> AppResult<Vec<u8>> {
    decode_base64_image_inner(input, field_name, max_bytes, false)
}

/// Decode a base64 image string received via `application/x-www-form-urlencoded`.
///
/// Legacy clients frequently embed raw base64 into form bodies without percent-encoding `+`,
/// which URL form decoders convert into ASCII spaces (`' '`). After trimming outer whitespace,
/// interior `' '` characters are restored to `'+'` before standard base64 decoding.
pub fn decode_form_base64_image(
    input: &str,
    field_name: &str,
    max_bytes: usize,
) -> AppResult<Vec<u8>> {
    decode_base64_image_inner(input, field_name, max_bytes, true)
}

fn decode_base64_image_inner(
    input: &str,
    field_name: &str,
    max_bytes: usize,
    space_as_plus: bool,
) -> AppResult<Vec<u8>> {
    let trimmed = if space_as_plus {
        input.trim_matches(|c: char| matches!(c, '\r' | '\n' | '\t'))
    } else {
        input.trim()
    };
    if trimmed.trim().is_empty() {
        return Err(AppError::BadRequest(format!("{field_name} cannot be empty")));
    }

    let payload = if let Some(rest) = trimmed.trim_start().strip_prefix("data:") {
        rest.split_once(',')
            .map(|(_, data)| {
                if space_as_plus {
                    data.trim_matches(|c: char| matches!(c, '\r' | '\n' | '\t'))
                } else {
                    data.trim()
                }
            })
            .ok_or_else(|| {
                AppError::BadRequest(format!("{field_name} has malformed data URI prefix"))
            })?
    } else {
        trimmed
    };

    if space_as_plus {
        // Order avoids accidentally accepting outer decorative spaces as unpadded '+' characters:
        // 1. Strict padded STANDARD with all spaces restored to '+' (preserves leading/trailing '+').
        // 2. Strict padded STANDARD after trimming outer spaces (handles accidental padding whitespace).
        // 3. STANDARD_NO_PAD with all spaces restored to '+'.
        // 4. STANDARD_NO_PAD after trimming outer spaces.
        let outer_trimmed = payload.trim();
        let has_outer_spaces = outer_trimmed.len() != payload.len() && !outer_trimmed.is_empty();

        let first_err = match decode_cleaned_base64(payload, field_name, max_bytes, true, false) {
            Ok(d) => return Ok(d),
            Err(e) => e,
        };
        if has_outer_spaces {
            if let Ok(d) = decode_cleaned_base64(outer_trimmed, field_name, max_bytes, true, false)
            {
                return Ok(d);
            }
        }
        if let Ok(d) = decode_cleaned_base64(payload, field_name, max_bytes, true, true) {
            return Ok(d);
        }
        if has_outer_spaces {
            if let Ok(d) = decode_cleaned_base64(outer_trimmed, field_name, max_bytes, true, true) {
                return Ok(d);
            }
        }
        Err(first_err)
    } else {
        decode_cleaned_base64(payload, field_name, max_bytes, false, false)
            .or_else(|_| decode_cleaned_base64(payload, field_name, max_bytes, false, true))
    }
}

fn decode_cleaned_base64(
    payload: &str,
    field_name: &str,
    max_bytes: usize,
    space_as_plus: bool,
    no_pad: bool,
) -> AppResult<Vec<u8>> {
    // Strip ASCII whitespace (and optionally restore space -> '+' for unescaped form-urlencoded base64).
    let cleaned: std::borrow::Cow<'_, str> = if payload.bytes().any(|b| b.is_ascii_whitespace()) {
        std::borrow::Cow::Owned(
            payload
                .bytes()
                .filter_map(|b| {
                    if space_as_plus && b == b' ' {
                        Some('+')
                    } else if b.is_ascii_whitespace() {
                        None
                    } else {
                        Some(b as char)
                    }
                })
                .collect(),
        )
    } else {
        std::borrow::Cow::Borrowed(payload)
    };

    // Guard against huge allocations prior to decoding.
    let max_b64_len = (max_bytes / 3 + 2) * 4;
    if cleaned.len() > max_b64_len {
        return Err(AppError::BadRequest(format!(
            "{field_name} exceeds maximum image size of {} bytes",
            max_bytes
        )));
    }

    let decoded = if no_pad {
        base64::engine::general_purpose::STANDARD_NO_PAD.decode(cleaned.as_bytes())
    } else {
        base64::engine::general_purpose::STANDARD.decode(cleaned.as_bytes())
    }
    .map_err(|e| AppError::BadRequest(format!("{field_name} is not valid base64: {e}")))?;

    validate_raw_size(&decoded, field_name, max_bytes)?;
    Ok(decoded)
}

pub fn validate_raw_size(bytes: &[u8], field_name: &str, max_bytes: usize) -> AppResult<()> {
    if bytes.is_empty() {
        return Err(AppError::BadRequest(format!("{field_name} is empty")));
    }
    if bytes.len() > max_bytes {
        return Err(AppError::BadRequest(format!(
            "{field_name} size ({} bytes) exceeds limit ({max_bytes} bytes)",
            bytes.len()
        )));
    }
    Ok(())
}

/// Safely decode image bytes, checking header dimensions before allocating full pixel buffers.
pub fn decode_image_bytes(bytes: &[u8], limits: ImageLimits) -> AppResult<DynamicImage> {
    validate_raw_size(bytes, "image", limits.max_bytes)?;

    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| AppError::Image(format!("failed to sniff image format: {e}")))?;

    let (w, h) = reader
        .into_dimensions()
        .map_err(|e| AppError::Image(format!("failed to read image dimensions: {e}")))?;

    if w == 0 || h == 0 {
        return Err(AppError::Image("image has zero width or height".into()));
    }
    if w > limits.max_side || h > limits.max_side {
        return Err(AppError::BadRequest(format!(
            "image dimensions {w}x{h} exceed maximum side length of {} px",
            limits.max_side
        )));
    }

    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| AppError::Image(format!("failed to sniff image format: {e}")))?;

    reader
        .decode()
        .map_err(|e| AppError::Image(format!("failed to decode image: {e}")))
}

/// Composite images with an alpha channel over solid white `(255, 255, 255)`,
/// matching PIL `png_rgba_black_preprocess`.
pub fn png_rgba_white_bg(img: &DynamicImage) -> DynamicImage {
    if !img.color().has_alpha() {
        return img.clone();
    }
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    for (src, dst) in rgba.pixels().zip(out.pixels_mut()) {
        let a = src[3] as u32;
        let inv = 255 - a;
        let r = ((src[0] as u32 * a + 255 * inv + 127) / 255) as u8;
        let g = ((src[1] as u32 * a + 255 * inv + 127) / 255) as u8;
        let b = ((src[2] as u32 * a + 255 * inv + 127) / 255) as u8;
        *dst = Rgb([r, g, b]);
    }
    DynamicImage::ImageRgb8(out)
}

/// Convert image to 8-bit grayscale using Pillow's exact ITU-R 601-2 fixed-point formula:
/// `L = (R * 19595 + G * 38470 + B * 7471 + 0x8000) >> 16`.
pub fn to_luma_pil(img: &DynamicImage) -> GrayImage {
    match img {
        DynamicImage::ImageLuma8(g) => g.clone(),
        DynamicImage::ImageLumaA8(ga) => {
            let (w, h) = ga.dimensions();
            let mut out = GrayImage::new(w, h);
            for (src, dst) in ga.pixels().zip(out.pixels_mut()) {
                *dst = Luma([src[0]]);
            }
            out
        }
        other => {
            let rgb = other.to_rgb8();
            let (w, h) = rgb.dimensions();
            let mut out = GrayImage::new(w, h);
            for (src, dst) in rgb.pixels().zip(out.pixels_mut()) {
                let l = ((src[0] as u32 * 19595
                    + src[1] as u32 * 38470
                    + src[2] as u32 * 7471
                    + 0x8000)
                    >> 16) as u8;
                *dst = Luma([l]);
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_data_uri_supported() {
        let raw = b"hello-image";
        let b64 = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(raw)
        );
        let decoded = decode_base64_image(&b64, "image", 1024).unwrap();
        assert_eq!(decoded, raw);
    }

    #[test]
    fn form_base64_restores_unescaped_plus_spaces() {
        // Case 1: leading '+' bytes (0xfb, 0xef -> "++...") in data URI and raw form value
        let raw_leading = vec![0xfb, 0xef, 0xbe, 0xfb, 0xef];
        let b64_leading = base64::engine::general_purpose::STANDARD.encode(&raw_leading);
        assert!(b64_leading.starts_with("++"));
        let mangled_raw = b64_leading.replace('+', " ");
        assert_eq!(
            decode_form_base64_image(&mangled_raw, "image", 1024).unwrap(),
            raw_leading
        );
        let mangled_uri = format!("data:image/png;base64,{mangled_raw}\n");
        assert_eq!(
            decode_form_base64_image(&mangled_uri, "image", 1024).unwrap(),
            raw_leading
        );

        // Case 2: PNG-like bytes with interior '+' (0xfb, 0xef, 0xbe at 3-byte boundary) and accidental outer spaces
        let raw_png = vec![0x89, 0x50, 0x4e, 0xfb, 0xef, 0xbe, 0x47, 0x0d, 0x0a];
        let b64_png = base64::engine::general_purpose::STANDARD.encode(&raw_png);
        assert!(b64_png.contains('+') && !b64_png.starts_with('+'));
        let padded = format!("  data:image/png;base64, {}  ", b64_png.replace('+', " "));
        assert_eq!(
            decode_form_base64_image(&padded, "image", 1024).unwrap(),
            raw_png
        );
    }

    #[test]
    fn png_fix_blends_transparent_to_white() {
        let mut rgba = image::RgbaImage::new(2, 1);
        rgba.put_pixel(0, 0, image::Rgba([0, 0, 0, 0]));
        rgba.put_pixel(1, 0, image::Rgba([0, 0, 0, 255]));
        let out = png_rgba_white_bg(&DynamicImage::ImageRgba8(rgba)).to_rgb8();
        assert_eq!(*out.get_pixel(0, 0), Rgb([255, 255, 255]));
        assert_eq!(*out.get_pixel(1, 0), Rgb([0, 0, 0]));
    }
}
