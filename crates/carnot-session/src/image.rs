//! Downscales images entering the session so no provider refuses them on replay.

use std::io::Cursor;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use carnot_core::{ContentBlock, Message, ToolResultBlock};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{ImageFormat, ImageReader};

/// Longest edge kept: Anthropic scales anything larger down to it anyway, and refuses an edge
/// over 2000 px once a request carries more than 20 images, which a long session soon does.
pub(crate) const MAX_IMAGE_EDGE: u32 = 1568;
const JPEG_QUALITY: u8 = 85;
/// Opaque PNGs larger than this are re-encoded as JPEG when smaller, avoiding multi-megabyte
/// screenshots bloating session JSONLs and requests.
const MAX_OPAQUE_PNG_BYTES: usize = 512 * 1024;

/// Fits every image of `message` within [`MAX_IMAGE_EDGE`], in place.
///
/// An image that cannot be decoded is left as it is: the provider's error says more than a guess.
pub(crate) fn fit_message_images(message: &mut Message) {
    for block in &mut message.content {
        match block {
            ContentBlock::Image {
                media_type,
                data_base64,
            } => fit_in_place(media_type, data_base64),
            ContentBlock::ToolResult { content, .. } => {
                for inner in content {
                    if let ToolResultBlock::Image {
                        media_type,
                        data_base64,
                    } = inner
                    {
                        fit_in_place(media_type, data_base64);
                    }
                }
            }
            _ => {}
        }
    }
}

fn fit_in_place(media_type: &mut String, data_base64: &mut String) {
    if let Some((mime, data)) = fit(data_base64) {
        mime.clone_into(media_type);
        *data_base64 = data;
    }
}

/// Returns the downscaled image, or `None` when it already fits or cannot be decoded.
fn fit(data_base64: &str) -> Option<(&'static str, String)> {
    let bytes = STANDARD.decode(data_base64.trim()).ok()?;
    let reader = ImageReader::new(Cursor::new(&bytes))
        .with_guessed_format()
        .ok()?;
    let format = reader.format()?;
    let (width, height) = reader.into_dimensions().ok()?;
    let long_edge = width.max(height);
    let needs_resize = long_edge > MAX_IMAGE_EDGE;
    let large_png = format == ImageFormat::Png && bytes.len() > MAX_OPAQUE_PNG_BYTES;
    if !needs_resize && !large_png {
        return None;
    }
    let decoded = image::load_from_memory_with_format(&bytes, format).ok()?;
    let img = if needs_resize {
        let scale = f64::from(MAX_IMAGE_EDGE) / f64::from(long_edge);
        let w = ((f64::from(width) * scale).round() as u32).max(1);
        let h = ((f64::from(height) * scale).round() as u32).max(1);
        decoded.resize_exact(w, h, FilterType::CatmullRom)
    } else {
        decoded
    };

    let is_opaque = !img.color().has_alpha() || img.to_rgba8().pixels().all(|p| p[3] == u8::MAX);
    let as_jpeg = match format {
        ImageFormat::Jpeg => true,
        ImageFormat::Png => large_png && is_opaque,
        _ => is_opaque,
    };
    if !needs_resize && !as_jpeg {
        return None;
    }

    let mut out = Vec::new();
    let mime = if as_jpeg {
        img.to_rgb8()
            .write_with_encoder(JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY))
            .ok()?;
        if !needs_resize && out.len() >= bytes.len() {
            return None;
        }
        "image/jpeg"
    } else {
        img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .ok()?;
        "image/png"
    };
    Some((mime, STANDARD.encode(out)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use carnot_core::Role;
    use image::{DynamicImage, RgbaImage};

    fn png(width: u32, height: u32) -> String {
        let mut out = Vec::new();
        DynamicImage::ImageRgba8(RgbaImage::new(width, height))
            .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .expect("encode png");
        STANDARD.encode(out)
    }

    fn dimensions(data_base64: &str) -> (u32, u32) {
        let bytes = STANDARD.decode(data_base64).expect("base64");
        ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .expect("format")
            .into_dimensions()
            .expect("dimensions")
    }

    #[test]
    fn oversized_tool_result_image_is_scaled_to_the_edge_limit() {
        let mut message = Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "tu_1".into(),
                content: vec![ToolResultBlock::Image {
                    media_type: "image/png".into(),
                    data_base64: png(4, MAX_IMAGE_EDGE * 2),
                }],
                is_error: false,
            }],
        };
        fit_message_images(&mut message);
        let ContentBlock::ToolResult { content, .. } = &message.content[0] else {
            unreachable!("tool result kept");
        };
        let ToolResultBlock::Image {
            media_type,
            data_base64,
        } = &content[0]
        else {
            unreachable!("image kept");
        };
        assert_eq!(media_type, "image/png", "a PNG stays a PNG");
        assert_eq!(dimensions(data_base64), (2, MAX_IMAGE_EDGE));
    }

    #[test]
    fn image_within_the_limit_is_untouched() {
        let original = png(64, 48);
        let mut message = Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::Image {
                media_type: "image/png".into(),
                data_base64: original.clone(),
            }],
        };
        fit_message_images(&mut message);
        assert_eq!(
            message.content[0],
            ContentBlock::Image {
                media_type: "image/png".into(),
                data_base64: original,
            },
            "a fitting image keeps its bytes"
        );
    }

    fn noisy_png(width: u32, height: u32, alpha: u8) -> String {
        let mut img = RgbaImage::new(width, height);
        let mut state: u32 = 0x1234_5678;
        for px in img.pixels_mut() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let r = (state >> 24) as u8;
            let g = (state >> 16) as u8;
            let b = (state >> 8) as u8;
            *px = image::Rgba([r, g, b, alpha]);
        }
        let mut out = Vec::new();
        DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .expect("encode png");
        assert!(
            out.len() > MAX_OPAQUE_PNG_BYTES,
            "fixture must exceed opaque PNG cap"
        );
        STANDARD.encode(out)
    }

    #[test]
    fn large_opaque_png_is_compressed_to_jpeg() {
        let original = noisy_png(600, 400, u8::MAX);
        let mut message = Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "t1".into(),
                content: vec![ToolResultBlock::Image {
                    media_type: "image/png".into(),
                    data_base64: original.clone(),
                }],
                is_error: false,
            }],
        };
        fit_message_images(&mut message);
        let ContentBlock::ToolResult { content, .. } = &message.content[0] else {
            panic!("expected tool result");
        };
        let ToolResultBlock::Image {
            media_type,
            data_base64,
        } = &content[0]
        else {
            panic!("expected image");
        };
        assert_eq!(media_type, "image/jpeg");
        assert!(data_base64.len() < original.len());
    }

    #[test]
    fn large_transparent_png_stays_png() {
        let original = noisy_png(600, 400, 128);
        let mut message = Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::Image {
                media_type: "image/png".into(),
                data_base64: original.clone(),
            }],
        };
        fit_message_images(&mut message);
        assert_eq!(
            message.content[0],
            ContentBlock::Image {
                media_type: "image/png".into(),
                data_base64: original,
            }
        );
    }
}
