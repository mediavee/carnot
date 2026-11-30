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
    if long_edge <= MAX_IMAGE_EDGE {
        return None;
    }
    let scale = f64::from(MAX_IMAGE_EDGE) / f64::from(long_edge);
    let w = ((f64::from(width) * scale).round() as u32).max(1);
    let h = ((f64::from(height) * scale).round() as u32).max(1);
    let resized = image::load_from_memory_with_format(&bytes, format)
        .ok()?
        .resize_exact(w, h, FilterType::CatmullRom);

    let mut out = Vec::new();
    let as_jpeg = match format {
        ImageFormat::Jpeg => true,
        ImageFormat::Png => false,
        _ => !resized.color().has_alpha(),
    };
    let mime = if as_jpeg {
        resized
            .to_rgb8()
            .write_with_encoder(JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY))
            .ok()?;
        "image/jpeg"
    } else {
        resized
            .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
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
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "tu_1".into(),
                content: vec![ToolResultBlock::Image {
                    media_type: "image/png".into(),
                    data_base64: png(390, 3200),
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
        let (w, h) = dimensions(data_base64);
        assert_eq!(h, MAX_IMAGE_EDGE, "long edge capped");
        assert!(w < 390, "aspect ratio kept, got {w}x{h}");
    }

    #[test]
    fn image_within_the_limit_is_untouched() {
        let original = png(1200, 800);
        let mut message = Message {
            role: Role::User,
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
}
