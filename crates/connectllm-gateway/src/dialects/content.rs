//! Content parts shared by the dialects: base64 and `data:` URL decoding, media kinds, and the
//! OpenAI Chat and Responses content parts, which both OpenAI dialects use for messages and
//! tool output.
//!
//! Every parser here rejects what it does not understand instead of dropping it, so a request
//! the gateway cannot translate fails with a 400 rather than reaching the model with part of
//! its input missing.

use base64::{Engine as _, engine::general_purpose::STANDARD};
use bytes::Bytes;
use connectllm_core::{
    CacheControl, Citation, ContentBlock, MediaKind, MediaSource, ToolResultContent,
};
use serde_json::Value;

/// Standard base64, rejecting anything else (including embedded whitespace) instead of
/// decoding it to empty or partial media.
pub(super) fn decode_base64(data: &str, what: &str) -> Result<Bytes, String> {
    STANDARD
        .decode(data)
        .map(Bytes::from)
        .map_err(|err| format!("{what}: invalid base64 data ({err})"))
}

/// The media kind a MIME type implies; anything that is not an image, audio or video is a
/// document.
pub(super) fn media_kind(mime: &str) -> MediaKind {
    match mime.split('/').next() {
        Some("image") => MediaKind::Image,
        Some("audio") => MediaKind::Audio,
        Some("video") => MediaKind::Video,
        _ => MediaKind::Document,
    }
}

/// A base64 `data:` URL as inline bytes, or any other URL as a URL source. `mime` is the MIME
/// type to record when the URL does not carry one.
pub(super) fn url_source(url: &str, mime: Option<&str>, what: &str) -> Result<MediaSource, String> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Ok(MediaSource::Url {
            url: url.to_string(),
            mime_type: mime.map(str::to_string),
        });
    };
    let (meta, data) = rest
        .split_once(',')
        .ok_or_else(|| format!("{what}: malformed data URL"))?;
    let meta = meta
        .strip_suffix(";base64")
        .ok_or_else(|| format!("{what}: only base64 data URLs are supported"))?;
    let mime_type = meta
        .split(';')
        .next()
        .filter(|m| !m.is_empty())
        .or(mime)
        .unwrap_or("application/octet-stream");
    Ok(MediaSource::Bytes {
        mime_type: mime_type.to_string(),
        data: decode_base64(data, what)?,
    })
}

/// The MIME type of a media source, when it has one.
fn source_mime(source: &MediaSource) -> Option<&str> {
    match source {
        MediaSource::Bytes { mime_type, .. } => Some(mime_type),
        MediaSource::Url { mime_type, .. } | MediaSource::ProviderFileRef { mime_type, .. } => {
            mime_type.as_deref()
        }
        _ => None,
    }
}

/// `field` of `part` as a string, or an error naming the part type.
pub(super) fn required_str<'a>(
    part: &'a Value,
    field: &str,
    what: &str,
) -> Result<&'a str, String> {
    part.get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{what} is missing the string `{field}`"))
}

/// True when every key of `obj` is in `allowed`: the object has nothing the IR would lose.
pub(super) fn only_keys(obj: &Value, allowed: &[&str]) -> bool {
    obj.as_object()
        .is_some_and(|map| map.keys().all(|k| allowed.contains(&k.as_str())))
}

/// A string array field as owned strings; `None` when absent, an error when it is not an array
/// of strings.
pub(super) fn string_list(val: Option<&Value>, what: &str) -> Result<Vec<String>, String> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| format!("{what} must be an array of strings"))
            })
            .collect(),
        Some(_) => Err(format!("{what} must be an array of strings")),
    }
}

fn media(kind: MediaKind, source: MediaSource, detail: Option<&Value>) -> ContentBlock {
    ContentBlock::Media {
        extra: Default::default(),
        kind,
        source,
        detail: detail.and_then(Value::as_str).map(str::to_string),
        cache_control: None,
    }
}

/// An OpenAI file reference (`file_id`) as a provider file source.
fn openai_file(file_id: &str) -> MediaSource {
    MediaSource::ProviderFileRef {
        provider: "openai".into(),
        file_id: file_id.to_string(),
        mime_type: None,
    }
}

/// A file part (`input_file`, or Chat's `file` object) from `file_data` (a base64 `data:` URL
/// or bare base64), `file_id` or `file_url`.
fn file_part(file: &Value, what: &str) -> Result<ContentBlock, String> {
    let source = if let Some(data) = file.get("file_data").and_then(Value::as_str) {
        if data.starts_with("data:") {
            url_source(data, None, what)?
        } else {
            MediaSource::Bytes {
                mime_type: "application/pdf".into(),
                data: decode_base64(data, what)?,
            }
        }
    } else if let Some(id) = file.get("file_id").and_then(Value::as_str) {
        openai_file(id)
    } else if let Some(url) = file.get("file_url").and_then(Value::as_str) {
        url_source(url, None, what)?
    } else {
        return Err(format!(
            "{what} needs one of `file_data`, `file_id` or `file_url`"
        ));
    };
    let kind = source_mime(&source).map_or(MediaKind::Document, media_kind);
    Ok(media(kind, source, file.get("detail")))
}

/// One OpenAI Chat or Responses content part as an IR block. Text, refusal, image, audio and
/// file parts are understood; any other part type is an error.
pub(super) fn openai_part(part: &Value) -> Result<ContentBlock, String> {
    let ty = part.get("type").and_then(Value::as_str).unwrap_or_default();
    let mut block = match ty {
        "text" | "input_text" => ContentBlock::text(required_str(part, "text", ty)?),
        "output_text" => {
            // The annotations a Responses upstream returned go back to it as they were.
            let mut block = ContentBlock::text(required_str(part, "text", ty)?);
            if let (ContentBlock::Text { citations, .. }, Some(annotations)) =
                (&mut block, part.get("annotations"))
            {
                *citations = Citation::list_from_wire("open_responses", annotations);
            }
            block
        }
        "refusal" => ContentBlock::text(required_str(part, "refusal", ty)?),
        "image_url" => {
            let image = part
                .get("image_url")
                .ok_or("image_url part is missing `image_url`")?;
            let (url, detail) = match image {
                Value::String(url) => (url.as_str(), None),
                obj => (required_str(obj, "url", "image_url")?, obj.get("detail")),
            };
            media(MediaKind::Image, url_source(url, None, ty)?, detail)
        }
        "input_image" => {
            let source = match (
                part.get("image_url").and_then(Value::as_str),
                part.get("file_id").and_then(Value::as_str),
            ) {
                (Some(url), _) => url_source(url, None, ty)?,
                (None, Some(id)) => openai_file(id),
                (None, None) => {
                    return Err("input_image needs `image_url` or `file_id`".into());
                }
            };
            media(MediaKind::Image, source, part.get("detail"))
        }
        "input_audio" => {
            let audio = part.get("input_audio").unwrap_or(part);
            let format = required_str(audio, "format", ty)?;
            let data = required_str(audio, "data", ty)?;
            let mime_type = match format {
                "mp3" => "audio/mpeg".to_string(),
                other => format!("audio/{other}"),
            };
            media(
                MediaKind::Audio,
                MediaSource::Bytes {
                    mime_type,
                    data: decode_base64(data, ty)?,
                },
                None,
            )
        }
        "file" => file_part(part.get("file").ok_or("file part is missing `file`")?, ty)?,
        "input_file" => file_part(part, ty)?,
        "" => return Err("content part is missing its `type`".into()),
        other => return Err(format!("unsupported content part type `{other}`")),
    };
    // Responses explicit cache breakpoints. The IR has no 30m/12h TTL, so the breakpoint keeps
    // the provider's default lifetime.
    if part
        .get("prompt_cache_breakpoint")
        .is_some_and(Value::is_object)
        && let ContentBlock::Text { cache_control, .. } | ContentBlock::Media { cache_control, .. } =
            &mut block
    {
        *cache_control = Some(CacheControl::default());
    }
    Ok(block)
}

/// OpenAI message `content`: a string, an array of parts, or absent.
pub(super) fn openai_content(val: Option<&Value>) -> Result<Vec<ContentBlock>, String> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![ContentBlock::text(s.clone())]),
        Some(Value::Array(parts)) => parts.iter().map(openai_part).collect(),
        Some(_) => Err("message content must be a string or an array of parts".into()),
    }
}

/// An IR block as tool-result content, for blocks a tool result can hold.
pub(super) fn tool_result_content(block: ContentBlock) -> Result<ToolResultContent, String> {
    match block {
        ContentBlock::Text { text, .. } => Ok(ToolResultContent::Text { text }),
        ContentBlock::Media { kind, source, .. } => Ok(ToolResultContent::Media {
            extra: Default::default(),
            kind,
            source,
        }),
        _ => Err("tool output can hold only text and media parts".into()),
    }
}

/// OpenAI tool output (Chat `role: "tool"` content, Responses `function_call_output.output`): a
/// string, or an array of text, image and file parts. An absent output is an empty result.
pub(super) fn openai_tool_output(val: Option<&Value>) -> Result<Vec<ToolResultContent>, String> {
    match val {
        None | Some(Value::Null) => Ok(vec![ToolResultContent::Text {
            text: String::new(),
        }]),
        Some(Value::String(s)) => Ok(vec![ToolResultContent::Text { text: s.clone() }]),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|p| openai_part(p).and_then(tool_result_content))
            .collect(),
        Some(_) => Err("tool output must be a string or an array of parts".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn data_urls_decode_and_reject_bad_base64() {
        let ok = url_source("data:image/png;base64,iVBORw0KGgo=", None, "t").unwrap();
        assert!(
            matches!(ok, MediaSource::Bytes { ref mime_type, ref data } if mime_type == "image/png" && data.len() == 8)
        );
        assert!(url_source("data:image/png;base64,!!!", None, "t").is_err());
        assert!(url_source("data:text/plain,hello", None, "t").is_err());
        assert!(matches!(
            url_source("https://x/y.png", Some("image/png"), "t").unwrap(),
            MediaSource::Url {
                mime_type: Some(_),
                ..
            }
        ));
    }

    #[test]
    fn unknown_parts_are_errors_not_empty_text() {
        assert!(openai_part(&json!({"type":"input_video","url":"x"})).is_err());
        assert!(openai_tool_output(Some(&json!([{"type":"mystery"}]))).is_err());
        assert!(openai_tool_output(Some(&json!(42))).is_err());
    }
}
