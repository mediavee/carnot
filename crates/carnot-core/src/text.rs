//! UTF-8 safe clipping and Markdown frontmatter parsing.

/// Longest prefix of `s` that fits in `max_bytes` without splitting a character.
pub fn clip_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Longest suffix of `s` that fits in `max_bytes` without splitting a character.
pub fn clip_utf8_tail(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

/// `name` and `description` read from the YAML frontmatter (`--- ... ---`) that opens an Agent
/// Skills or plugin Markdown file. Both are `None` when the file has no closed frontmatter.
pub fn parse_frontmatter(raw: &str) -> (Option<String>, Option<String>) {
    let Some(rest) = raw.trim_start().strip_prefix("---") else {
        return (None, None);
    };
    let Some(end) = rest.find("\n---") else {
        return (None, None);
    };
    let field = |line: &str, key: &str| {
        let value = line.strip_prefix(key)?.strip_prefix(':')?;
        let clean = value.trim().trim_matches('"').trim_matches('\'').trim();
        (!clean.is_empty()).then(|| clean.to_string())
    };
    let mut name = None;
    let mut description = None;
    for line in rest[..end].lines() {
        let line = line.trim();
        if let Some(v) = field(line, "name") {
            name = Some(v);
        } else if let Some(v) = field(line, "description") {
            description = Some(v);
        }
    }
    (name, description)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping_never_splits_a_character() {
        let s = "aé€😀z";
        for max in 0..=s.len() + 1 {
            let head = clip_utf8(s, max);
            let tail = clip_utf8_tail(s, max);
            assert!(head.len() <= max && s.starts_with(head), "head at {max}");
            assert!(tail.len() <= max && s.ends_with(tail), "tail at {max}");
        }
        assert_eq!(clip_utf8("aé", 2), "a", "a split `é` is dropped");
        assert_eq!(clip_utf8_tail("éz", 2), "z", "a split `é` is dropped");
        assert_eq!(clip_utf8(s, 64), s);
    }

    #[test]
    fn frontmatter_yields_quoted_and_crlf_fields() {
        let (name, desc) = parse_frontmatter(
            "---\r\nname: \"perf-audit\"\r\ndescription: 'Profile it.'\r\n---\r\n",
        );
        assert_eq!(name.as_deref(), Some("perf-audit"));
        assert_eq!(desc.as_deref(), Some("Profile it."));
        assert_eq!(parse_frontmatter("# Title\nname: x\n"), (None, None));
        assert_eq!(
            parse_frontmatter("---\nname: x\n"),
            (None, None),
            "unclosed"
        );
        assert_eq!(
            parse_frontmatter("---\nnamespace: x\nname:\n---\n"),
            (None, None),
            "a longer key or an empty value is not a name"
        );
    }
}
