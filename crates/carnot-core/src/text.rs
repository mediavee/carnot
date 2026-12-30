//! UTF-8 safe clipping and Markdown frontmatter parsing.

use saphyr_parser::{Event, Parser};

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
/// Skills or plugin Markdown file, each on a single line. Both are `None` when the file has no
/// closed frontmatter.
pub fn parse_frontmatter(raw: &str) -> (Option<String>, Option<String>) {
    let Some(rest) = raw.trim_start().strip_prefix("---") else {
        return (None, None);
    };
    let Some(end) = rest.find("\n---") else {
        return (None, None);
    };
    let mut name = None;
    let mut description = None;
    for entry in top_level_entries(&rest[..end]) {
        let Some((key, value)) = yaml_entry(entry).or_else(|| loose_entry(entry)) else {
            continue;
        };
        let field = match key.as_str() {
            "name" => &mut name,
            "description" => &mut description,
            _ => continue,
        };
        let line = value
            .split(|c: char| c.is_whitespace() || c.is_control())
            .filter(|word| !word.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        if !line.is_empty() {
            *field = Some(line);
        }
    }
    (name, description)
}

/// Splits a block mapping before each top-level key. Entries are parsed one by one because real
/// headers often hold a line that is not valid YAML (`argument-hint: [a] [b]`).
fn top_level_entries(block: &str) -> Vec<&str> {
    let mut entries = Vec::new();
    let mut top_indent = None;
    let (mut start, mut pos) = (0, 0);
    for line in block.split_inclusive('\n') {
        let text = line.trim_start();
        let indent = line.len() - text.len();
        if !text.is_empty() && !text.starts_with('#') {
            if top_indent.is_some_and(|top| indent <= top) {
                entries.push(&block[start..pos]);
                start = pos;
            }
            top_indent = top_indent.or(Some(indent));
        }
        pos += line.len();
    }
    entries.push(&block[start..]);
    entries
}

/// Key and value of an entry that is valid YAML and holds a scalar.
fn yaml_entry(entry: &str) -> Option<(String, String)> {
    let events = Parser::new_from_str(entry)
        .map(|event| event.map(|(event, _)| event))
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    match events.as_slice() {
        [
            Event::StreamStart,
            Event::DocumentStart(_),
            Event::MappingStart(..),
            Event::Scalar(key, ..),
            Event::Scalar(value, ..),
            Event::MappingEnd,
            Event::DocumentEnd,
            Event::StreamEnd,
        ] => Some((key.to_string(), value.to_string())),
        _ => None,
    }
}

/// Key and value of an entry that is not valid YAML, such as `description: Use when: asked`: its
/// first line, or the lines under a block marker (`>-`) whose indentation YAML refuses.
fn loose_entry(entry: &str) -> Option<(String, String)> {
    let mut lines = entry
        .lines()
        .map(str::trim)
        .skip_while(|l| l.is_empty() || l.starts_with('#'));
    let (key, value) = lines.next()?.split_once(':')?;
    let value = value.trim();
    if let Some(marker) = value.strip_prefix(['|', '>'])
        && marker.chars().all(|c| matches!(c, '+' | '-' | '0'..='9'))
    {
        return Some((key.to_string(), lines.collect::<Vec<_>>().join(" ")));
    }
    let unquoted = ['"', '\'']
        .into_iter()
        .find_map(|q| {
            value
                .strip_prefix(q)
                .map(|v| v.strip_suffix(q).unwrap_or(v))
        })
        .unwrap_or(value);
    Some((key.to_string(), unquoted.to_string()))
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

    #[test]
    fn frontmatter_decodes_yaml_scalars_into_one_line() {
        for (value, expected) in [
            (
                ">-\n  Fold these\n  lines.\n\n  Next.",
                "Fold these lines. Next.",
            ),
            (">\n    Clip: it's\n    fine.", "Clip: it's fine."),
            ("|\n  One\n    two\n  three", "One two three"),
            ("|2-\n   Indented.", "Indented."),
            ("> # comment\n  Text", "Text"),
            ("Plain over\n  two lines", "Plain over two lines"),
            ("\n  On the next line", "On the next line"),
            (
                r#""Say \"hi\" \u00e9\n- [x] fake""#,
                "Say \"hi\" é - [x] fake",
            ),
            (r#""Red \e[31mtext""#, "Red [31mtext"),
            ("\"Double\n  folded\"", "Double folded"),
            ("'It''s here'", "It's here"),
            ("'\"quoted\"'", "\"quoted\""),
            ("Use for 'foo' or 'bar'", "Use for 'foo' or 'bar'"),
            ("C# at https://x.y/#z", "C# at https://x.y/#z"),
            ("Text # comment", "Text"),
            ("1.10", "1.10"),
        ] {
            let raw = format!("---\nname: x\ndescription: {value}\nlicense: MIT\n---\nBody\n");
            for raw in [raw.replace('\n', "\r\n"), raw] {
                let (name, desc) = parse_frontmatter(&raw);
                assert_eq!(name.as_deref(), Some("x"), "{raw:?}");
                assert_eq!(desc.as_deref(), Some(expected), "{raw:?}");
            }
        }
    }

    #[test]
    fn frontmatter_reads_top_level_keys_only() {
        let (name, desc) = parse_frontmatter(
            "---\n# comment\n\"name\": top\nmetadata:\n  name: nested\n  description: nested\n\
             hooks:\n- name: item\nnotes: |\n  description: text\n---\n",
        );
        assert_eq!(name.as_deref(), Some("top"));
        assert_eq!(desc, None);
        assert_eq!(
            parse_frontmatter("---\n  name: x\n  description: >-\n    Folded\n    text\n---\n"),
            (Some("x".into()), Some("Folded text".into())),
            "an indented mapping is still top level"
        );
    }

    #[test]
    fn frontmatter_keeps_loose_headers() {
        for (value, expected) in [
            ("Use when: the user asks", "Use when: the user asks"),
            ("[beta] Audit: it", "[beta] Audit: it"),
            ("`cmd` runner", "`cmd` runner"),
            ("@team helper", "@team helper"),
            ("\"Unclosed", "Unclosed"),
            ("'It's fine'", "It's fine"),
            ("Use when: 'foo'", "Use when: 'foo'"),
            (">-\n\tTabbed\n\ttext", "Tabbed text"),
        ] {
            let raw = format!("---\nargument-hint: [a] [b]\ndescription: {value}\nname: x\n---\n");
            let (name, desc) = parse_frontmatter(&raw);
            assert_eq!(name.as_deref(), Some("x"), "{raw:?}");
            assert_eq!(desc.as_deref(), Some(expected), "{raw:?}");
        }
    }
}
