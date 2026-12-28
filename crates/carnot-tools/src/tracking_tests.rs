//! `ReadTracker`-backed behaviour across `Read`, `Edit`, `Write`, `Grep` and `Bash`.

use crate::ToolRegistry;
use carnot_cas::CasStore;
use carnot_core::{CarnotConfig, ToolOutput};
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

fn workspace(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("carnot-{tag}-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).expect("mkdir");
    fs::canonicalize(&dir).expect("canon")
}

fn registry(dir: &Path, deny: &[&str]) -> ToolRegistry {
    let mut cfg = CarnotConfig::new(dir.to_path_buf());
    cfg.modules.sandbox = false;
    cfg.deny_workspace_paths = deny.iter().map(|s| (*s).to_string()).collect();
    let cas = Arc::new(CasStore::open(dir).expect("cas"));
    ToolRegistry::with_canonical_lid_tools(&cfg, cas)
}

fn source(n: usize) -> String {
    (1..=n).fold(String::new(), |mut acc, i| {
        let _ = writeln!(acc, "pub fn item_{i}() -> usize {{ {i} }}");
        acc
    })
}

async fn call(reg: &ToolRegistry, tool: &str, input: Value) -> ToolOutput {
    reg.get(tool)
        .expect("tool")
        .execute(input, CancellationToken::new())
        .await
        .expect("execute")
}

async fn line_edit(reg: &ToolRegistry, file: &str, line: usize, text: &str) -> ToolOutput {
    call(
        reg,
        "Edit",
        json!({"file_path": file, "start_line": line, "end_line": line, "new_string": text}),
    )
    .await
}

#[tokio::test]
async fn read_returns_whole_files_up_to_800_lines_and_outlines_longer_ones() {
    let dir = workspace("read-800");
    fs::write(dir.join("short.rs"), source(800)).expect("write");
    fs::write(dir.join("long.rs"), source(801)).expect("write");
    let reg = registry(&dir, &[]);

    let short = call(&reg, "Read", json!({"file_path": "short.rs"})).await;
    assert_eq!(short.details["mode"], "full");
    assert_eq!(short.details["lines"], json!([1, 800]));
    let long = call(&reg, "Read", json!({"file_path": "long.rs"})).await;
    assert_eq!(long.details["mode"], "outline", "{}", long.text_only());
    let explicit = call(
        &reg,
        "Read",
        json!({"file_path": "long.rs", "offset": 1, "limit": 2000}),
    )
    .await;
    assert_eq!(explicit.details["lines"], json!([1, 801]));
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn read_stubs_viewed_subranges_once_then_returns_full_text_and_fresh_bypasses() {
    let dir = workspace("read-stub");
    fs::write(dir.join("a.rs"), source(50)).expect("write");
    let reg = registry(&dir, &[]);
    let sub = json!({"file_path": "a.rs", "offset": 10, "limit": 5});

    assert_eq!(
        call(&reg, "Read", json!({"file_path": "a.rs"}))
            .await
            .details["mode"],
        "full"
    );
    let first = call(&reg, "Read", sub.clone()).await;
    assert_eq!(first.details["mode"], "stub", "{}", first.text_only());
    assert!(first.text_only().contains("lines 10-14"));
    let second = call(&reg, "Read", sub.clone()).await;
    assert_eq!(
        second.details["mode"], "full",
        "second identical call escapes the stub"
    );
    assert!(second.text_only().contains("10\tpub fn item_10()"));
    let mut fresh = sub.clone();
    fresh["fresh"] = json!(true);
    let third = call(&reg, "Read", sub).await;
    assert_eq!(third.details["mode"], "stub");
    assert_eq!(call(&reg, "Read", fresh).await.details["mode"], "full");
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn edit_and_write_report_post_hash_and_failed_edits_seed_the_shown_window() {
    let dir = workspace("edit-seed");
    fs::write(dir.join("a.rs"), source(30)).expect("write");
    let reg = registry(&dir, &[]);

    let written = call(
        &reg,
        "Write",
        json!({"file_path": "new.rs", "content": "fn x() {}\n"}),
    )
    .await;
    assert_eq!(
        written.details["post_hash"],
        blake3::hash(b"fn x() {}\n").to_hex().as_str()
    );

    // Never read: the miss diagnostic shows the closest region and seeds it.
    let miss = call(
        &reg,
        "Edit",
        json!({"file_path": "a.rs", "old_string": "pub fn item_12() -> usize { 99 }", "new_string": "x"}),
    )
    .await;
    assert!(miss.is_error);
    assert!(
        miss.text_only().contains("12\tpub fn item_12()"),
        "{}",
        miss.text_only()
    );
    let retry = line_edit(&reg, "a.rs", 12, "pub fn item_12() -> usize { 120 }").await;
    assert!(!retry.is_error, "retry without Read: {}", retry.text_only());
    let after = fs::read(dir.join("a.rs")).expect("read");
    assert_eq!(
        retry.details["post_hash"],
        blake3::hash(&after).to_hex().as_str()
    );

    // Stale line range: an external change to a viewed line makes it unrelocatable; the
    // rejection shows the current window, which is seeded so the retry needs no Read.
    let text = String::from_utf8(after).expect("utf8");
    fs::write(
        dir.join("a.rs"),
        text.replace("item_14() -> usize { 14 }", "item_14() -> usize { 1400 }"),
    )
    .expect("external edit");
    let stale = line_edit(&reg, "a.rs", 14, "x").await;
    assert!(stale.is_error, "{}", stale.text_only());
    assert!(
        stale.text_only().contains("Current lines around"),
        "{}",
        stale.text_only()
    );
    let retry = line_edit(&reg, "a.rs", 14, "pub fn item_14() -> usize { 140 }").await;
    assert!(!retry.is_error, "{}", retry.text_only());
    assert!(
        fs::read_to_string(dir.join("a.rs"))
            .expect("read")
            .contains("item_14() -> usize { 140 }")
    );
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn grep_ranks_by_trajectory_groups_by_file_adds_context_and_seeds_views() {
    let dir = workspace("grep-rank");
    for sub in ["src", "tests", "docs"] {
        fs::create_dir_all(dir.join(sub)).expect("mkdir");
    }
    fs::write(dir.join("docs/guide.md"), "call needle here\n").expect("w");
    fs::write(dir.join("tests/use.rs"), "needle();\n").expect("w");
    fs::write(
        dir.join("src/def.rs"),
        "// intro\nfn needle() {}\n// outro\n",
    )
    .expect("w");
    fs::write(dir.join("src/read.rs"), "let a = needle();\n").expect("w");
    fs::write(dir.join("src/zedit.rs"), "let b = 1;\nlet c = needle();\n").expect("w");
    let reg = registry(&dir, &[]);
    assert!(
        !call(&reg, "Read", json!({"file_path": "src/read.rs"}))
            .await
            .is_error
    );
    let edited = call(
        &reg,
        "Edit",
        json!({"file_path": "src/zedit.rs", "old_string": "let b = 1;", "new_string": "let b = 2;"}),
    )
    .await;
    assert!(!edited.is_error);

    let out = call(
        &reg,
        "Grep",
        json!({"pattern": "needle", "limit": 3, "context": 1}),
    )
    .await;
    let txt = out.text_only();
    let pos = |needle: &str| txt.find(needle).unwrap_or(usize::MAX);
    assert!(pos("src/zedit.rs:") < pos("src/read.rs:"), "{txt}");
    assert!(pos("src/read.rs:") < pos("src/def.rs:"), "{txt}");
    assert!(
        !txt.contains("tests/use.rs") && !txt.contains("docs/guide.md"),
        "{txt}"
    );
    assert!(
        txt.contains("src/def.rs:\n  L1- // intro\n  L2: fn needle() {}\n  L3- // outro"),
        "{txt}"
    );
    assert_eq!(out.details["matches"], 3);
    assert_eq!(out.details["truncated"], true);

    // Shown lines (match + context) are in view: a line-range Edit works without a Read.
    let retry = line_edit(&reg, "src/def.rs", 3, "// changed outro").await;
    assert!(!retry.is_error, "{}", retry.text_only());

    let all = call(&reg, "Grep", json!({"pattern": "needle", "limit": 10})).await;
    let txt = all.text_only();
    assert!(
        pos_of(&txt, "src/def.rs:") < pos_of(&txt, "tests/use.rs:"),
        "{txt}"
    );
    assert!(pos_of(&txt, "tests/use.rs:") < usize::MAX, "{txt}");
    let _ = fs::remove_dir_all(&dir);
}

fn pos_of(haystack: &str, needle: &str) -> usize {
    haystack.find(needle).unwrap_or(usize::MAX)
}

#[cfg(unix)]
#[tokio::test]
async fn failing_bash_prefetches_confined_error_sites_and_seeds_them() {
    let dir = workspace("bash-diag");
    fs::create_dir_all(dir.join("src")).expect("mkdir");
    fs::write(dir.join("src/broken.rs"), source(30)).expect("w");
    fs::write(dir.join("secrets.yml"), "a: 1\nb: 2\nsecret: hunter2\n").expect("w");
    let outside = workspace("bash-diag-outside");
    fs::write(outside.join("leak.rs"), "OUTSIDE_SECRET\nline2\n").expect("w");
    std::os::unix::fs::symlink(outside.join("leak.rs"), dir.join("src/link.rs")).expect("symlink");
    let reg = registry(&dir, &["secrets.yml"]);

    let cmd = "printf 'src/link.rs:2: error: leak\\nsecrets.yml:3: error: env\\nerror[E0308]: mismatched types\\n --> src/broken.rs:12:5\\n'; exit 1";
    let out = call(&reg, "Bash", json!({"command": cmd})).await;
    let txt = out.text_only();
    assert!(out.is_error);
    assert!(
        txt.contains("[carnot:diagnostic-context]\nsrc/broken.rs:12\n6\tpub fn item_6()"),
        "{txt}"
    );
    assert!(
        txt.contains("18\tpub fn item_18()") && !txt.contains("19\tpub fn item_19()"),
        "{txt}"
    );
    assert!(
        !txt.contains("hunter2") && !txt.contains("OUTSIDE_SECRET"),
        "{txt}"
    );
    assert_eq!(out.details["diagnostic_context"], true);

    let fixed = line_edit(&reg, "src/broken.rs", 12, "pub fn item_12() -> usize { 0 }").await;
    assert!(!fixed.is_error, "edit without Read: {}", fixed.text_only());

    // Sites already in view are not shown again.
    assert!(
        !call(&reg, "Read", json!({"file_path": "src/broken.rs"}))
            .await
            .is_error
    );
    let again = call(&reg, "Bash", json!({"command": cmd})).await;
    assert!(
        !again.text_only().contains("[carnot:diagnostic-context]"),
        "{}",
        again.text_only()
    );
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&outside);
}

#[cfg(unix)]
#[tokio::test]
async fn bash_reruns_report_failure_delta_against_the_previous_run() {
    let dir = workspace("bash-delta");
    let reg = registry(&dir, &[]);
    let errors = dir.join("errors.txt");
    let cmd = "cat errors.txt; test ! -s errors.txt";

    fs::write(&errors, "error[E0001]: alpha\nerror[E0002]: beta\n").expect("w");
    let first = call(&reg, "Bash", json!({"command": cmd})).await;
    assert!(first.is_error);
    assert!(
        !first.text_only().contains("[carnot:delta"),
        "{}",
        first.text_only()
    );

    fs::write(&errors, "error[E0002]: beta\nerror[E0003]: gamma\n").expect("w");
    let second = call(&reg, "Bash", json!({"command": format!("  {cmd}")})).await;
    assert!(
        second
            .text_only()
            .starts_with("[carnot:delta fixed 1 · new 1 · still 1]"),
        "{}",
        second.text_only()
    );

    fs::write(&errors, "").expect("w");
    let third = call(&reg, "Bash", json!({"command": cmd})).await;
    assert!(!third.is_error);
    assert!(
        third
            .text_only()
            .starts_with("[carnot:delta all 2 previous failures fixed]"),
        "{}",
        third.text_only()
    );
    let fourth = call(&reg, "Bash", json!({"command": cmd})).await;
    assert!(!fourth.text_only().contains("[carnot:delta"));
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn grep_seeds_edit_without_unlocking_blind_write() {
    let dir = workspace("grep-write-guard");
    fs::write(
        dir.join("app.rs"),
        "fn alpha() -> i32 { 1 }\nfn beta() -> i32 { 2 }\n",
    )
    .expect("w");
    let reg = registry(&dir, &[]);

    let found = call(&reg, "Grep", json!({"pattern": "alpha"})).await;
    assert!(!found.is_error, "{}", found.text_only());

    // Blind whole-file Write must still be refused after a partial Grep match.
    let write = call(
        &reg,
        "Write",
        json!({"file_path": "app.rs", "content": "wiped\n"}),
    )
    .await;
    assert!(write.is_error, "Grep must not unlock blind Write");
    assert_eq!(write.details["write_blocked"], "unread");

    // Targeted Edit on the matched line succeeds without a redundant Read.
    let edit = call(
        &reg,
        "Edit",
        json!({
            "file_path": "app.rs",
            "start_line": 1,
            "end_line": 1,
            "new_string": "fn alpha() -> i32 { 10 }"
        }),
    )
    .await;
    assert!(!edit.is_error, "{}", edit.text_only());
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn fresh_read_bypasses_auto_outline_on_large_source_file() {
    let dir = workspace("read-fresh-large");
    fs::write(dir.join("big.rs"), source(850)).expect("write");
    let reg = registry(&dir, &[]);

    let bare = call(&reg, "Read", json!({"file_path": "big.rs"})).await;
    assert_eq!(bare.details["mode"], "outline", "{}", bare.text_only());

    let fresh = call(&reg, "Read", json!({"file_path": "big.rs", "fresh": true})).await;
    assert_eq!(fresh.details["mode"], "full", "{}", fresh.text_only());
    assert!(
        fresh.text_only().contains("1\tpub fn item_1()"),
        "{}",
        fresh.text_only()
    );
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn bash_delta_keys_by_cwd_skips_markers_and_handles_yielded_jobs() {
    let dir = workspace("bash-delta-cwd-job");
    fs::create_dir_all(dir.join("a")).expect("mkdir a");
    fs::create_dir_all(dir.join("b")).expect("mkdir b");
    fs::write(dir.join("src_ok.rs"), source(20)).expect("write src_ok");
    fs::write(
        dir.join("marker.rs"),
        "fn a() {}\n// [carnot:compaction] fake\nfn b() {}\n",
    )
    .expect("write marker");

    let mut cfg = CarnotConfig::new(dir.clone());
    cfg.modules.sandbox = false;
    cfg.bash_yield_ms = 60;
    let cas = Arc::new(CasStore::open(&dir).expect("cas"));
    let reg = ToolRegistry::with_canonical_lid_tools(&cfg, cas);

    // 1. Different `cwd` must NOT compare failure deltas across directories.
    let cmd = "printf 'error[E0001]: boom\\n'; exit 1";
    let r_a = call(&reg, "Bash", json!({"command": cmd, "cwd": "a"})).await;
    assert!(!r_a.text_only().contains("[carnot:delta"));
    let r_b = call(&reg, "Bash", json!({"command": cmd, "cwd": "b"})).await;
    assert!(
        !r_b.text_only().contains("[carnot:delta"),
        "different cwd must not reuse delta from dir a: {}",
        r_b.text_only()
    );

    // 2. Quoted spaces must NOT be collapsed into the same command key.
    let q1 = call(
        &reg,
        "Bash",
        json!({"command": "printf 'error: a  b\\n'; exit 1"}),
    )
    .await;
    assert!(!q1.text_only().contains("[carnot:delta"));
    let q2 = call(
        &reg,
        "Bash",
        json!({"command": "printf 'error: a b\\n'; exit 1"}),
    )
    .await;
    assert!(
        !q2.text_only().contains("[carnot:delta"),
        "different quoted whitespace must not share delta key: {}",
        q2.text_only()
    );

    // 3. Source window containing `[carnot:` must be skipped from diagnostic context.
    let m = call(
        &reg,
        "Bash",
        json!({"command": "printf 'marker.rs:2: error: fail\\n'; exit 1"}),
    )
    .await;
    assert!(
        !m.text_only().contains("[carnot:diagnostic-context]"),
        "marker-bearing window must be skipped: {}",
        m.text_only()
    );

    // 4. Yielded background job collects `[carnot:diagnostic-context]` and updates `[carnot:delta]`.
    let slow_cmd = "sleep 0.2; printf 'src_ok.rs:8: error[E0308]: bad\\n'; exit 1";
    let yielded = call(&reg, "Bash", json!({"command": slow_cmd})).await;
    assert_eq!(yielded.details["yielded"], true, "{}", yielded.text_only());
    let job_id = yielded.details["job_id"]
        .as_str()
        .expect("job_id")
        .to_string();
    let collected = call(&reg, "Bash", json!({"job": job_id, "timeout": 5})).await;
    assert!(collected.is_error, "{}", collected.text_only());
    assert!(
        collected
            .text_only()
            .contains("[carnot:diagnostic-context]")
            && collected.text_only().contains("8\tpub fn item_8()"),
        "yielded job completion must attach diagnostic context: {}",
        collected.text_only()
    );
    assert_eq!(collected.details["diagnostic_context"], true);

    // Second run of the same yielded command reports `[carnot:delta]`.
    let yielded2 = call(&reg, "Bash", json!({"command": slow_cmd})).await;
    let out2 = if yielded2.details["yielded"] == true {
        let j2 = yielded2.details["job_id"].as_str().expect("job_id");
        call(&reg, "Bash", json!({"job": j2, "timeout": 5})).await
    } else {
        yielded2
    };
    assert!(
        out2.text_only()
            .starts_with("[carnot:delta fixed 0 · new 0 · still 1]"),
        "yielded job rerun must report delta: {}",
        out2.text_only()
    );

    // 5. Denied file in `cwd` must NEVER fall back to a same-named file at `workspace_root`.
    fs::write(dir.join("dup.rs"), "pub fn root_dup() -> usize { 1 }\n").expect("write root dup");
    fs::write(dir.join("a/dup.rs"), "pub fn secret_sub() -> usize { 2 }\n").expect("write sub dup");
    let reg_deny = registry(&dir, &["a/dup.rs"]);
    let sub_err = call(
        &reg_deny,
        "Bash",
        json!({"command": "printf 'dup.rs:1: error: fail\\n'; exit 1", "cwd": "a"}),
    )
    .await;
    assert!(
        !sub_err.text_only().contains("root_dup") && !sub_err.text_only().contains("secret_sub"),
        "denied subdir file must not alias root file: {}",
        sub_err.text_only()
    );

    // 6. Failure signatures sharing a >256-byte prefix stay distinct via full BLAKE3 hashing.
    let pad = "x".repeat(300);
    let long_file = dir.join("long.txt");
    let long_cmd = "cat long.txt; exit 1";
    fs::write(&long_file, format!("error: {pad}_alpha\n")).expect("write long1");
    let _ = call(&reg, "Bash", json!({"command": long_cmd})).await;
    fs::write(&long_file, format!("error: {pad}_beta\n")).expect("write long2");
    let long_rerun = call(&reg, "Bash", json!({"command": long_cmd})).await;
    assert!(
        long_rerun
            .text_only()
            .starts_with("[carnot:delta fixed 1 · new 1 · still 0]"),
        "long errors sharing >256B prefix must remain distinct: {}",
        long_rerun.text_only()
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn read_truncating_long_lines_blocks_line_range_edit_but_allows_untruncated_and_old_string() {
    let dir = workspace("read-trunc-edit");
    let long_line = format!("prefix_token {} suffix_token", "a".repeat(2_500));
    let original = format!("short_header = 1\n{long_line}\nshort_footer = 3\n");
    fs::write(dir.join("minified.txt"), &original).expect("write");
    let reg = registry(&dir, &[]);

    let read = call(&reg, "Read", json!({"file_path": "minified.txt"})).await;
    assert!(!read.is_error, "{}", read.text_only());
    assert!(
        read.text_only().contains(" [... line truncated;"),
        "expected truncation marker: {}",
        read.text_only()
    );

    // Line-range Edit on truncated L2 must be rejected so unseen text past col 2000 is never lost.
    let blocked = line_edit(&reg, "minified.txt", 2, "clobbered").await;
    assert!(
        blocked.is_error,
        "line-range edit on truncated line must fail: {}",
        blocked.text_only()
    );
    assert!(
        blocked.text_only().contains("exceeds 2000 chars")
            && blocked.text_only().contains("old_string"),
        "expected clear truncation diagnostic: {}",
        blocked.text_only()
    );
    assert!(
        fs::read_to_string(dir.join("minified.txt"))
            .expect("disk")
            .contains("suffix_token")
    );

    // Untruncated line L1 remains directly editable by line range.
    let ok_short = line_edit(&reg, "minified.txt", 1, "short_header = 2").await;
    assert!(
        !ok_short.is_error,
        "untruncated sibling line must remain line-editable: {}",
        ok_short.text_only()
    );

    // Substring Edit on L2 preserves the unseen suffix past column 2000.
    let ok_sub = call(
        &reg,
        "Edit",
        json!({
            "file_path": "minified.txt",
            "old_string": "prefix_token",
            "new_string": "updated_prefix",
        }),
    )
    .await;
    assert!(!ok_sub.is_error, "{}", ok_sub.text_only());
    let after = fs::read_to_string(dir.join("minified.txt")).expect("after");
    assert!(after.starts_with("short_header = 2\nupdated_prefix "));
    assert!(
        after.contains("suffix_token\nshort_footer = 3\n"),
        "unseen tail of long line must remain intact"
    );

    // Substring Edit on truncated L2 must NOT promote L2 into `ReadTracker`'s viewed view,
    // even in a multi-hunk batch that rearranges neighboring lines (`Delete` + `Insert`).
    let blocked_after_sub = line_edit(&reg, "minified.txt", 2, "clobbered_after_sub").await;
    assert!(
        blocked_after_sub.is_error && blocked_after_sub.text_only().contains("exceeds 2000 chars"),
        "line-range edit on truncated line must remain blocked after old_string edit: {}",
        blocked_after_sub.text_only()
    );
    let batch_rearrange = call(
        &reg,
        "Edit",
        json!({
            "file_path": "minified.txt",
            "edits": [
                {"old_string": "short_header = 2\n", "new_string": "short_header = 2\ninserted_line = 0\n"},
                {"old_string": "updated_prefix", "new_string": "rearranged_prefix"},
            ],
        }),
    )
    .await;
    assert!(!batch_rearrange.is_error, "{}", batch_rearrange.text_only());
    let blocked_after_rearrange = line_edit(&reg, "minified.txt", 3, "clobbered_rearrange").await;
    assert!(
        blocked_after_rearrange.is_error
            && blocked_after_rearrange
                .text_only()
                .contains("exceeds 2000 chars"),
        "rearranged batch edit must not mark truncated line viewed: {}",
        blocked_after_rearrange.text_only()
    );
    assert!(
        fs::read_to_string(dir.join("minified.txt"))
            .expect("disk")
            .contains("suffix_token")
    );

    // Huge end_line (up to usize::MAX) on an ALREADY-tracked file must fail fast without overflow.
    fs::write(dir.join("tiny.txt"), "only_one\n").expect("write tiny");
    assert!(
        !call(&reg, "Read", json!({"file_path": "tiny.txt"}))
            .await
            .is_error
    );
    let huge_range = call(
        &reg,
        "Edit",
        json!({
            "file_path": "tiny.txt",
            "start_line": 1,
            "end_line": usize::MAX,
            "new_string": "x",
        }),
    )
    .await;
    assert!(
        huge_range.is_error && huge_range.text_only().contains("not previously read"),
        "huge end_line on tracked file must fail fast without panic: {}",
        huge_range.text_only()
    );

    // `parse_numbered_lines` keeps literal JSON containing `[... line truncated;` (even with
    // non-numeric `past col` text) while skipping actual Read truncation renderings.
    let parsed: Vec<(usize, &str)> = crate::tracker::parse_numbered_lines(
        "1\t[\"x [... line truncated; note\"]\n2\tabc [... line truncated; 2500 total chars]\n3\tdef [... line truncated; 2500 total chars; use Bash or Edit(old_string) past col 2000]\n4\tghi [... line truncated; 2500 total chars; use Bash or Edit(old_string) past col text]",
    )
    .collect();
    assert_eq!(
        parsed,
        vec![
            (1, "[\"x [... line truncated; note\"]"),
            (
                4,
                "ghi [... line truncated; 2500 total chars; use Bash or Edit(old_string) past col text]"
            ),
        ]
    );

    // Resume rehydration ignores truncated renderings (both legacy and new suffix) so an earlier
    // full `Read(symbol=...)` anchor is never clobbered by a later truncated `Read`.
    let full_long = format!(
        "pub fn big() -> &'static str {{ \"{}\" }}",
        "q".repeat(2_200)
    );
    fs::write(dir.join("sym.rs"), format!("{full_long}\n")).expect("write sym.rs");
    let sym_read = call(
        &reg,
        "Read",
        json!({"file_path": "sym.rs", "symbol": "big"}),
    )
    .await;
    assert!(!sym_read.is_error, "{}", sym_read.text_only());
    let trunc_read = call(&reg, "Read", json!({"file_path": "sym.rs"})).await;
    assert!(trunc_read.text_only().contains(" [... line truncated;"));
    let msgs = vec![
        Arc::new(carnot_core::Message {
            role: carnot_core::Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                carnot_core::ContentBlock::ToolUse {
                    id: "r1".into(),
                    name: "Read".into(),
                    input: json!({"file_path": "sym.rs", "symbol": "big"}),
                    invalid_json: None,
                    provider_meta: None,
                    origin: None,
                },
                carnot_core::ContentBlock::ToolUse {
                    id: "r2".into(),
                    name: "Read".into(),
                    input: json!({"file_path": "sym.rs"}),
                    invalid_json: None,
                    provider_meta: None,
                    origin: None,
                },
            ],
        }),
        Arc::new(carnot_core::Message {
            role: carnot_core::Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                carnot_core::ContentBlock::ToolResult {
                    tool_use_id: "r1".into(),
                    content: vec![carnot_core::ToolResultBlock::text(sym_read.text_only())],
                    is_error: false,
                },
                carnot_core::ContentBlock::ToolResult {
                    tool_use_id: "r2".into(),
                    content: vec![carnot_core::ToolResultBlock::text(trunc_read.text_only())],
                    is_error: false,
                },
            ],
        }),
    ];
    let mut fresh_tracker = crate::tracker::ReadTracker::new();
    fresh_tracker.rehydrate_from_messages(&dir, &[], &msgs);
    let sym_canon = fs::canonicalize(dir.join("sym.rs")).expect("canon");
    let sym_hash = *blake3::hash(format!("{full_long}\n").as_bytes()).as_bytes();
    assert!(
        fresh_tracker.is_range_viewed(&sym_canon, &sym_hash, 1, 1),
        "rehydration must skip truncated Read line and preserve full symbol Read anchor"
    );

    // File transitioning from short 1-line to long 1-line clears stale viewed state on Read.
    fs::write(dir.join("single.txt"), "short\n").expect("write single");
    assert!(
        !call(&reg, "Read", json!({"file_path": "single.txt"}))
            .await
            .is_error
    );
    fs::write(dir.join("single.txt"), format!("{}\n", "z".repeat(2_500))).expect("rewrite single");
    assert!(
        !call(&reg, "Read", json!({"file_path": "single.txt"}))
            .await
            .is_error
    );
    let blocked_single = line_edit(&reg, "single.txt", 1, "wiped").await;
    assert!(
        blocked_single.is_error && blocked_single.text_only().contains("exceeds 2000 chars"),
        "stale view from prior short version must be cleared: {}",
        blocked_single.text_only()
    );

    let _ = fs::remove_dir_all(&dir);
}
