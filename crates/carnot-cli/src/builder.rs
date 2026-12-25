//! Agent builder wiring, one-shot prompt/image resolution, and workspace session discovery.

use crate::args::{Cli, Commands, Mode};
use base64::Engine as _;
use carnot::{
    CacheTtl, CarnotBuilder, ContentBlock, McpManager, McpServerConfig, read_session_header,
};
use std::collections::BTreeMap;
use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::Arc;

pub(crate) async fn build_agent(
    cli: &Cli,
    cwd: PathBuf,
) -> carnot::Result<(Arc<carnot::Agent>, Arc<McpManager>)> {
    build_agent_full(cli, cwd, BTreeMap::new(), Vec::new(), None, None).await
}

pub(crate) async fn build_agent_with_mcp(
    cli: &Cli,
    cwd: PathBuf,
    extra_mcp: BTreeMap<String, McpServerConfig>,
) -> carnot::Result<(Arc<carnot::Agent>, Arc<McpManager>)> {
    build_agent_full(cli, cwd, extra_mcp, Vec::new(), None, None).await
}

/// Builds a zero-API-call, non-persisting, side-effect-free `Agent` matching the CLI flags and
/// workspace for `carnot prompt --inspect` (spawns no MCP servers, hooks, plugins, or drop-ins).
pub(crate) async fn build_agent_for_inspect(
    cli: &Cli,
    cwd: PathBuf,
) -> carnot::Result<(Arc<carnot::Agent>, Arc<McpManager>)> {
    let reg_opt = cli.load_provider_registry().ok();
    let default_provider = cli.resolved_provider(reg_opt.as_ref());
    let routed = cli.model.as_ref().and_then(|m| {
        reg_opt
            .as_ref()?
            .resolve_model_spec(m, cli.provider.as_deref())
    });
    let (provider_id, model_opt) = match routed {
        Some((p, m)) => (p, Some(m)),
        None => (default_provider, cli.model.clone()),
    };
    let (native_tool_search, web_caps) = reg_opt.as_ref().map_or_else(
        || {
            let is_anth = provider_id.eq_ignore_ascii_case("anthropic");
            (
                is_anth,
                carnot::ProviderWebCapabilities {
                    native_search: is_anth,
                    native_fetch: is_anth,
                },
            )
        },
        |reg| {
            let cat = reg.catalog();
            let model_hint = model_opt.as_deref().unwrap_or("");
            let native_ts = cat
                .effective_api(&provider_id, model_hint)
                .is_some_and(|api| api == "anthropic-messages");
            let caps = cat
                .find_provider(&provider_id)
                .map(|(_, entry)| {
                    let effective_model = if model_hint.is_empty() {
                        entry.default_model.as_deref().unwrap_or("")
                    } else {
                        model_hint
                    };
                    let route = entry.match_model_route(effective_model);
                    let mut compat = entry.compat.clone();
                    if let Some(rc) = route.and_then(|r| r.compat.as_ref()) {
                        compat = compat.merge_override(rc);
                    }
                    if let Some(ov) = cat
                        .find_model(effective_model)
                        .and_then(|m| m.compat_override.as_ref())
                    {
                        compat = compat.merge_override(ov);
                    }
                    carnot::ProviderWebCapabilities {
                        native_search: compat.supports_native_web_search.unwrap_or(false),
                        native_fetch: compat.supports_native_web_fetch.unwrap_or(false),
                    }
                })
                .unwrap_or_default();
            (native_ts, caps)
        },
    );
    let stub: Arc<dyn carnot::Provider> = Arc::new(
        carnot::FauxProvider::new(Vec::new())
            .with_name(provider_id)
            .with_native_tool_search(native_tool_search)
            .with_web_capabilities(web_caps),
    );
    let mut inspect_cli = cli.clone();
    inspect_cli.no_session = true;
    inspect_cli.resume = None;
    inspect_cli.continue_last = false;
    inspect_cli.record = None;
    inspect_cli.no_mcp = true;
    inspect_cli.mcp_configs.clear();
    inspect_cli.trust_workspace_mcp = false;
    inspect_cli.extensions.clear();
    inspect_cli.trust_workspace_extensions = false;
    #[cfg(feature = "ext-hooks")]
    {
        inspect_cli.hooks_files.clear();
        inspect_cli.claude_hooks = false;
        inspect_cli.trust_workspace_hooks = false;
    }
    #[cfg(feature = "ext-claude-plugins")]
    {
        inspect_cli.claude_plugins.clear();
        inspect_cli.load_installed_claude_plugins = false;
    }
    build_agent_full(
        &inspect_cli,
        cwd,
        BTreeMap::new(),
        Vec::new(),
        None,
        Some(stub),
    )
    .await
}

/// The builder settings every agent takes from the command line: provider and model routing,
/// effort, cache retention, the static prompt, tool filters, trust flags, sandbox and recording.
fn base_builder(cli: &Cli, cwd: PathBuf) -> carnot::Result<CarnotBuilder> {
    let raw_ttl = cli.effective_cache_ttl();
    let ttl = CacheTtl::parse(raw_ttl).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("invalid --cache-ttl `{raw_ttl}` (expected short|hybrid|long, or 5m|1h|24h)"),
        )
    })?;
    let reg_opt = cli.load_provider_registry().ok();
    let default_provider = cli.resolved_provider(reg_opt.as_ref());
    let routed = cli.model.as_ref().and_then(|m| {
        reg_opt
            .as_ref()?
            .resolve_model_spec(m, cli.provider.as_deref())
    });
    let (effective_provider, effective_model) = match routed {
        Some((provider, model)) => (provider, Some(model)),
        None => (default_provider, cli.model.clone()),
    };

    let sys_override = if let Some(ref spf) = cli.system_prompt_file {
        Some(std::fs::read_to_string(spf)?)
    } else {
        cli.system_prompt.clone()
    };

    let mut b = CarnotBuilder::new(cwd)
        .profile(cli.effective_profile().into())
        .model_opt(effective_model)
        .effort(cli.effective_effort())
        .provider_name(effective_provider)
        .cache_ttl(ttl)
        .keep_warm_cache(cli.keep_warm_cache_enabled())
        .keep_warm_idle_max_secs(cli.keep_warm_idle.saturating_mul(60))
        .persist_session(!cli.no_session)
        .system_prompt_override(sys_override)
        .exclude_tools(cli.exclude_tools.clone())
        .shell_only(cli.shell_only)
        .load_context_files(!cli.no_context_files)
        .load_skills(!cli.no_skills)
        .disable_mcp(cli.no_mcp)
        .trust_workspace_mcp(cli.trust_workspace_mcp)
        .trust_workspace_extensions(cli.trust_workspace_extensions);
    if let Some(reg) = reg_opt {
        b = b.provider_registry(reg);
    } else {
        #[cfg(feature = "ext-claude-sub")]
        if cli.claude_code_credentials {
            b = b.claude_code_credentials(true);
        }
    }
    if cli.no_sandbox {
        b = b
            .sandbox(false)
            .extra_writable_roots(vec![PathBuf::from("/")]);
    }
    if cli.allow_network {
        b = b.sandbox_network(true);
    }
    if cli.deny_env_files {
        b = b.deny_env_files(true);
    }
    for pat in &cli.deny_workspace_paths {
        b = b.deny_workspace_path(pat.clone());
    }
    if let Some(ref rec_path) = cli.record {
        b = b.record_cassette(rec_path.clone());
    }
    Ok(b)
}

pub(crate) async fn build_agent_full(
    cli: &Cli,
    cwd: PathBuf,
    extra_mcp: BTreeMap<String, McpServerConfig>,
    extra_modules: Vec<Arc<dyn carnot::Module>>,
    system_prompt_append: Option<String>,
    override_provider: Option<Arc<dyn carnot::Provider>>,
) -> carnot::Result<(Arc<carnot::Agent>, Arc<McpManager>)> {
    let interactive_surface = matches!(cli.mode, Mode::Acp | Mode::Rpc)
        || matches!(cli.command, Some(Commands::Serve { .. }))
        || (cli.prompt.is_none()
            && cli.prompt_file.is_none()
            && cli.images.is_empty()
            && cli.command.is_none()
            && std::io::stdin().is_terminal());
    let mut b = base_builder(cli, cwd.clone())?
        .system_prompt_append(system_prompt_append)
        .autonomous_gates(cli.gates.clone())
        .quota_park_max_secs(cli.quota_park_max_secs)
        .policy_guard(cli.policy_guard)
        .ask_user(interactive_surface);
    if let Some(ref sd) = cli.session_dir {
        b = b.session_dir(sd.clone());
    }
    for m in extra_modules {
        b = b.with_module(m);
    }

    #[cfg(feature = "ext-subagent")]
    {
        b = b.subagent(cli.subagent_enabled());
    }
    #[cfg(feature = "ext-web")]
    if cli.web_enabled() {
        b = b.web_config(carnot::WebConfig {
            mode: cli.effective_web_mode(),
            allowed_domains: cli.web_allow_domains.clone(),
            blocked_domains: cli.web_block_domains.clone(),
            ..carnot::WebConfig::default()
        });
    }
    #[cfg(feature = "ext-lsp")]
    {
        b = b.lsp_diagnostics(cli.lsp_enabled());
    }
    #[cfg(feature = "ext-hooks")]
    if override_provider.is_none() {
        let user_hooks_exists = std::env::var_os("HOME").is_some_and(|h| {
            PathBuf::from(h)
                .join(".carnot")
                .join("hooks.json")
                .is_file()
        });
        if !cli.hooks_files.is_empty()
            || cli.claude_hooks
            || cli.trust_workspace_hooks
            || user_hooks_exists
        {
            b = b.hooks_config(carnot::HooksConfig {
                files: cli.hooks_files.clone(),
                load_carnot_user_hooks: true,
                load_claude_user_settings: cli.claude_hooks,
                trust_workspace_hooks: cli.trust_workspace_hooks,
                fail_closed: false,
            });
        }
    }
    #[cfg(feature = "ext-claude-plugins")]
    if override_provider.is_none()
        && (!cli.claude_plugins.is_empty() || cli.load_installed_claude_plugins)
    {
        b = b.claude_plugins_config(carnot::ClaudePluginsConfig {
            plugin_dirs: cli.claude_plugins.clone(),
            load_installed_plugins: cli.load_installed_claude_plugins,
            fail_closed_hooks: false,
        });
    }
    #[cfg(feature = "ext-memory")]
    if cli.memory_enabled() {
        let mut mc = carnot::MemoryConfig::default();
        if let Some(ref dir) = cli.memory_dir {
            mc.root_dir.clone_from(dir);
        }
        b = b.memory_config(mc);
    }
    #[cfg(feature = "ext-codemode")]
    if cli.codemode_enabled() {
        let mut cm_cfg = carnot::CodeModeConfig::default();
        let bash_excluded = cli
            .exclude_tools
            .iter()
            .any(|t| t.eq_ignore_ascii_case("bash"));
        let has_mcp = !extra_mcp.is_empty()
            || (!cli.no_mcp
                && carnot::load_mcp_configs(&cwd, &cli.mcp_configs, cli.trust_workspace_mcp)
                    .is_ok_and(|m| !m.is_empty()));
        // Defer `CodeMode` behind `ToolSearch` in default standalone Bash-only sessions so plain
        // shell/SWE sessions pay 0 eager prefix tokens; load eagerly when `--codemode`, MCP
        // servers, or `--exclude-tool Bash` are active.
        cm_cfg.defer_loading = !cli.codemode && !bash_excluded && !has_mcp;
        b = b.codemode_config(cm_cfg);
    }
    #[cfg(not(feature = "ext-codemode"))]
    if cli.codemode && !cli.no_codemode {
        return Err(carnot::CarnotError::Extension {
            extension: "codemode".into(),
            message: "this `carnot` binary was compiled without the optional `ext-codemode` (QuickJS) feature; rebuild with `--features ext-codemode` or `--features all-ext`".into(),
        });
    }
    #[cfg(feature = "ext-repl")]
    if cli.repl_enabled() {
        // Defer `PythonRepl` behind `ToolSearch` when enabled implicitly by default standalone
        // batteries (0 eager schema tokens); load eagerly when `--repl` is explicitly requested.
        let repl_cfg = carnot::PythonReplConfig {
            defer_loading: !cli.repl,
            ..Default::default()
        };
        if cli.repl
            && override_provider.is_none()
            && !carnot::is_python_available_in(&cwd, &repl_cfg)
        {
            eprintln!(
                "warning: --repl requested, but no executable python3 was found; PythonRepl omitted"
            );
        }
        b = b.repl_config(repl_cfg);
    }
    #[cfg(not(feature = "ext-repl"))]
    if cli.repl && !cli.no_repl {
        return Err(carnot::CarnotError::Extension {
            extension: "repl".into(),
            message: "this `carnot` binary was compiled without the optional `ext-repl` (PythonRepl) feature; rebuild with `--features ext-repl` or `--features all-ext`".into(),
        });
    }
    #[cfg(feature = "ext-goal")]
    {
        let mut gc = carnot::GoalConfig::default();
        gc.criterion.clone_from(&cli.goal);
        gc.verify_commands.clone_from(&cli.goal_cmds);
        if let Some(max_iter) = cli.goal_max_iter {
            gc.max_iterations = max_iter.max(1);
        }
        gc.verifier_model.clone_from(&cli.goal_model);
        // Always attach a lightweight GoalHandle (0 static prefix bytes; dormant until configured)
        // so interactive TUI `/goal`, RPC `set_goal`, and HTTP `POST /v1/goal` work live.
        b = b.goal_handle(carnot::GoalHandle::new(gc));
    }
    for ext in &cli.extensions {
        b = b.extension(ext.clone());
    }

    if let Some(mt) = cli.max_turns {
        b = b.max_turns(mt);
    }
    if let Some(mc) = cli.max_cost_usd {
        b = b.max_cost_usd(mc);
    }
    if let Some(ca) = cli.compact_at {
        b = b.soft_compaction_tokens(if ca == 0 { None } else { Some(ca) });
    }

    for p in &cli.provider_configs {
        b = b.provider_config(p.clone());
    }
    for p in &cli.mcp_configs {
        b = b.mcp_config(p.clone());
    }
    if !extra_mcp.is_empty() {
        b = b.extra_mcp_servers(extra_mcp);
    }
    for d in &cli.skills_dirs {
        b = b.skills_dir(d.clone());
    }
    let default_sdir = || {
        cli.session_dir.clone().unwrap_or_else(|| {
            std::env::var_os("HOME").map_or_else(
                || cwd.join(".carnot").join("sessions"),
                |h| PathBuf::from(h).join(".carnot").join("sessions"),
            )
        })
    };
    if let Some(ref res) = cli.resume {
        let p = PathBuf::from(res);
        let resolved = if p.is_file() {
            p
        } else {
            let sdir = default_sdir();
            if std::path::Path::new(res)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"))
            {
                sdir.join(res)
            } else {
                sdir.join(format!("{res}.jsonl"))
            }
        };
        b = b.resume_session(resolved).fork_session(cli.fork);
    } else if cli.continue_last {
        let sdir = default_sdir();
        let latest = find_latest_session_for_workspace(&sdir, &cwd).ok_or_else(|| {
            carnot::CarnotError::Session(format!(
                "no previous session found for workspace `{}` in `{}`",
                cwd.display(),
                sdir.display()
            ))
        })?;
        b = b.resume_session(latest).fork_session(cli.fork);
    }
    if let Some(ref proxy_url) = cli.egress_proxy {
        b = b.egress_proxy(carnot::EgressProxyConfig {
            proxy_url: proxy_url.clone(),
            ca_cert_path: cli.egress_proxy_ca_cert.clone(),
            no_proxy: cli.egress_no_proxy.clone(),
        });
    }
    if let Some(provider) = override_provider {
        let agent = b.disable_extensions(true).provider(provider).build()?;
        return Ok((agent, Arc::new(McpManager::empty())));
    }
    b.build_async().await
}

/// Builds an `Agent` wired to a pre-loaded [`carnot::ReplayHandle`] for `carnot replay`.
pub(crate) async fn build_agent_for_replay(
    cli: &Cli,
    cwd: PathBuf,
    handle: carnot::ReplayHandle,
    record_out: Option<PathBuf>,
) -> carnot::Result<(Arc<carnot::Agent>, Arc<McpManager>)> {
    let is_fork = handle.config().fork_at_turn.is_some();
    if is_fork {
        // Fork mode inherits the full CLI provider/tool/extension configuration so live turns
        // starting at `--fork-at N` run with the requested provider, model, and workspace tools.
        let mut fork_cli = cli.clone();
        fork_cli.no_session = true;
        if record_out.is_some() {
            fork_cli.record = record_out;
        }
        return build_agent_with_replay_handle(&fork_cli, cwd, handle).await;
    }

    // Pure offline $0 replay: disable MCP, session persistence, and default extension batteries so
    // the exact recorded tool set from the cassette header is reproduced with zero external side effects.
    let mut b = CarnotBuilder::new(cwd)
        .profile(carnot::Profile::Minimal)
        .sandbox(false)
        .disable_mcp(true)
        .persist_session(false)
        .load_context_files(false)
        .load_skills(false)
        .replay_handle(handle);
    if let Some(rec) = record_out {
        b = b.record_cassette(rec);
    }
    let agent = b.build()?;
    Ok((agent, Arc::new(McpManager::empty())))
}

async fn build_agent_with_replay_handle(
    cli: &Cli,
    cwd: PathBuf,
    handle: carnot::ReplayHandle,
) -> carnot::Result<(Arc<carnot::Agent>, Arc<McpManager>)> {
    base_builder(cli, cwd)?
        .replay_handle(handle)
        .build_async()
        .await
}

/// Resolves a one-shot prompt from `--prompt-file`, `-p`, and/or piped `stdin`.
///
/// Supports combining piped stdin with an explicit `-p` instruction (e.g. `git diff | carnot -p "review"`),
/// standalone piped stdin (`cat err.log | carnot`), explicit `-p -`, and `--image` without text.
pub(crate) fn resolve_one_shot_prompt(
    cli: &Cli,
    stdin_is_tty: bool,
    read_stdin: impl FnOnce() -> std::io::Result<String>,
) -> Result<Option<String>, String> {
    if let Some(ref pf) = cli.prompt_file {
        let content = std::fs::read_to_string(pf)
            .map_err(|e| format!("reading --prompt-file {}: {e}", pf.display()))?;
        return Ok(Some(content));
    }
    if cli.prompt.as_deref() == Some("-") {
        let buf = read_stdin().map_err(|e| format!("reading prompt from stdin: {e}"))?;
        return Ok(Some(buf));
    }
    let piped = if stdin_is_tty {
        None
    } else {
        let buf = read_stdin().map_err(|e| format!("reading prompt from stdin: {e}"))?;
        if buf.trim().is_empty() {
            None
        } else {
            Some(buf)
        }
    };

    match (cli.prompt.as_deref(), piped) {
        (Some(p), Some(s)) => Ok(Some(format!("{p}\n\n{s}"))),
        (Some(p), None) => Ok(Some(p.to_string())),
        (None, Some(s)) => Ok(Some(s)),
        (None, None) if !cli.images.is_empty() => Ok(Some("Analyze the attached image(s).".into())),
        (None, None) => Ok(None),
    }
}

const MAX_CLI_IMAGE_BYTES: usize = 20 * 1024 * 1024;

pub(crate) fn load_image_blocks(paths: &[PathBuf]) -> Result<Vec<ContentBlock>, String> {
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        let meta = std::fs::metadata(p)
            .map_err(|e| format!("cannot stat image `{}`: {e}", p.display()))?;
        if meta.len() > MAX_CLI_IMAGE_BYTES as u64 {
            return Err(format!(
                "image `{}` exceeds 20 MiB limit ({} bytes)",
                p.display(),
                meta.len()
            ));
        }
        let bytes =
            std::fs::read(p).map_err(|e| format!("cannot read image `{}`: {e}", p.display()))?;
        let media_type = carnot::fsutil::image_mime_for_path(p, &bytes).ok_or_else(|| {
            format!(
                "unsupported image format `{}` (expected png, jpeg, webp, or gif)",
                p.display()
            )
        })?;
        let data_base64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        out.push(ContentBlock::Image {
            media_type: media_type.to_string(),
            data_base64,
        });
    }
    Ok(out)
}

/// Finds the most recently modified session JSONL in `session_dir` belonging to `cwd`.
pub(crate) fn find_latest_session_for_workspace(
    session_dir: &std::path::Path,
    cwd: &std::path::Path,
) -> Option<PathBuf> {
    let target_ws = std::fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let entries = std::fs::read_dir(session_dir).ok()?;
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("jsonl") || !path.is_file() {
            continue;
        }
        let Some(hdr) = read_session_header(&path) else {
            continue;
        };
        let Some(ws) = hdr.workspace_root else {
            continue;
        };
        let ws_path = PathBuf::from(&ws);
        let ws_canon = std::fs::canonicalize(&ws_path).unwrap_or(ws_path);
        if ws_canon != target_ws {
            continue;
        }
        let mtime = entry
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .unwrap_or(std::time::UNIX_EPOCH);
        let is_newer = match &best {
            None => true,
            Some((best_t, best_p)) => mtime > *best_t || (mtime == *best_t && path > *best_p),
        };
        if is_newer {
            best = Some((mtime, path));
        }
    }
    best.map(|(_, p)| p)
}
