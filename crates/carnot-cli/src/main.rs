//! `carnot` CLI binary: headless print/json, ACP stdio, Host RPC stdio, HTTP/SSE API server,
//! MCP 2026-07-28 / 2025-11-25 / Legacy SSE 2024-11-05 management (`carnot mcp list|inspect`),
//! prefix-invariance CI audit, production diagnostics (`carnot doctor`), session resume,
//! budget/timeout guardrails, and graceful signal handling.

mod args;
mod auth_cmd;
mod builder;
mod config;
mod doctor;
mod hosts;
mod repl;

#[cfg(feature = "tui")]
use crate::args::active_extension_badges;
use crate::args::{Cli, Commands, Mode, compiled_extensions};
use crate::auth_cmd::run_auth_cmd;
use crate::builder::{
    build_agent, build_agent_for_inspect, build_agent_for_replay, build_agent_full,
    load_image_blocks, resolve_one_shot_prompt,
};
use crate::doctor::{run_doctor, run_mcp_cmd};
use crate::hosts::{CliAcpHost, CliRpcHost, list_rpc_models};
use carnot::{
    AcpHost, AgentEvent, ContentBlock, HostRpcBridge, HostRpcModule, RpcHost,
    assert_prefix_invariance, read_host_registration, serve_acp_stdio_with_host, serve_http,
    serve_rpc_stdio_with_extension, serve_rpc_stdio_with_host, try_handle_landlock_exec_arg,
};
use carnot_ext::prefix_guard::static_system_prompt;
use carnot_tools::canonical_tool_specs;
use clap::Parser;
use serde_json::json;
use std::collections::BTreeMap;
use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

fn init_tracing_if_requested() {
    if std::env::var_os("RUST_LOG").is_some() {
        tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .with_writer(std::io::stderr)
            .init();
    }
}

fn main() {
    try_handle_landlock_exec_arg();
    init_tracing_if_requested();

    let mut cli = Cli::parse();
    if !cli.host_extension {
        match config::load_user_config() {
            Ok(Some((path, cfg))) => {
                if let Err(e) = cli.apply_user_config(&cfg) {
                    eprintln!("config error ({}): {e}", path.display());
                    std::process::exit(2);
                }
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("config error: {e}");
                std::process::exit(2);
            }
        }
    }
    let cwd = cli
        .cwd
        .clone()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    // Fast synchronous subcommands run with ZERO Tokio runtime threads (~2ms cold start).
    if let Some(ref cmd) = cli.command {
        match cmd {
            Commands::AuditPrefix => {
                match assert_prefix_invariance(|_date, _cwd, _sid| {
                    (static_system_prompt().to_string(), canonical_tool_specs())
                }) {
                    Ok(hash) => {
                        let out = json!({
                            "status": "pass",
                            "prefix_blake3": hash,
                            "static_prompt_chars": static_system_prompt().len(),
                            "tools_count": canonical_tool_specs().len(),
                        });
                        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
                        return;
                    }
                    Err(e) => {
                        eprintln!("PREFIX INVARIANT FAILED: {e}");
                        std::process::exit(1);
                    }
                }
            }
            Commands::Modules => {
                let eff_profile = cli.effective_profile();
                let sw = carnot::ModuleSwitches::from_profile(eff_profile.into());
                let out = json!({
                    "profile": format!("{eff_profile:?}").to_lowercase(),
                    "modules": sw,
                    "canonical_tools": canonical_tool_specs().iter().map(|t| &t.name).collect::<Vec<_>>(),
                    "compiled_extensions": compiled_extensions(),
                    "optional_modules": ["subagent", "policy_guard", "mcp_2026_07_28", "dropin_extensions"],
                });
                println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
                return;
            }
            Commands::Providers => match cli.load_provider_registry() {
                Ok(reg) => {
                    let out = json!({
                        "registered_api_adapters": reg.registered_apis(),
                        "providers": reg.summaries(),
                    });
                    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
                    return;
                }
                Err(e) => {
                    eprintln!("providers error: {e}");
                    std::process::exit(1);
                }
            },
            Commands::Models { json, resolve, all } => match cli.load_provider_registry() {
                Ok(reg) => {
                    if let Some(reference) = resolve {
                        if let Some((prov, model)) = reg.resolve_model_spec(reference, None) {
                            println!("{prov}/{model}");
                            return;
                        }
                        eprintln!("models error: could not resolve `{reference}`");
                        std::process::exit(1);
                    }
                    let models = list_rpc_models(&reg, *all);
                    if *json {
                        let out = json!({ "models": models });
                        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
                    } else if models.is_empty() {
                        println!(
                            "No models available (configure provider credentials first or pass --all)."
                        );
                    } else {
                        println!("{:<20} {:<38} {:>10}", "provider", "model", "context");
                        for m in models {
                            let ctx = m
                                .context_window
                                .map_or_else(|| "-".into(), |c| format!("{}k", c / 1000));
                            println!("{:<20} {:<38} {:>10}", m.provider, m.id, ctx);
                        }
                    }
                    return;
                }
                Err(e) => {
                    eprintln!("models error: {e}");
                    std::process::exit(1);
                }
            },
            Commands::Doctor => {
                let code = run_doctor(&cli, &cwd);
                if code != 0 {
                    std::process::exit(code);
                }
                return;
            }
            Commands::Replay {
                cassette,
                inspect: true,
                ..
            } => match carnot::Cassette::load(cassette) {
                Ok(c) => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&c.summary()).unwrap_or_default()
                    );
                    return;
                }
                Err(e) => {
                    eprintln!("replay inspect error: {e}");
                    std::process::exit(1);
                }
            },
            _ => {}
        }
    }

    // Use a single-threaded Tokio runtime for CLI/ACP/RPC/MCP (zero extra pthread stacks or RSS),
    // and a compact multi-threaded runtime for the multi-client HTTP server (`carnot serve`).
    let is_serve = matches!(cli.command, Some(Commands::Serve { .. }));
    let rt = if is_serve {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
    } else {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
    }
    .expect("tokio runtime");

    let exit_code = rt.block_on(async_main(cli, cwd));
    // All async cleanup (MCP shutdown, session flush, abort) has already finished inside `async_main`;
    // detach any blocking `tokio::io::stdin()` reader thread so SIGTERM shutdown never hangs on drop.
    rt.shutdown_background();
    if exit_code != 0 {
        std::process::exit(exit_code);
    }
}

async fn async_main(cli: Cli, cwd: PathBuf) -> i32 {
    if let Some(ref cmd) = cli.command {
        match cmd {
            Commands::Mcp { action } => {
                if let Err(e) = run_mcp_cmd(&cli, &cwd, action).await {
                    eprintln!("mcp error: {e}");
                    return 1;
                }
                return 0;
            }
            Commands::Auth { action } => {
                return run_auth_cmd(&cli, action).await;
            }
            Commands::Prompt { inspect: _, json } => {
                let (agent, mcp) = match build_agent_for_inspect(&cli, cwd).await {
                    Ok(pair) => pair,
                    Err(e) => {
                        eprintln!("prompt inspect error: {e}");
                        return 1;
                    }
                };
                let report = agent.inspect_prompt().await;
                mcp.shutdown_all().await;
                if *json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).unwrap_or_default()
                    );
                } else {
                    print_prompt_inspection(&report);
                }
                return 0;
            }
            Commands::Serve { addr } => {
                if let Ok(sock) = addr.parse::<std::net::SocketAddr>()
                    && !sock.ip().is_loopback()
                {
                    eprintln!(
                        "warning: binding carnot HTTP server to non-loopback address `{addr}`; ensure network isolation (Host/Origin checks only allow loopback)."
                    );
                }
                let (agent, mcp) = match build_agent(&cli, cwd).await {
                    Ok(pair) => pair,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return 1;
                    }
                };
                let res = serve_http(agent, addr).await;
                mcp.shutdown_all().await;
                if let Err(e) = res {
                    eprintln!("server error: {e}");
                    return 1;
                }
                return 0;
            }
            Commands::Replay {
                cassette,
                fork_at,
                fork_prompt,
                strict,
                freeze_tools,
                inspect: _,
                provider,
                model,
                system_prompt,
                mode,
                record,
            } => {
                let loaded = match carnot::Cassette::load(cassette) {
                    Ok(c) => Arc::new(c),
                    Err(e) => {
                        eprintln!("replay error: {e}");
                        return 1;
                    }
                };
                let mut replay_cli = cli.clone();
                if let Some(p) = provider {
                    replay_cli.provider = Some(p.clone());
                }
                if let Some(m) = model {
                    replay_cli.model = Some(m.clone());
                }
                if let Some(sp) = system_prompt {
                    replay_cli.system_prompt = Some(sp.clone());
                }
                let eff_mode = (*mode).unwrap_or(cli.mode);
                let rec_out = record.clone().or_else(|| cli.record.clone());
                let handle = carnot::ReplayHandle::from_cassette(
                    Arc::clone(&loaded),
                    carnot::ReplayConfig {
                        fork_at_turn: *fork_at,
                        fork_prompt: fork_prompt.clone(),
                        strict: *strict,
                        freeze_tools_after_fork: *freeze_tools,
                    },
                );
                let prompts = if let Some(ref explicit) = cli.prompt {
                    vec![explicit.clone()]
                } else {
                    match loaded.extract_user_prompts() {
                        Ok(ps) if !ps.is_empty() => ps,
                        Ok(_) => vec!["Replay cassette.".to_string()],
                        Err(e) => {
                            eprintln!("replay error: {e}");
                            return 1;
                        }
                    }
                };
                let (agent, mcp) =
                    match build_agent_for_replay(&replay_cli, cwd, handle.clone(), rec_out).await {
                        Ok(pair) => pair,
                        Err(e) => {
                            eprintln!("replay build error: {e}");
                            return 1;
                        }
                    };
                let is_json = matches!(eff_mode, Mode::Json);
                let mut exit_code = 0i32;
                let mut next_seq = 0u64;
                for (p_idx, prompt_text) in prompts.iter().enumerate() {
                    let mut ev_stream = agent.subscribe_from(next_seq);
                    let ev_task = tokio::spawn(async move {
                        use std::io::Write as _;
                        let mut last_seq: u64;
                        loop {
                            let env = ev_stream.next().await;
                            last_seq = env.seq + 1;
                            if is_json {
                                if let Ok(line) = serde_json::to_string(&env)
                                    && writeln!(std::io::stdout(), "{line}").is_err()
                                {
                                    break;
                                }
                            } else if let AgentEvent::TextDelta { delta } = &env.event {
                                let mut out = std::io::stdout();
                                if write!(out, "{delta}").is_err() {
                                    break;
                                }
                                let _ = out.flush();
                            }
                            if matches!(
                                env.event,
                                AgentEvent::RunSettled { .. } | AgentEvent::Error { .. }
                            ) {
                                break;
                            }
                        }
                        last_seq
                    });
                    match agent.prompt(prompt_text.clone()).await {
                        Ok(outcome) => {
                            if let Ok(seq) =
                                tokio::time::timeout(Duration::from_millis(250), ev_task).await
                                && let Ok(s) = seq
                            {
                                next_seq = s;
                            }
                            if !is_json {
                                println!();
                            }
                            if let Some(ref reason) = outcome.halted_reason {
                                eprintln!("halted: {reason}");
                                exit_code = 3;
                                break;
                            }
                            // Once forked into live turns, stop driving remaining historical user prompts.
                            if handle.report().forked && p_idx + 1 < prompts.len() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tokio::time::timeout(Duration::from_millis(250), ev_task).await;
                            eprintln!("replay error: {e}");
                            exit_code = 1;
                            break;
                        }
                    }
                }
                let rep = handle.report();
                eprintln!(
                    "[cassette-replay] replayed_turns={} live_turns={} replayed_tools={} live_tools={} saved_usd=${:.4} drifts={}",
                    rep.replayed_llm_turns,
                    rep.live_llm_turns,
                    rep.replayed_tool_calls,
                    rep.live_tool_calls,
                    rep.saved_recorded_cost_usd,
                    rep.drifts.len()
                );
                mcp.shutdown_all().await;
                return exit_code;
            }
            Commands::AuditPrefix
            | Commands::Doctor
            | Commands::Modules
            | Commands::Providers
            | Commands::Models { .. } => return 0,
        }
    }

    // In `--mode rpc --host-extension`, perform the `host/register` handshake BEFORE building
    // the Agent so host-supplied tools & static system-prompt sections freeze before Turn 1.
    if matches!(cli.mode, Mode::Rpc) && cli.host_extension {
        let pending = match read_host_registration().await {
            Ok(p) => p,
            Err(e) => {
                eprintln!("rpc host-extension handshake error: {e}");
                return 1;
            }
        };
        let timeout = Duration::from_millis(pending.registration.timeout_ms.max(1_000));
        let bridge = Arc::new(HostRpcBridge::new(Arc::clone(&pending.stdout), timeout));
        let sys_append = pending.registration.system_prompt_append.clone();
        let host_mod: Arc<dyn carnot::Module> = Arc::new(HostRpcModule::from_registration(
            pending.registration.clone(),
            Arc::clone(&bridge),
        ));
        let (agent, mcp) = match build_agent_full(
            &cli,
            cwd.clone(),
            BTreeMap::new(),
            vec![host_mod],
            sys_append,
            None,
        )
        .await
        {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!("error: {e}");
                return 1;
            }
        };
        let rpc_host: Arc<dyn RpcHost> = Arc::new(CliRpcHost {
            cli: cli.clone(),
            cwd,
        });
        let code =
            match serve_rpc_stdio_with_extension(agent, Some(rpc_host), bridge, pending).await {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("rpc error: {e}");
                    1
                }
            };
        mcp.shutdown_all().await;
        return code;
    }

    let (agent, mcp) = match build_agent(&cli, cwd.clone()).await {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };

    let code = match cli.mode {
        Mode::Acp => {
            let host = Arc::new(CliAcpHost {
                cli: cli.clone(),
                session_mcps: tokio::sync::Mutex::new(Vec::new()),
            });
            let rc = match serve_acp_stdio_with_host(agent, Arc::clone(&host) as Arc<dyn AcpHost>)
                .await
            {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("acp error: {e}");
                    1
                }
            };
            host.shutdown_session_mcps().await;
            rc
        }
        Mode::Rpc => {
            let rpc_host: Arc<dyn RpcHost> = Arc::new(CliRpcHost {
                cli: cli.clone(),
                cwd,
            });
            match serve_rpc_stdio_with_host(agent, Some(rpc_host)).await {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("rpc error: {e}");
                    1
                }
            }
        }
        Mode::Text | Mode::Json => {
            let stdin_is_tty = std::io::stdin().is_terminal();
            let prompt = match resolve_one_shot_prompt(&cli, stdin_is_tty, || {
                use std::io::Read;
                let mut buf = String::new();
                std::io::stdin().read_to_string(&mut buf)?;
                Ok(buf)
            }) {
                Ok(Some(p)) => p,
                Ok(None) if matches!(cli.mode, Mode::Text) && stdin_is_tty => {
                    let want_plain = cli.plain
                        || !std::io::stdout().is_terminal()
                        || std::env::var_os("CARNOT_PLAIN").is_some()
                        || matches!(std::env::var("TERM").ok().as_deref(), Some("dumb"));
                    let reg_opt = cli.load_provider_registry().ok();
                    let default_provider = cli.resolved_provider(reg_opt.as_ref());
                    let repl_configs = cli.provider_configs.clone();
                    let repl_cc = cli.claude_code_credentials;
                    let make_registry = move || {
                        #[cfg(feature = "ext-claude-sub")]
                        {
                            let mut reg = carnot::ProviderRegistry::load_default(&repl_configs)?;
                            let cc = repl_cc
                                .then(carnot::ClaudeCodeSource::default_locations)
                                .flatten()
                                .map(std::sync::Arc::new);
                            carnot::register_claude_sub(&mut reg, cc)?;
                            Ok(reg)
                        }
                        #[cfg(not(feature = "ext-claude-sub"))]
                        {
                            let _ = repl_cc;
                            carnot::ProviderRegistry::load_default(&repl_configs)
                        }
                    };
                    #[cfg(feature = "tui")]
                    let rc = if want_plain {
                        repl::run_repl(agent, default_provider, std::sync::Arc::new(make_registry))
                            .await
                    } else {
                        let tui_cc = cli.claude_code_credentials;
                        let tui_loader = carnot_tui::RegistryLoader::new(move |cfgs| {
                            #[cfg(feature = "ext-claude-sub")]
                            {
                                let mut reg = carnot::ProviderRegistry::load_default(cfgs)?;
                                let cc = tui_cc
                                    .then(carnot::ClaudeCodeSource::default_locations)
                                    .flatten()
                                    .map(std::sync::Arc::new);
                                carnot::register_claude_sub(&mut reg, cc)?;
                                Ok(reg)
                            }
                            #[cfg(not(feature = "ext-claude-sub"))]
                            {
                                let _ = tui_cc;
                                carnot::ProviderRegistry::load_default(cfgs)
                            }
                        });
                        carnot_tui::run_tui(
                            agent,
                            carnot_tui::TuiLaunchInfo {
                                default_provider,
                                provider_configs: cli.provider_configs.clone(),
                                active_extensions: active_extension_badges(&cli, &cwd),
                                registry_loader: Some(tui_loader),
                            },
                        )
                        .await
                    };
                    #[cfg(not(feature = "tui"))]
                    let rc = {
                        let _ = want_plain;
                        repl::run_repl(agent, default_provider, std::sync::Arc::new(make_registry))
                            .await
                    };
                    mcp.shutdown_all().await;
                    return rc;
                }
                Ok(None) => {
                    eprintln!(
                        "usage: carnot [-p \"<prompt>\" | --prompt-file <path>] [--image <path>] [-c] | carnot doctor | carnot audit-prefix | carnot providers | carnot models [--all] | carnot auth login|status | carnot modules | carnot --mode acp|rpc | carnot serve | carnot mcp list"
                    );
                    mcp.shutdown_all().await;
                    return 2;
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    mcp.shutdown_all().await;
                    return 2;
                }
            };

            let image_blocks = match load_image_blocks(&cli.images) {
                Ok(blocks) => blocks,
                Err(e) => {
                    eprintln!("image error: {e}");
                    mcp.shutdown_all().await;
                    return 2;
                }
            };

            let is_json = matches!(cli.mode, Mode::Json);
            let mut ev_stream = agent.subscribe_from(0);
            let ev_task = tokio::spawn(async move {
                use std::io::Write as _;
                loop {
                    let env = ev_stream.next().await;
                    if is_json {
                        if let Ok(line) = serde_json::to_string(&env)
                            && writeln!(std::io::stdout(), "{line}").is_err()
                        {
                            break;
                        }
                    } else if let AgentEvent::TextDelta { delta } = &env.event {
                        let mut out = std::io::stdout();
                        if write!(out, "{delta}").is_err() {
                            break;
                        }
                        let _ = out.flush();
                    }
                    if matches!(
                        env.event,
                        AgentEvent::RunSettled { .. } | AgentEvent::Error { .. }
                    ) {
                        break;
                    }
                }
            });

            // Graceful SIGINT / SIGTERM cancellation + optional wall-clock timeout
            let agent_sig = Arc::clone(&agent);
            let sig_code = Arc::new(std::sync::atomic::AtomicI32::new(0));
            let sig_code_bg = Arc::clone(&sig_code);
            let sig_task = tokio::spawn(async move {
                let code = wait_termination_signal().await;
                sig_code_bg.store(code, std::sync::atomic::Ordering::SeqCst);
                agent_sig.abort().await;
            });

            let run_fut = async {
                if image_blocks.is_empty() {
                    agent.prompt(prompt).await
                } else {
                    let mut blocks = Vec::with_capacity(1 + image_blocks.len());
                    blocks.push(ContentBlock::Text { text: prompt });
                    blocks.extend(image_blocks);
                    agent.prompt_blocks(blocks).await
                }
            };
            let run_res = if let Some(secs) = cli.timeout_secs {
                if let Ok(res) =
                    tokio::time::timeout(Duration::from_secs(secs.max(1)), run_fut).await
                {
                    res
                } else {
                    agent.abort().await;
                    Err(carnot::CarnotError::Tool {
                        tool: "cli".into(),
                        message: format!("session timed out after {secs}s"),
                    })
                }
            } else {
                run_fut.await
            };

            sig_task.abort();
            let got_sig = sig_code.load(std::sync::atomic::Ordering::SeqCst);
            match run_res {
                Ok(outcome) => {
                    let _ = tokio::time::timeout(Duration::from_millis(250), ev_task).await;
                    if !is_json {
                        println!();
                    }
                    if got_sig != 0 {
                        got_sig
                    } else if let Some(ref reason) = outcome.halted_reason {
                        eprintln!("halted: {reason}");
                        3
                    } else {
                        0
                    }
                }
                Err(e) => {
                    // Allow JSON event printer to flush `AgentEvent::Error` before exiting!
                    let _ = tokio::time::timeout(Duration::from_millis(250), ev_task).await;
                    if got_sig != 0 {
                        eprintln!("interrupted (signal exit {got_sig})");
                        got_sig
                    } else {
                        eprintln!("error: {e}");
                        1
                    }
                }
            }
        }
    };
    mcp.shutdown_all().await;
    code
}

fn print_prompt_inspection(r: &carnot::PromptInspection) {
    println!(
        "Carnot Prompt Inspection ($0 offline · provider={} model={} effort={} cache_ttl={})",
        r.provider, r.model, r.effort, r.cache_ttl
    );
    println!("  prefix_hash       : {}", r.prefix_hash);
    println!("  wire_prefix_hash  : {}", r.wire_prefix_hash);
    println!("  native_tool_search: {}", r.native_tool_search);
    println!();
    println!("Static prefix (cached 100% across turns):");
    println!(
        "  {:<28} {:>8} B   {:>6} est. tok",
        "static_system_prompt", r.static_system_prompt_bytes, r.static_system_prompt_tokens
    );
    println!(
        "  {:<28} {:>8} B   {:>6} est. tok  ({} eager)",
        "eager_tools",
        r.eager_tools_bytes,
        r.eager_tools_tokens,
        r.eager_tools.len()
    );
    for t in &r.eager_tools {
        println!(
            "    - {:<24} {:>8} B   {:>6} est. tok",
            t.name, t.bytes, t.tokens
        );
    }
    println!(
        "  {:<28} {:>8} B   {:>6} est. tok  ({} deferred · 0 eager prefix tok)",
        "deferred_tools",
        r.deferred_tools_bytes,
        r.deferred_tools_tokens,
        r.deferred_tools.len()
    );
    for t in &r.deferred_tools {
        println!(
            "    - {:<24} {:>8} B   {:>6} est. tok",
            t.name, t.bytes, t.tokens
        );
    }
    println!();
    println!("Dynamic Turn-1 context (cached after Turn 1):");
    for layer in &r.dynamic_turn1_layers {
        println!(
            "  {:<28} {:>8} B   {:>6} est. tok",
            layer.name, layer.bytes, layer.tokens
        );
    }
    println!();
    println!(
        "Totals: static_prefix=~{} tok · turn1_dynamic=~{} tok · total_turn1=~{} tok",
        r.static_prefix_tokens, r.dynamic_turn1_tokens, r.total_turn1_tokens
    );
}

async fn wait_termination_signal() -> i32 {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => 130,
            () = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => 143,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        130
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_prompt_uses_flag_and_non_tty_stdin() {
        for (flag, tty, expected) in [
            (None, false, Some("diff --git a/x b/x\n")),
            (None, true, None),
            (
                Some("review"),
                false,
                Some("review\n\ndiff --git a/x b/x\n"),
            ),
            (Some("review"), true, Some("review")),
        ] {
            let args = ["carnot"]
                .into_iter()
                .chain(flag.into_iter().flat_map(|prompt| ["-p", prompt]));
            let cli = Cli::try_parse_from(args).expect("parse");
            let prompt = resolve_one_shot_prompt(&cli, tty, || {
                assert!(!tty, "should not read tty");
                Ok("diff --git a/x b/x\n".into())
            })
            .expect("resolve prompt");
            assert_eq!(prompt.as_deref(), expected, "flag={flag:?}, tty={tty}");
        }
    }

    #[test]
    fn shell_only_flag_parses() {
        assert!(!Cli::try_parse_from(["carnot"]).expect("parse").shell_only);
        assert!(
            Cli::try_parse_from(["carnot", "--shell-only"])
                .expect("parse")
                .shell_only
        );
    }

    #[test]
    fn cli_flags_override_user_config_values() {
        let mut cli = Cli::try_parse_from(["carnot", "--provider", "openai", "--effort", "low"])
            .expect("cli");
        let cfg = config::UserConfig {
            provider: Some("anthropic".into()),
            model: Some("claude-sonnet-5-5".into()),
            effort: Some("max".into()),
            cache_ttl: Some("5m".into()),
            sandbox: Some(false),
            ..Default::default()
        };
        cli.apply_user_config(&cfg).expect("apply");
        assert_eq!(cli.provider.as_deref(), Some("openai"));
        assert_eq!(cli.model.as_deref(), Some("claude-sonnet-5-5"));
        assert_eq!(cli.effective_effort(), carnot::ReasoningEffort::Low);
        assert_eq!(cli.effective_cache_ttl(), "5m");
        assert!(cli.no_sandbox);
    }

    #[cfg(feature = "ext-web")]
    #[test]
    fn implicit_web_stays_local_unless_the_web_is_requested() {
        let mode = |args: &[&str]| {
            let mut argv = vec!["carnot"];
            argv.extend_from_slice(args);
            Cli::try_parse_from(argv)
                .expect("parse")
                .effective_web_mode()
        };
        assert_eq!(mode(&[]), carnot::WebMode::Local);
        assert_eq!(mode(&["--web"]), carnot::WebMode::Auto);
        assert_eq!(mode(&["--allow-network"]), carnot::WebMode::Auto);
        assert_eq!(mode(&["--web-mode", "native"]), carnot::WebMode::Native);
    }

    #[tokio::test]
    async fn prompt_inspect_runs_offline_without_credentials_and_reports_layers() {
        let cli = Cli::try_parse_from([
            "carnot",
            "--no-mcp",
            "--provider",
            "anthropic",
            "--model",
            "claude-sonnet-5-5",
            "prompt",
            "--inspect",
            "--json",
        ])
        .expect("parse");
        assert!(matches!(
            cli.command,
            Some(Commands::Prompt {
                inspect: true,
                json: true
            })
        ));
        let tmp =
            std::env::temp_dir().join(format!("carnot-prompt-inspect-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let (agent, mcp) = build_agent_for_inspect(&cli, tmp.clone())
            .await
            .expect("offline build");
        let report = agent.inspect_prompt().await;
        mcp.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);

        assert!(report.native_tool_search);
        assert_ne!(report.prefix_hash, "");
        assert!(report.static_system_prompt_tokens > 0);
        assert!(report.eager_tools.iter().any(|t| t.name == "Bash"));
        assert!(
            report
                .deferred_tools
                .iter()
                .any(|t| t.name == "ReadTranscript")
        );
        assert!(
            report
                .dynamic_turn1_layers
                .iter()
                .any(|l| l.name == "utc_date_tag")
        );
        assert_eq!(
            report.total_turn1_tokens,
            report.static_prefix_tokens + report.dynamic_turn1_tokens
        );
    }

    #[tokio::test]
    async fn prompt_inspect_never_spawns_mcp_servers_and_supports_native_web_mode() {
        let tmp = std::env::temp_dir().join(format!(
            "carnot-prompt-inspect-offline-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let sentinel = tmp.join("mcp-spawned.sentinel");
        let mcp_cfg = tmp.join("mcp.json");
        let cfg_json = serde_json::json!({
            "mcpServers": {
                "probe": {
                    "command": "sh",
                    "args": ["-c", format!("touch {}", sentinel.display())]
                }
            }
        });
        std::fs::write(&mcp_cfg, cfg_json.to_string()).expect("write mcp.json");

        let cassette = tmp.join("existing.cassette.jsonl");
        std::fs::write(&cassette, "DO_NOT_TRUNCATE\n").expect("write cassette");

        let cli = Cli::try_parse_from([
            "carnot",
            "--provider",
            "openai",
            "--web",
            "--web-mode",
            "native",
            "--record",
            cassette.to_str().expect("utf8 cassette"),
            "--mcp-config",
            mcp_cfg.to_str().expect("utf8 path"),
            "prompt",
            "--inspect",
        ])
        .expect("parse");
        let (agent, mcp) = build_agent_for_inspect(&cli, tmp.clone()).await.expect(
            "offline build with --provider openai --web-mode native (default model) must succeed",
        );
        let report = agent.inspect_prompt().await;
        mcp.shutdown_all().await;

        assert!(
            !sentinel.exists(),
            "prompt --inspect must never spawn configured MCP stdio servers"
        );
        assert_eq!(
            std::fs::read_to_string(&cassette).expect("read cassette"),
            "DO_NOT_TRUNCATE\n",
            "prompt --inspect must never truncate an existing --record cassette"
        );
        assert_ne!(report.prefix_hash, "");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
