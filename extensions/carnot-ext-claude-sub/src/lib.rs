//! Detached optional Claude Pro/Max subscription provider extension (`claude-sub`).
//!
//! Keeps `carnot-ai` and the official `anthropic` provider 100% pure API-key / gateway traffic
//! while allowing opt-in users (`--features ext-claude-sub` / `all-ext`) to authenticate against
//! Claude Pro/Max subscriptions via `carnot auth login claude-sub`, `ANTHROPIC_OAUTH_TOKEN`, or
//! opt-in reuse of an existing Claude Code sign-in (`--claude-code-credentials`).

mod credentials;
mod wire;

pub use credentials::{ClaudeCodeInspection, ClaudeCodeSource};
pub use wire::ClaudeSubWireHook;

use carnot_ai::Provider;
use carnot_ai::anthropic::AnthropicProvider;
use carnot_ai::catalog::{ProviderCatalog, ResolvedProviderSpec};
use carnot_ai::registry::{ApiAdapter, ProviderRegistry};
use carnot_core::Result;
use std::sync::Arc;

/// Canonical provider ID registered by this extension.
pub const PROVIDER_ID: &str = "claude-sub";
/// Wire protocol adapter ID registered on [`ProviderRegistry`].
pub const API_ID: &str = "anthropic-claude-sub";
/// Dynamic auth source scheme name matched by `{ "scheme": "custom", "name": "claude-code" }`.
pub const CLAUDE_CODE_AUTH_NAME: &str = "claude-code";

const CLAUDE_SUB_CATALOG_JSON: &str = r#"{
  "schema_version": 1,
  "providers": {
    "claude-sub": {
      "api": "anthropic-claude-sub",
      "aliases": ["claude-code", "claude-pro", "claude-max"],
      "description": "Claude Pro/Max subscription (detached opt-in extension: claude.ai OAuth PKCE or Claude Code credentials)",
      "base_url": "https://api.anthropic.com",
      "base_url_envs": ["ANTHROPIC_BASE_URL"],
      "default_model": "claude-sonnet-5-5",
      "auth_chain": [
        { "scheme": "bearer", "env": "ANTHROPIC_OAUTH_TOKEN" },
        { "scheme": "oauth", "profile": "claude-sub" },
        { "scheme": "custom", "name": "claude-code" }
      ],
      "oauth": {
        "flow": "pkce",
        "token_encoding": "json",
        "authorize_url": "https://claude.ai/oauth/authorize",
        "token_url": "https://platform.claude.com/v1/oauth/token",
        "client_id": "9d1c250a-e61b-44d9-88ed-5944d1962f5e",
        "scopes": [
          "org:create_api_key",
          "user:profile",
          "user:inference",
          "user:sessions:claude_code",
          "user:mcp_servers",
          "user:file_upload"
        ],
        "redirect_host": "localhost",
        "redirect_port": 53692,
        "callback_path": "/callback",
        "manual_redirect_uri": "https://platform.claude.com/oauth/code/callback",
        "send_state_on_exchange": true,
        "extra_auth_params": {
          "code": "true"
        }
      },
      "headers": {
        "anthropic-version": "2023-06-01"
      },
      "betas": [],
      "cache_diagnosis_beta": "cache-diagnosis-2026-04-07",
      "native_tool_search": true,
      "compat": {
        "supports_prompt_cache_key": false,
        "supports_eager_input_streaming": true,
        "requires_thinking_signature": true,
        "supports_native_web_search": true,
        "supports_native_web_fetch": true,
        "native_web_fetch_beta": "web-fetch-2025-09-10"
      }
    }
  }
}"#;

/// Wire-protocol adapter delegating HTTP/SSE transport to `carnot-ai`'s [`AnthropicProvider`]
/// with [`ClaudeSubWireHook`] attached.
#[derive(Debug, Default)]
pub struct ClaudeSubAdapter;

impl ApiAdapter for ClaudeSubAdapter {
    fn api_id(&self) -> &'static str {
        API_ID
    }

    fn build(&self, spec: &ResolvedProviderSpec) -> Result<Arc<dyn Provider>> {
        let mut spec = spec.clone();
        wire::normalize_subscription_auth(&mut spec);
        let p = AnthropicProvider::from_spec(spec).with_wire_hook(Arc::new(ClaudeSubWireHook));
        if tokio::runtime::Handle::try_current().is_ok() {
            p.spawn_prewarm();
        }
        Ok(Arc::new(p))
    }
}

/// Registers the `claude-sub` catalog entry (and optional opt-in [`ClaudeCodeSource`]) on `catalog`.
pub fn register_catalog(
    catalog: &mut ProviderCatalog,
    claude_code: Option<Arc<ClaudeCodeSource>>,
) -> Result<()> {
    catalog.merge_json(CLAUDE_SUB_CATALOG_JSON)?;
    if let Some(source) = claude_code {
        catalog.register_auth_source(source);
    }
    Ok(())
}

/// Registers both the `anthropic-claude-sub` wire adapter and `claude-sub` catalog entry on
/// `registry` so `--provider claude-sub` (or aliases `claude-code`, `claude-pro`, `claude-max`)
/// resolves cleanly without modifying the official `anthropic` provider.
pub fn register(
    registry: &mut ProviderRegistry,
    claude_code: Option<Arc<ClaudeCodeSource>>,
) -> Result<()> {
    registry.register_adapter(Arc::new(ClaudeSubAdapter));
    register_catalog(registry.catalog_mut(), claude_code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use carnot_ai::catalog::AuthScheme;
    use carnot_ai::{ProviderRequest, StreamEvent};
    use carnot_core::{CacheTtl, Message, NativeWebConfig, ReasoningEffort, ToolSpec};
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio_util::sync::CancellationToken;

    #[test]
    fn register_adds_detached_claude_sub_without_touching_anthropic() {
        let mut reg = ProviderRegistry::load_default(&[]).expect("default registry");
        register(&mut reg, None).expect("register claude-sub");

        let (anth_id, anth) = reg
            .catalog()
            .find_provider("anthropic")
            .expect("anthropic exists");
        assert_eq!(anth_id, "anthropic", "canonical official anthropic id");
        assert_eq!(
            anth.api, "anthropic-messages",
            "anthropic uses official api"
        );
        assert!(
            anth.oauth.is_none(),
            "official anthropic has no claude.ai oauth"
        );

        let (sub_id, sub) = reg
            .catalog()
            .find_provider("claude-code")
            .expect("claude-code alias resolves to claude-sub");
        assert_eq!(sub_id, PROVIDER_ID, "alias resolves to claude-sub");
        assert_eq!(sub.api, API_ID, "claude-sub uses detached adapter");
        assert!(
            sub.oauth.is_some(),
            "claude-sub carries claude.ai oauth config"
        );
    }

    #[tokio::test]
    async fn claude_sub_stream_sends_subscription_headers_and_remaps_tool_names() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let addr = listener.local_addr().expect("addr");
        let sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_sub_1\",\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"Read\",\"input\":{}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"file_path\\\":\\\"a.rs\\\"}\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":8}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut buf = vec![0u8; 16_384];
            let n = sock.read(&mut buf).await.expect("read req");
            let raw = String::from_utf8_lossy(&buf[..n]).into_owned();
            let resp = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            sock.write_all(resp.as_bytes()).await.expect("write sse");
            raw
        });

        let tmp = std::env::temp_dir().join(format!(
            "carnot-ext-claude-sub-test-{}.json",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(
            &tmp,
            json!({
                "claudeAiOauth": {
                    "accessToken": "sk-ant-oat01-mock-access-token",
                    "refreshToken": "sk-ant-ort01-mock-refresh-token",
                    "expiresAt": 4_102_444_800_000_i64
                }
            })
            .to_string(),
        )
        .expect("write credentials");

        let cc = Arc::new(ClaudeCodeSource::from_credentials_file(&tmp));
        let mut reg = ProviderRegistry::load_default(&[]).expect("default registry");
        register(&mut reg, Some(cc)).expect("register claude-sub");

        let entry = reg
            .catalog_mut()
            .providers
            .get_mut(PROVIDER_ID)
            .expect("claude-sub entry");
        entry.base_url = format!("http://{addr}");
        entry.base_url_envs.clear();
        entry.auth_chain = vec![carnot_ai::catalog::AuthEntry {
            scheme: AuthScheme::Custom,
            name: Some(CLAUDE_CODE_AUTH_NAME.into()),
            env: None,
            header_name: None,
            query_param: None,
            profile: None,
            cmd: None,
        }];

        let spec = reg
            .catalog()
            .resolve_spec(PROVIDER_ID, Some("claude-sonnet-4-6"))
            .expect("resolve claude-sub spec");
        assert_eq!(
            spec.auth.source_label(),
            "claude-code:file",
            "must resolve through DynamicAuthSource"
        );
        let provider = ClaudeSubAdapter.build(&spec).expect("build provider");

        let req = ProviderRequest {
            model: "claude-sonnet-4-6".into(),
            static_system_prompt: "You are Carnot.".into(),
            tools: vec![ToolSpec {
                name: "read".into(),
                description: "Read a file".into(),
                input_schema: json!({"type": "object"}),
                defer_loading: false,
            }],
            prefix_hash: "p".into(),
            session_id: "s".into(),
            messages: vec![Arc::new(Message::user_text("Read a.rs"))],
            checkpoint_index: None,
            cache_ttl: CacheTtl::Short,
            effort: ReasoningEffort::Medium,
            max_output_tokens: 1024,
            skip_tail_cache_write: false,
            disable_tool_use: false,
            native_web: NativeWebConfig::default(),
            ephemeral_tail_notes: Vec::new(),
            diagnosis_session_id: None,
            sticky_turn_id: None,
        };

        let mut rx = provider
            .stream(req, CancellationToken::new())
            .await
            .expect("stream");
        let mut seen_tool_name = None;
        while let Some(ev) = rx.recv().await {
            if let StreamEvent::ToolCallReady { name, .. } = ev {
                seen_tool_name = Some(name);
            }
        }
        let raw_req = server.await.expect("server join");
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(
            seen_tool_name.as_deref(),
            Some("read"),
            "incoming Read must remap back to declared lowercase read"
        );
        assert!(
            raw_req.contains("authorization: Bearer sk-ant-oat01-mock-access-token")
                || raw_req.contains("Authorization: Bearer sk-ant-oat01-mock-access-token"),
            "must send Bearer token from ClaudeCodeSource: {raw_req}"
        );
        assert!(
            raw_req.contains(wire::CLAUDE_CODE_BETA) && raw_req.contains(wire::OAUTH_BETA),
            "must include subscription betas: {raw_req}"
        );
        assert!(
            raw_req.contains("x-anthropic-billing-header:")
                && raw_req.contains(wire::CLAUDE_CODE_IDENTITY),
            "must send billing header and identity block: {raw_req}"
        );
        assert!(
            raw_req.contains("\"name\":\"Read\""),
            "outgoing lowercase read must map to canonical Read: {raw_req}"
        );
    }
}
