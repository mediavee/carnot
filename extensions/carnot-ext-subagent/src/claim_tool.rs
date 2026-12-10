//! Cooperative atomic resource-claim tool (`FleetClaim`) shared identically by coordinator & workers.
//!
//! Registered with `defer_loading: true` (0 eager prefix tokens) and identical schema on both
//! coordinator and forked workers so `prefix_hash` stays 100% byte-identical for cache-warm forks.

use crate::FleetRef;
use crate::fleet::{DEFAULT_CLAIM_TTL_SECS, MAX_CLAIM_TTL_SECS};
use carnot_core::{Result, ToolEffects, ToolOutput, ToolSpec};
use carnot_tools::{BoxFuture, Tool};
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

pub(crate) const FLEET_CLAIM_TOOL_NAME: &str = "FleetClaim";

/// Cooperative atomic resource lock tool (`claim` / `release` / `list`) backed by `Fleet`.
#[derive(Debug)]
pub(crate) struct FleetClaimTool {
    /// `None` on coordinator; `Some((unique_owner_id, display_label))` inside a worker run.
    pub(crate) owner: Option<(String, String)>,
    pub(crate) fleet: FleetRef,
}

impl FleetClaimTool {
    fn effective_owner(&self) -> (&str, &str) {
        match self.owner {
            Some((ref id, ref label)) => (id.as_str(), label.as_str()),
            None => ("coordinator", "coordinator"),
        }
    }
}

impl Tool for FleetClaimTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: FLEET_CLAIM_TOOL_NAME.into(),
            description: "Acquire, renew, release, or list cooperative TTL resource claims across fleet workers (files, ports, shards) to prevent parallel collisions.".into(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["claim", "release", "list"] },
                    "key": { "type": "string", "description": "Resource identifier (required for claim/release)" },
                    "ttl_secs": { "type": "integer", "description": "Lease TTL in seconds (1..=3600, default 300)" },
                    "note": { "type": "string", "description": "Short reason/context for the claim" },
                    "force": { "type": "boolean", "description": "Coordinator-only: force-release another owner's claim" }
                }
            }),
            defer_loading: true,
        }
    }

    fn effects(&self, input: &Value) -> ToolEffects {
        let action = input.get("action").and_then(Value::as_str).unwrap_or("");
        if action == "list" {
            return ToolEffects::global_read_no_eager();
        }
        let key = input
            .get("key")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("unknown");
        ToolEffects::write_path(PathBuf::from(format!("fleet-claim:{key}")))
    }

    fn execute(
        &self,
        input: Value,
        _cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<ToolOutput>> {
        Box::pin(async move {
            let Some(fleet) = self.fleet.upgrade() else {
                return Ok(ToolOutput::err_text(
                    "Fleet coordinator is no longer active.",
                ));
            };
            let action = input
                .get("action")
                .and_then(Value::as_str)
                .map_or("", str::trim);
            let (owner_id, owner_label) = self.effective_owner();

            match action {
                "list" => {
                    let claims = fleet.list_claims();
                    if claims.is_empty() {
                        return Ok(ToolOutput::ok_text("No active fleet resource claims."));
                    }
                    let mut out = format!("[fleet-claims active={}]\n", claims.len());
                    for (key, holder, rem_secs, note) in claims {
                        match note {
                            Some(n) => {
                                let _ = writeln!(
                                    out,
                                    "- `{key}` owner=`{holder}` expires_in={rem_secs}s ({n})"
                                );
                            }
                            None => {
                                let _ = writeln!(
                                    out,
                                    "- `{key}` owner=`{holder}` expires_in={rem_secs}s"
                                );
                            }
                        }
                    }
                    Ok(ToolOutput::ok_text(out.trim_end().to_string()))
                }
                "claim" => {
                    let Some(key) = input
                        .get("key")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        return Ok(ToolOutput::err_text(
                            "FleetClaim `claim` requires a non-empty `key`",
                        ));
                    };
                    let ttl_secs = match input.get("ttl_secs") {
                        None | Some(Value::Null) => DEFAULT_CLAIM_TTL_SECS,
                        Some(v) => match v.as_u64() {
                            Some(n) if (1..=MAX_CLAIM_TTL_SECS).contains(&n) => n,
                            _ => {
                                return Ok(ToolOutput::err_text(format!(
                                    "FleetClaim `ttl_secs` must be an integer between 1 and {MAX_CLAIM_TTL_SECS}"
                                )));
                            }
                        },
                    };
                    let note = input
                        .get("note")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);

                    match fleet.claim_resource(
                        key,
                        owner_id,
                        owner_label,
                        Duration::from_secs(ttl_secs),
                        note,
                    ) {
                        Ok(claim) => Ok(ToolOutput::ok_text(format!(
                            "Claimed `{}` for `{}` (ttl={}s).",
                            claim.key, claim.owner, ttl_secs
                        ))),
                        Err(msg) => Ok(ToolOutput::err_text(msg)),
                    }
                }
                "release" => {
                    let Some(key) = input
                        .get("key")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        return Ok(ToolOutput::err_text(
                            "FleetClaim `release` requires a non-empty `key`",
                        ));
                    };
                    let want_force = input.get("force").and_then(Value::as_bool).unwrap_or(false);
                    // Workers can NEVER force-release another owner's claim.
                    let allow_force = want_force && self.owner.is_none();
                    match fleet.release_resource(key, owner_id, allow_force) {
                        Ok(true) => Ok(ToolOutput::ok_text(format!("Released claim `{key}`."))),
                        Ok(false) => Ok(ToolOutput::ok_text(format!(
                            "No active claim found for `{key}`."
                        ))),
                        Err(msg) => Ok(ToolOutput::err_text(msg)),
                    }
                }
                _ => Ok(ToolOutput::err_text(
                    "FleetClaim `action` must be one of: claim, release, list",
                )),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fleet::Fleet;
    use std::sync::Arc;

    #[tokio::test]
    async fn fleet_claim_tool_enforces_worker_non_force_and_coordinator_override() {
        let fleet = Arc::new(Fleet::new(None));
        let coord = FleetClaimTool {
            owner: None,
            fleet: FleetRef::Strong(Arc::clone(&fleet)),
        };
        let w1 = FleetClaimTool {
            owner: Some((fleet.next_claim_owner_id("worker-1"), "worker-1".into())),
            fleet: FleetRef::Weak(Arc::downgrade(&fleet)),
        };
        let w2 = FleetClaimTool {
            owner: Some((fleet.next_claim_owner_id("worker-2"), "worker-2".into())),
            fleet: FleetRef::Weak(Arc::downgrade(&fleet)),
        };

        assert_eq!(coord.spec().input_schema, w1.spec().input_schema);
        assert!(coord.spec().defer_loading);

        let r1 = w1
            .execute(
                json!({"action": "claim", "key": "file:lib.rs", "ttl_secs": 120, "note": "refactor"}),
                CancellationToken::new(),
            )
            .await
            .expect("claim");
        assert!(!r1.is_error, "{:?}", r1.blocks);

        // Worker-2 cannot force-release worker-1's claim.
        let denied = w2
            .execute(
                json!({"action": "release", "key": "file:lib.rs", "force": true}),
                CancellationToken::new(),
            )
            .await
            .expect("release");
        assert!(
            denied.is_error,
            "worker must not force-release another worker's claim"
        );

        // Coordinator can list and force-release.
        let listed = coord
            .execute(json!({"action": "list"}), CancellationToken::new())
            .await
            .expect("list");
        let list_txt = format!("{:?}", listed.blocks);
        assert!(list_txt.contains("file:lib.rs") && list_txt.contains("worker-1"));

        let forced = coord
            .execute(
                json!({"action": "release", "key": "file:lib.rs", "force": true}),
                CancellationToken::new(),
            )
            .await
            .expect("force release");
        assert!(!forced.is_error, "{:?}", forced.blocks);
    }
}
