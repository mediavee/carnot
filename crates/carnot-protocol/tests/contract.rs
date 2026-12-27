use carnot_ext::Module;
use carnot_protocol::host_ext::{HostRegistration, HostRpcBridge, HostRpcModule};
use serde_json::Value;
use std::sync::Arc;
use tokio::sync::Mutex;

#[test]
fn host_contract_fixtures_match_protocol_schema() {
    let raw = include_str!("host_contract_fixtures.json");
    let root: Value = serde_json::from_str(raw).expect("valid contract fixture JSON");
    let hooks = root["hooks"].as_object().expect("hooks object");

    let reg: HostRegistration = serde_json::from_value(hooks["host/register"]["request"].clone())
        .expect("HostRegistration");
    assert_eq!(reg.tools.len(), 1);
    assert_eq!(reg.tools[0].name, "echo_tool");
    assert!(reg.hooks.iter().any(|h| h == "gate"));
    assert_eq!(reg.compaction_focus, None);

    let mut with_before_compact = hooks["host/register"]["request"].clone();
    with_before_compact["hooks"] = serde_json::json!(["gate", "before_compact"]);
    let reg_legacy: HostRegistration = serde_json::from_value(with_before_compact.clone())
        .expect("HostRegistration without compaction_focus");
    let bridge = Arc::new(HostRpcBridge::new(
        Arc::new(Mutex::new(tokio::io::stdout())),
        std::time::Duration::from_secs(1),
    ));
    let legacy_mod = HostRpcModule::from_registration(reg_legacy, Arc::clone(&bridge));
    assert_eq!(legacy_mod.static_compaction_focus(), None);
    assert!(
        legacy_mod.has_dynamic_compaction_focus(),
        "before_compact without compaction_focus must be treated as dynamic"
    );

    let mut with_focus = with_before_compact.clone();
    with_focus["compaction_focus"] = Value::String("  Keep thread notes  ".into());
    let reg_focus: HostRegistration =
        serde_json::from_value(with_focus).expect("HostRegistration with compaction_focus");
    let module = HostRpcModule::from_registration(reg_focus, Arc::clone(&bridge));
    assert_eq!(module.static_compaction_focus(), Some("Keep thread notes"));
    assert!(!module.has_dynamic_compaction_focus());

    let mut with_empty_focus = with_before_compact;
    with_empty_focus["compaction_focus"] = Value::String(String::new());
    let reg_empty: HostRegistration = serde_json::from_value(with_empty_focus)
        .expect("HostRegistration with empty compaction_focus");
    let empty_mod = HostRpcModule::from_registration(reg_empty, bridge);
    assert_eq!(empty_mod.static_compaction_focus(), None);
    assert!(!empty_mod.has_dynamic_compaction_focus());

    assert_eq!(hooks["host/gate"]["request"]["call_id"], "call-1");
    assert_eq!(hooks["host/gate"]["allow_response"]["decision"], "allow");
    assert_eq!(hooks["host/gate"]["deny_response"]["decision"], "deny");

    assert_eq!(hooks["host/tool_call"]["request"]["call_id"], "call-1");
    assert_eq!(hooks["host/tool_call"]["request"]["name"], "echo_tool");
    assert!(hooks["host/tool_call"]["ok_response"]["content"].is_array());

    assert!(hooks["host/before_prompt"]["response"]["injections"].is_array());
    assert_eq!(
        hooks["host/turn_end"]["continue_run_response"]["action"],
        "continue_run"
    );
    assert_eq!(
        hooks["host/before_compact"]["focus_response"]["action"],
        "add_focus"
    );
    assert_eq!(
        hooks["host/before_compact"]["cancel_response"]["action"],
        "cancel"
    );
}
