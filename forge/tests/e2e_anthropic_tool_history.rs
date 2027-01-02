//! End-to-end HTTP test verifying that `POST /v1/messages` and `POST /v1/messages/count_tokens`
//! preserve Anthropic `tool_use` and `tool_result` history identically through Jinja rendering.

mod common;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use superalloy_forge::frontend::{ChatTemplate, NativeTokenizer};
use superalloy_forge::model::{ModelLoadConfig, NativeModel};
use superalloy_forge::runtime::{EngineConfig, EngineHandle};
use superalloy_forge::server::build_router;
use superalloy_ingot::VerifiedCore;
use tower::ServiceExt;

#[tokio::test]
async fn anthropic_messages_and_count_tokens_preserve_tool_history_identically() {
    let dir = common::temp_dir("anthropic_tool_history");
    let _cleanup = common::TempCleanup(dir.clone());
    let (path, trust, ns) = common::build_real_metal4_ingot(&dir, b"anthropic-tool-history");
    let core = VerifiedCore::open(path, &trust)
        .unwrap()
        .authorize(&ns, true)
        .unwrap();
    let model = NativeModel::load(
        &core,
        ModelLoadConfig {
            cache_dir: dir.join("cache"),
            ..Default::default()
        },
    )
    .unwrap();
    let tok = NativeTokenizer::byte_fallback(512, vec![256]);
    let tmpl = ChatTemplate::new(
        concat!(
            "{% for m in messages %}{{ m.role }}:{{ m.content }}",
            "{% for tc in m.tool_calls %}[{{ tc.id }}:{{ tc.function.name }}({{ tc.function.arguments.path }})]{% endfor %}",
            "{% if m.tool_call_id %}<{{ m.tool_call_id }}:{{ m.name }}>{% endif %}|",
            "{% endfor %}",
            "{% if add_generation_prompt %}assistant:{% endif %}"
        )
        .to_string(),
    )
    .unwrap();
    let engine = EngineHandle::start(model, tok, tmpl, None, EngineConfig::default()).unwrap();
    let app = build_router(engine.clone());

    for path_arg in ["a.txt", "nested/folder/a.txt"] {
        let payload = json!({
            "messages": [
                {"role": "user", "content": "Inspect."},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": path_arg}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": true, "content": "missing"},
                    {"type": "text", "text": "Retry."}
                ]}
            ],
            "max_tokens": 4
        });
        let expected_prompt = format!(
            "user:Inspect.|assistant:[toolu_1:read({path_arg})]|tool:[tool_error] missing<toolu_1:read>|user:Retry.|assistant:"
        );
        for route in ["/v1/messages/count_tokens", "/v1/messages"] {
            let req = Request::post(route)
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap();
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "route={route}");
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            let input_tokens = if route == "/v1/messages" {
                body["usage"]["input_tokens"].as_u64().unwrap()
            } else {
                body["input_tokens"].as_u64().unwrap()
            };
            assert_eq!(
                input_tokens as usize,
                expected_prompt.len(),
                "route={route} path={path_arg}"
            );
        }
    }

    engine.shutdown_drain();
}
