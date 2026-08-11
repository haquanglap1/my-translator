/// LLM Rewrite — translate Soniox source transcripts through any OpenAI-compatible
/// chat-completions endpoint (OpenAI, DeepSeek, Gemini, Ollama, LM Studio, custom...).
///
/// The HTTP call lives in Rust rather than the webview for two reasons:
/// - CSP: `connect-src` is a fixed host allowlist; "any provider" means arbitrary
///   user-configured hosts, which would force the wildcard back open.
/// - CORS: most OpenAI-compatible endpoints don't send CORS headers, so a webview
///   fetch would be blocked; reqwest is not subject to CORS.
use std::sync::OnceLock;
use std::time::Duration;

/// Dedicated client: LLM completions are slower than the TTS calls served by
/// `http_client::shared()` (10s) — local Ollama models especially. 30s cap so a
/// hung request still can't wedge the frontend queue for long.
static LLM_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

fn client() -> &'static reqwest::Client {
    LLM_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .expect("failed to build LLM reqwest client")
    })
}

/// Join `{base_url}/chat/completions`, tolerating a trailing slash. The frontend
/// sends the full base including any provider-specific path (`/v1`, Gemini's
/// `/v1beta/openai/`, ...) — nothing is appended beyond the endpoint segment.
fn completions_url(base_url: &str) -> Result<String, String> {
    let base = base_url.trim().trim_end_matches('/');
    if !base.starts_with("http://") && !base.starts_with("https://") {
        return Err("Base URL must start with http:// or https://".into());
    }
    Ok(format!("{base}/chat/completions"))
}

/// Map an HTTP status + body to a message the settings UI can show as-is.
fn friendly_status_error(status: u16, body: &str) -> String {
    // Providers put the useful reason in {"error":{"message":...}} — surface it.
    let detail = serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| {
            v.pointer("/error/message")
                .or(v.pointer("/message"))
                .and_then(|m| m.as_str().map(String::from))
        })
        .unwrap_or_default();
    let hint = match status {
        401 | 403 => "invalid API key?",
        404 => "wrong base URL or model name?",
        429 => "rate limited / out of quota",
        500..=599 => "provider-side error",
        _ => "",
    };
    let mut msg = format!("HTTP {status}");
    if !hint.is_empty() {
        msg = format!("{msg} ({hint})");
    }
    if !detail.is_empty() {
        // Cap so a huge provider payload can't flood a toast.
        let detail: String = detail.chars().take(200).collect();
        msg = format!("{msg}: {detail}");
    }
    msg
}

async fn chat_completion(
    base_url: &str,
    api_key: &str,
    model: &str,
    messages: serde_json::Value,
    temperature: f64,
) -> Result<String, String> {
    let url = completions_url(base_url)?;
    let body = serde_json::json!({
        "model": model,
        "messages": messages,
        "temperature": temperature,
    })
    .to_string();

    let api_key = api_key.trim();
    // Never let the key surface in errors/logs, wherever it came from.
    let redact = |s: &str| {
        if api_key.is_empty() {
            s.to_string()
        } else {
            s.replace(api_key, "***")
        }
    };

    let send = || {
        client()
            .post(&url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(reqwest::header::AUTHORIZATION, format!("Bearer {api_key}"))
            .body(body.clone())
            .send()
    };

    let mut resp = send()
        .await
        .map_err(|e| format!("LLM request failed: {}", redact(&e.to_string())))?;

    // One bounded retry on 429 — realtime can't afford long exponential backoff.
    if resp.status().as_u16() == 429 {
        tokio::time::sleep(Duration::from_secs(2)).await;
        resp = send()
            .await
            .map_err(|e| format!("LLM retry failed: {}", redact(&e.to_string())))?;
    }

    let status = resp.status().as_u16();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("LLM read failed: {}", redact(&e.to_string())))?;

    if !(200..300).contains(&status) {
        return Err(redact(&friendly_status_error(status, &text)));
    }

    let parsed: serde_json::Value = serde_json::from_str(&text)
        .map_err(|_| "LLM returned non-JSON response (wrong base URL?)".to_string())?;
    parsed
        .pointer("/choices/0/message/content")
        .and_then(|c| c.as_str())
        .map(String::from)
        .ok_or_else(|| "LLM response has no choices[0].message.content".to_string())
}

/// One turn of an OpenAI-style conversation.
#[derive(serde::Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Run one chat completion over a full message list. Returns the raw assistant
/// message content; the frontend owns prompt construction and JSON parsing.
///
/// The whole conversation crosses the bridge (not just system+user) because the
/// batch translator runs VideoCaptioner's agent loop: when a reply misses keys,
/// the model's own broken answer is replayed back as an `assistant` turn next to
/// the correction request, which fixes it far more reliably than re-asking cold.
#[tauri::command]
pub async fn llm_chat(
    base_url: String,
    api_key: String,
    model: String,
    messages: Vec<ChatMessage>,
    temperature: Option<f64>,
) -> Result<String, String> {
    if messages.iter().all(|m| m.content.trim().is_empty()) {
        return Err("Empty content".into());
    }
    let payload = serde_json::Value::Array(
        messages
            .iter()
            .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
            .collect(),
    );
    // Low temperature by default: translation wants stability over variety.
    chat_completion(
        &base_url,
        &api_key,
        &model,
        payload,
        temperature.unwrap_or(0.3),
    )
    .await
}

/// Settings "Test" button: one minimal round-trip that validates base URL, key,
/// and model name in a single call. Ok(reply) proves the full path works.
#[tauri::command]
pub async fn llm_test_connection(
    base_url: String,
    api_key: String,
    model: String,
) -> Result<String, String> {
    let messages = serde_json::json!([
        { "role": "user", "content": "Reply with exactly: OK" },
    ]);
    chat_completion(&base_url, &api_key, &model, messages, 0.0).await
}

/// Chat-capable models are the target — filter out obvious non-text ids
/// (VideoCaptioner's blocklist approach; ids are provider-defined free text).
const NON_TEXT_MODEL_MARKERS: &[&str] = &[
    "tts", "transcribe", "whisper", "audio", "realtime", "embedding", "embed", "vision",
    "image", "dall-e", "moderation", "search", "rerank",
];

/// Populate the model picker: GET {base_url}/models. Best-effort — errors are
/// returned so the UI can fall back to manual entry.
#[tauri::command]
pub async fn llm_list_models(base_url: String, api_key: String) -> Result<Vec<String>, String> {
    let base = base_url.trim().trim_end_matches('/');
    if !base.starts_with("http://") && !base.starts_with("https://") {
        return Err("Base URL must start with http:// or https://".into());
    }
    let api_key = api_key.trim();
    let redact = |s: &str| {
        if api_key.is_empty() {
            s.to_string()
        } else {
            s.replace(api_key, "***")
        }
    };

    let resp = client()
        .get(format!("{base}/models"))
        .header(reqwest::header::AUTHORIZATION, format!("Bearer {api_key}"))
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .map_err(|e| format!("Model list failed: {}", redact(&e.to_string())))?;

    let status = resp.status().as_u16();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("Model list read failed: {}", redact(&e.to_string())))?;
    if !(200..300).contains(&status) {
        return Err(redact(&friendly_status_error(status, &text)));
    }

    let parsed: serde_json::Value =
        serde_json::from_str(&text).map_err(|_| "Model list: non-JSON response".to_string())?;
    let mut models: Vec<String> = parsed
        .pointer("/data")
        .and_then(|d| d.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.pointer("/id").and_then(|i| i.as_str()))
                .filter(|id| {
                    let lower = id.to_lowercase();
                    !NON_TEXT_MODEL_MARKERS.iter().any(|mark| lower.contains(mark))
                })
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();
    models.sort();
    models.dedup();
    Ok(models)
}
