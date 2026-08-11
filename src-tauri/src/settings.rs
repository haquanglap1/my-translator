use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

/// Translation term: source → target mapping for Soniox
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct TranslationTerm {
    pub source: String,
    pub target: String,
}

/// Custom context for Soniox — provides domain-specific hints
#[derive(Debug, Serialize, Deserialize, Clone, Default)]
#[serde(default)]
pub struct CustomContext {
    pub domain: Option<String>,
    pub translation_terms: Vec<TranslationTerm>,
}

/// App settings — persisted to JSON
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(default)]
pub struct Settings {
    /// Soniox API key
    pub soniox_api_key: String,
    /// OpenAI API key (for gpt-realtime-translate)
    pub openai_api_key: String,
    /// Alibaba Cloud DashScope API key (for Qwen LiveTranslate Flash)
    #[serde(default)]
    pub qwen_api_key: String,
    /// Source language: "auto" or ISO 639-1 code
    pub source_language: String,
    /// Target language: ISO 639-1 code
    pub target_language: String,
    /// Audio source: "system" | "microphone" | "both"
    pub audio_source: String,
    /// Overlay opacity: 0.0 - 1.0
    pub overlay_opacity: f64,
    /// Font size in px
    pub font_size: u32,
    /// Max transcript lines to display
    pub max_lines: u32,
    /// Whether to show original text alongside translation
    pub show_original: bool,
    /// Translation mode: "soniox" | "local" | "openai"
    pub translation_mode: String,
    /// Translation direction: "one_way" (→ target_language) | "two_way" (A ↔ B).
    /// The Rewrite router reads this to decide which lines are already in the
    /// target language and must be left alone, so it has to survive a restart.
    #[serde(default = "default_translation_type")]
    pub translation_type: String,
    /// Two-way mode: first conversation language (ISO 639-1)
    #[serde(default = "default_language_a")]
    pub language_a: String,
    /// Two-way mode: second conversation language (ISO 639-1)
    #[serde(default = "default_language_b")]
    pub language_b: String,
    /// Soniox: restrict recognition to the configured language hints
    #[serde(default)]
    pub language_hints_strict: bool,
    /// Soniox: max endpoint delay in ms before a segment is finalized
    #[serde(default = "default_endpoint_delay")]
    pub endpoint_delay: u32,
    /// Optional custom context for better transcription
    pub custom_context: Option<CustomContext>,
    /// ElevenLabs API key for TTS narration
    pub elevenlabs_api_key: String,
    /// Whether TTS narration is enabled
    pub tts_enabled: bool,
    /// TTS provider: "edge" | "microsoft" | "google-free" | "tiktok" | "google" | "elevenlabs"
    pub tts_provider: String,
    /// ElevenLabs voice ID
    pub tts_voice_id: String,
    /// TTS speed multiplier (Web Speech)
    pub tts_speed: f64,
    /// Edge TTS voice name
    pub edge_tts_voice: String,
    /// Edge TTS speed percentage
    pub edge_tts_speed: i32,
    /// Auto-read new translations aloud
    pub tts_auto_read: bool,
    /// Google Cloud TTS API key
    pub google_tts_api_key: String,
    /// Google TTS voice name
    pub google_tts_voice: String,
    /// Google TTS speaking rate
    pub google_tts_speed: f64,
    /// Microsoft v2 (Edge endpoint, dynamic voice list) selected voice
    pub microsoft_v2_voice: String,
    /// Microsoft v2 speed percentage (reuses edge synth)
    pub microsoft_v2_speed: i32,
    /// Google Free (android-tts) language token, e.g. "vi-VN" | "en-US"
    pub google_free_voice: String,
    /// Optional user Google API key for Google Free. When set, overrides the build-time
    /// GOOGLE_FREE_TTS_KEY. Empty → fall back to the build-time key (if any).
    #[serde(default)]
    pub google_free_api_key: String,
    /// Google Free client-side playback speed (endpoint has no rate param). 1.0 = normal.
    #[serde(default = "default_local_tts_speed")]
    pub google_free_speed: f32,
    /// TikTok TTS speaker code, e.g. "BV074_streaming"
    pub tiktok_voice: String,
    /// TikTok client-side playback speed (endpoint has no rate param). 1.0 = normal.
    #[serde(default = "default_local_tts_speed")]
    pub tiktok_speed: f32,
    /// TikTok sessionid cookie (user-supplied; required by the endpoint)
    pub tiktok_session_id: String,
    /// Local offline (Piper/sherpa-onnx) selected voice id, e.g. "vi_VN-vais1000-medium"
    #[serde(default)]
    pub local_tts_voice: String,
    /// Local offline TTS speed (1.0 = normal). Piper length-scale is applied inversely.
    #[serde(default = "default_local_tts_speed")]
    pub local_tts_speed: f32,
    /// Folder where local TTS models are stored; empty = default app-data location.
    #[serde(default)]
    pub local_tts_models_dir: String,
    /// OpenAI Realtime: when true server generates translated audio.
    /// Default false — speaker → mic feedback loop on shared devices.
    #[serde(default)]
    pub openai_audio_output: bool,
    /// Rewrite (LLM re-translation): provider preset id, "openai" | "custom" (more later)
    #[serde(default = "default_rewrite_provider")]
    pub rewrite_provider: String,
    /// Rewrite: OpenAI-compatible base URL incl. path (e.g. https://api.openai.com/v1)
    #[serde(default = "default_rewrite_base_url")]
    pub rewrite_base_url: String,
    /// Rewrite: API key for the configured endpoint (empty = fall back to openai_api_key
    /// when the base URL is the OpenAI default)
    #[serde(default)]
    pub rewrite_api_key: String,
    /// Rewrite: model name passed to chat/completions
    #[serde(default = "default_rewrite_model")]
    pub rewrite_model: String,
    /// Rewrite: extra instructions appended to the system prompt
    #[serde(default)]
    pub rewrite_prompt: String,
    /// Rewrite: reflection mode — 3-stage translate/critique/refine in one call.
    /// Higher quality, slower and pricier; off by default for realtime.
    #[serde(default)]
    pub rewrite_reflection: bool,
    /// Rewrite: build a running conversation brief (topic/tone/glossary) and feed
    /// it to every batch — VideoCaptioner's global context, rebuilt periodically
    /// because live audio has no transcript to read up front. One extra cheap
    /// call every few minutes; on by default.
    #[serde(default = "default_true")]
    pub rewrite_auto_context: bool,
    /// Rewrite: max segments bundled into one LLM request (VideoCaptioner's
    /// batch_size, clamped smaller for realtime).
    #[serde(default = "default_rewrite_batch_size")]
    pub rewrite_batch_size: u32,
    /// Rewrite: concurrent LLM requests (VideoCaptioner's thread_num).
    #[serde(default = "default_rewrite_concurrency")]
    pub rewrite_concurrency: u32,
    /// Rewrite: per-provider saved config, so switching presets in Settings
    /// never loses an already-entered key/model. Keyed by provider id
    /// ("openai" | "deepseek" | "gemini" | "siliconcloud" | "ollama" |
    /// "lmstudio" | "custom"). The flat rewrite_* fields above always mirror
    /// the ACTIVE provider's values (what the rewriter actually reads).
    #[serde(default)]
    pub rewrite_configs: std::collections::HashMap<String, RewriteProviderConfig>,
}

/// One provider's saved Rewrite endpoint config (see Settings::rewrite_configs).
#[derive(Debug, Serialize, Deserialize, Clone, Default)]
#[serde(default)]
pub struct RewriteProviderConfig {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

fn default_rewrite_provider() -> String {
    "openai".to_string()
}
fn default_rewrite_base_url() -> String {
    "https://api.openai.com/v1".to_string()
}
fn default_rewrite_model() -> String {
    "gpt-4o-mini".to_string()
}
fn default_true() -> bool {
    true
}
fn default_translation_type() -> String {
    "one_way".to_string()
}
fn default_language_a() -> String {
    "ja".to_string()
}
fn default_language_b() -> String {
    "vi".to_string()
}
fn default_endpoint_delay() -> u32 {
    3000
}
fn default_rewrite_batch_size() -> u32 {
    5
}
fn default_rewrite_concurrency() -> u32 {
    3
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            soniox_api_key: String::new(),
            openai_api_key: String::new(),
            qwen_api_key: String::new(),
            source_language: "auto".to_string(),
            target_language: "vi".to_string(),
            audio_source: "system".to_string(),
            overlay_opacity: 0.85,
            font_size: 16,
            max_lines: 5,
            show_original: true,
            translation_mode: "soniox".to_string(),
            translation_type: default_translation_type(),
            language_a: default_language_a(),
            language_b: default_language_b(),
            language_hints_strict: false,
            endpoint_delay: default_endpoint_delay(),
            custom_context: None,
            elevenlabs_api_key: String::new(),
            tts_enabled: false,
            tts_provider: "edge".to_string(),
            tts_voice_id: "21m00Tcm4TlvDq8ikWAM".to_string(),
            tts_speed: 1.2,
            edge_tts_voice: "vi-VN-HoaiMyNeural".to_string(),
            edge_tts_speed: 50,
            tts_auto_read: true,
            google_tts_api_key: String::new(),
            google_tts_voice: "vi-VN-Chirp3-HD-Aoede".to_string(),
            google_tts_speed: 1.0,
            microsoft_v2_voice: "vi-VN-HoaiMyNeural".to_string(),
            microsoft_v2_speed: 20,
            google_free_voice: "vi-VN".to_string(),
            google_free_api_key: String::new(),
            google_free_speed: 1.0,
            tiktok_voice: "BV074_streaming".to_string(),
            tiktok_speed: 1.0,
            tiktok_session_id: String::new(),
            local_tts_voice: "vi_VN-vais1000-medium".to_string(),
            local_tts_speed: 1.0,
            local_tts_models_dir: String::new(),
            openai_audio_output: false,
            rewrite_provider: default_rewrite_provider(),
            rewrite_base_url: default_rewrite_base_url(),
            rewrite_api_key: String::new(),
            rewrite_model: default_rewrite_model(),
            rewrite_prompt: String::new(),
            rewrite_reflection: false,
            rewrite_auto_context: true,
            rewrite_batch_size: default_rewrite_batch_size(),
            rewrite_concurrency: default_rewrite_concurrency(),
            rewrite_configs: Default::default(),
        }
    }
}

/// Serde default for `local_tts_speed` (field-level default would give 0.0).
fn default_local_tts_speed() -> f32 {
    1.0
}

/// Get the settings file path
/// ~/Library/Application Support/com.personal.translator/settings.json
fn settings_path() -> PathBuf {
    let mut path = dirs::config_dir().unwrap_or_else(|| PathBuf::from("."));
    path.push("com.personal.translator");
    path.push("settings.json");
    path
}

impl Settings {
    /// Load settings from disk, or return defaults
    pub fn load() -> Self {
        let path = settings_path();
        if path.exists() {
            match fs::read_to_string(&path) {
                Ok(content) => serde_json::from_str(&content).unwrap_or_default(),
                Err(_) => Self::default(),
            }
        } else {
            Self::default()
        }
    }

    /// Save settings to disk
    pub fn save(&self) -> Result<(), String> {
        let path = settings_path();

        // Ensure parent directory exists
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create config dir: {}", e))?;
        }

        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize: {}", e))?;

        fs::write(&path, json).map_err(|e| format!("Failed to write settings: {}", e))?;

        Ok(())
    }
}

/// Thread-safe settings state managed by Tauri
pub struct SettingsState(pub Mutex<Settings>);
