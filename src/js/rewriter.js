/**
 * Rewriter — re-translates Soniox SOURCE transcripts through any OpenAI-compatible
 * LLM (OpenAI, DeepSeek, Gemini, Ollama, custom base URL...), independent of the
 * Soniox translation shown in the left column.
 *
 * Design (adapted from VideoCaptioner's llm_translator, tuned for realtime):
 * - HTTP goes through the Rust `llm_rewrite` command — keeps the CSP host
 *   allowlist intact and dodges CORS (most providers don't allow browser calls).
 * - Micro-batching: segments buffer until FLUSH_MAX_ITEMS or FLUSH_DELAY_MS.
 * - Payload is a JSON object keyed by segment id; the model must return the same
 *   keys. One corrective round on key mismatch, then per-segment error fallback.
 * - Results attach by segment id, never FIFO — out-of-order responses are safe.
 * - Rolling context of recent pairs keeps terminology consistent across batches.
 */

const { invoke } = window.__TAURI__.core;

const FLUSH_MAX_ITEMS = 3;      // send at most this many segments per request
const FLUSH_DELAY_MS = 800;     // ...or after this long since the first buffered one
const MAX_INFLIGHT = 2;         // concurrent LLM requests
const MAX_QUEUED_SEGMENTS = 20; // waiting-room cap (drop-oldest beyond this)
const ROLLING_PAIRS = 5;        // recent (source → rewrite) pairs fed back as context
const MAX_CONSECUTIVE_ERRORS = 3;

// Prompt-friendly names for the target_language codes offered in Settings.
const LANG_NAMES = {
    vi: 'Vietnamese', en: 'English', ja: 'Japanese', ko: 'Korean',
    zh: 'Chinese', fr: 'French', de: 'German', es: 'Spanish',
    th: 'Thai', id: 'Indonesian', pt: 'Portuguese', ru: 'Russian',
};

export class Rewriter {
    constructor() {
        this.enabled = false;
        this._cfg = null;

        this._buffer = [];        // [{id, text}] not yet flushed
        this._flushTimer = null;
        this._waitingBatches = []; // flushed batches waiting for an inflight slot
        this._inflight = 0;
        this._recentPairs = [];   // [{src, dst}]
        this._consecutiveErrors = 0;
        // Bumped on disable/abort — any response from an older generation is stale
        // and must not touch the UI.
        this._generation = 0;

        // Callbacks
        this.onRewrite = null;      // (segmentId, text) => {}
        this.onRewriteError = null; // (segmentId) => {}
        this.onFatal = null;        // (message) => {} — caller should toggle off
    }

    /**
     * (Re)configure from settings. Safe to call while enabled — applies to the
     * next request. `terms` = [{source, target}], `generalContext` = [{key, value}].
     */
    configure({ baseUrl, apiKey, model, targetLanguage, terms, generalContext, promptExtra }) {
        this._cfg = {
            baseUrl: (baseUrl || '').trim(),
            apiKey: (apiKey || '').trim(),
            model: (model || '').trim(),
            targetLanguage: targetLanguage || 'vi',
            terms: terms || [],
            generalContext: generalContext || [],
            promptExtra: (promptExtra || '').trim(),
        };
    }

    get isConfigured() {
        return !!(this._cfg && this._cfg.baseUrl && this._cfg.model && this._cfg.apiKey);
    }

    enable() {
        this.enabled = true;
        this._consecutiveErrors = 0;
    }

    /** Disable and drop everything pending; late responses are discarded. */
    disable() {
        this.enabled = false;
        this._generation++;
        this._buffer = [];
        this._waitingBatches = [];
        this._recentPairs = [];
        if (this._flushTimer) {
            clearTimeout(this._flushTimer);
            this._flushTimer = null;
        }
    }

    /** Queue one finalized source segment for re-translation. */
    push(segmentId, text) {
        if (!this.enabled || !this.isConfigured || !text?.trim()) return;

        this._buffer.push({ id: segmentId, text: text.trim() });
        if (this._buffer.length >= FLUSH_MAX_ITEMS) {
            this._flush();
        } else if (!this._flushTimer) {
            this._flushTimer = setTimeout(() => this._flush(), FLUSH_DELAY_MS);
        }
    }

    _flush() {
        if (this._flushTimer) {
            clearTimeout(this._flushTimer);
            this._flushTimer = null;
        }
        if (this._buffer.length === 0) return;
        const batch = this._buffer;
        this._buffer = [];

        if (this._inflight >= MAX_INFLIGHT) {
            this._waitingBatches.push(batch);
            // Cap the waiting room: drop oldest segments beyond the limit so a
            // slow provider can't grow an unbounded backlog of stale lines.
            let total = this._waitingBatches.reduce((n, b) => n + b.length, 0);
            while (total > MAX_QUEUED_SEGMENTS && this._waitingBatches.length > 1) {
                const dropped = this._waitingBatches.shift();
                total -= dropped.length;
                dropped.forEach(s => this.onRewriteError?.(s.id));
                console.warn('[Rewriter] Backlog full — dropped', dropped.length, 'segment(s)');
            }
            return;
        }
        this._run(batch);
    }

    _next() {
        if (this._waitingBatches.length > 0 && this._inflight < MAX_INFLIGHT) {
            this._run(this._waitingBatches.shift());
        }
    }

    async _run(batch) {
        this._inflight++;
        const gen = this._generation;
        try {
            const payload = {};
            for (const seg of batch) payload[String(seg.id)] = seg.text;
            const wantedKeys = Object.keys(payload);

            let result = this._parseLoose(await this._call(JSON.stringify(payload)));

            // Validate: response keys must cover the request keys. One corrective
            // round (VideoCaptioner allows 3; realtime can't wait that long).
            if (!this._covers(result, wantedKeys)) {
                const missing = wantedKeys.filter(k => !(result && typeof result === 'object' && k in result));
                const retryContent =
                    `${JSON.stringify(payload)}\n\n` +
                    `Your previous response was invalid or missed keys [${missing.join(', ')}]. ` +
                    `Respond with ONLY a valid JSON object containing ALL ${wantedKeys.length} keys shown above.`;
                result = this._parseLoose(await this._call(retryContent));
            }

            if (gen !== this._generation) return; // disabled while in flight

            for (const seg of batch) {
                const text = result && typeof result === 'object' ? result[String(seg.id)] : null;
                if (typeof text === 'string' && text.trim()) {
                    this.onRewrite?.(seg.id, text.trim());
                    this._recentPairs.push({ src: seg.text, dst: text.trim() });
                } else {
                    this.onRewriteError?.(seg.id);
                }
            }
            while (this._recentPairs.length > ROLLING_PAIRS) this._recentPairs.shift();
            this._consecutiveErrors = 0;
        } catch (err) {
            if (gen !== this._generation) return;
            console.error('[Rewriter] Batch failed:', err);
            batch.forEach(s => this.onRewriteError?.(s.id));
            this._consecutiveErrors++;
            if (this._consecutiveErrors >= MAX_CONSECUTIVE_ERRORS) {
                this.onFatal?.(String(err));
            }
        } finally {
            this._inflight--;
            this._next();
        }
    }

    _call(userContent) {
        return invoke('llm_rewrite', {
            baseUrl: this._cfg.baseUrl,
            apiKey: this._cfg.apiKey,
            model: this._cfg.model,
            systemPrompt: this._systemPrompt(),
            userContent,
        });
    }

    _systemPrompt() {
        const cfg = this._cfg;
        const langName = LANG_NAMES[cfg.targetLanguage] || cfg.targetLanguage;
        const lines = [
            `You are a professional real-time interpreter. Translate each value of the JSON object you receive into ${langName}.`,
            'Rules:',
            '- Respond with ONLY a JSON object using EXACTLY the same keys as the input — no extra text, no code fences.',
            '- One-to-one: never merge, split, drop, or add entries.',
            '- Values are live speech transcripts: translate naturally and idiomatically; keep names, numbers and units accurate.',
            '- If a value is unintelligible noise, return it unchanged.',
        ];
        if (cfg.terms.length > 0) {
            const glossary = cfg.terms
                .filter(t => t.source && t.target)
                .map(t => `  "${t.source}" -> "${t.target}"`)
                .join('\n');
            if (glossary) lines.push('Glossary (always use these renderings):\n' + glossary);
        }
        if (cfg.generalContext.length > 0) {
            const ctx = cfg.generalContext
                .filter(g => g.key && g.value)
                .map(g => `  ${g.key}: ${g.value}`)
                .join('\n');
            if (ctx) lines.push('Context about this conversation:\n' + ctx);
        }
        if (this._recentPairs.length > 0) {
            const recent = this._recentPairs
                .map(p => `  "${p.src}" -> "${p.dst}"`)
                .join('\n');
            lines.push('Recent lines already translated (stay consistent with them):\n' + recent);
        }
        if (cfg.promptExtra) {
            lines.push('Additional instructions:\n' + cfg.promptExtra);
        }
        return lines.join('\n\n');
    }

    /**
     * Tolerant JSON parse: models love ```json fences and stray prose. Extract
     * the outermost {...} before parsing; returns null when hopeless.
     */
    _parseLoose(text) {
        if (typeof text !== 'string') return null;
        let t = text.trim();
        const fence = t.match(/```(?:json)?\s*([\s\S]*?)```/);
        if (fence) t = fence[1].trim();
        const start = t.indexOf('{');
        const end = t.lastIndexOf('}');
        if (start === -1 || end <= start) return null;
        try {
            return JSON.parse(t.slice(start, end + 1));
        } catch {
            return null;
        }
    }

    _covers(result, keys) {
        return result && typeof result === 'object' && keys.every(k => {
            const v = result[k];
            return typeof v === 'string' && v.trim();
        });
    }
}

// Singleton
export const rewriter = new Rewriter();
