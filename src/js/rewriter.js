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

// Batch size and concurrency are user-configurable (Settings → Rewrite,
// VideoCaptioner's batch_size/thread_num) — these are the fallbacks/limits.
const DEFAULT_BATCH_SIZE = 5;   // segments bundled per request
const MAX_BATCH_SIZE = 10;
const DEFAULT_CONCURRENCY = 3;  // concurrent LLM requests
const MAX_CONCURRENCY = 8;
const FLUSH_DELAY_MS = 800;     // dispatch a short batch after this long anyway
const ROLLING_PAIRS = 5;        // recent (source → rewrite) pairs fed back as context
const MAX_CONSECUTIVE_ERRORS = 3;

// Prompt-friendly names for the target_language codes offered in Settings.
// Exported for the offline session rewriter, which builds its own prompts.
export const LANG_NAMES = {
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
     * `translationType` 'two_way' + languageA/B translates each line toward the
     * other language of the pair; default 'one_way' targets targetLanguage.
     * `reflection` switches to the 3-stage translate→critique→refine prompt.
     */
    configure({ baseUrl, apiKey, model, targetLanguage, terms, generalContext, promptExtra,
                reflection, translationType, languageA, languageB, batchSize, concurrency }) {
        const clamp = (v, lo, hi, dflt) => {
            const n = parseInt(v, 10);
            return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : dflt;
        };
        this._cfg = {
            baseUrl: (baseUrl || '').trim(),
            apiKey: (apiKey || '').trim(),
            model: (model || '').trim(),
            targetLanguage: targetLanguage || 'vi',
            terms: terms || [],
            generalContext: generalContext || [],
            promptExtra: (promptExtra || '').trim(),
            reflection: !!reflection,
            translationType: translationType || 'one_way',
            languageA: languageA || '',
            languageB: languageB || '',
            batchSize: clamp(batchSize, 1, MAX_BATCH_SIZE, DEFAULT_BATCH_SIZE),
            concurrency: clamp(concurrency, 1, MAX_CONCURRENCY, DEFAULT_CONCURRENCY),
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
        if (this._buffer.length >= this._cfg.batchSize) {
            this._flush();
        } else if (this._inflight === 0 && this._waitingBatches.length === 0 && this._buffer.length === 1) {
            // Idle pipeline: don't sit on a lone sentence for the full delay —
            // a short debounce only gathers what's said in the same breath.
            clearTimeout(this._flushTimer);
            this._flushTimer = setTimeout(() => this._flush(), 250);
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

        if (this._inflight >= this._cfg.concurrency) {
            this._waitingBatches.push(batch);
            // Cap the waiting room: drop oldest segments beyond the limit so a
            // slow provider can't grow an unbounded backlog of stale lines.
            // Scales with throughput settings (~3 full rounds of work).
            const cap = Math.max(20, this._cfg.batchSize * this._cfg.concurrency * 3);
            let total = this._waitingBatches.reduce((n, b) => n + b.length, 0);
            while (total > cap && this._waitingBatches.length > 1) {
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
        if (this._waitingBatches.length > 0 && this._inflight < this._cfg.concurrency) {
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
                const raw = result && typeof result === 'object' ? result[String(seg.id)] : null;
                const text = this._normalizeValue(raw);
                if (text) {
                    this.onRewrite?.(seg.id, text);
                    this._recentPairs.push({ src: seg.text, dst: text });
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
        const langOf = code => LANG_NAMES[code] || code;

        // Direction: one-way targets a fixed language; two-way flips each line
        // toward the other language of the A/B pair (per-line detection is the
        // model's job — language metadata per segment is not reliable enough).
        let task;
        if (cfg.translationType === 'two_way' && cfg.languageA && cfg.languageB) {
            const a = langOf(cfg.languageA);
            const b = langOf(cfg.languageB);
            task = `You are a professional real-time interpreter for a bilingual ${a} ↔ ${b} conversation. ` +
                `For each value of the JSON object you receive: if the text is in ${a}, translate it into ${b}; ` +
                `if it is in ${b}, translate it into ${a}.`;
        } else {
            task = `You are a professional real-time interpreter. Translate each value of the JSON object you receive into ${langOf(cfg.targetLanguage)}.`;
        }

        const lines = [task];
        if (cfg.reflection) {
            // 3-stage single-call reflection (VideoCaptioner's reflect.md,
            // condensed): draft → critique → natural rewrite, nested per key.
            lines.push(
                'For EACH key work in three stages and output all of them:\n' +
                '1. "initial": your direct translation.\n' +
                '2. "reflection": a one-sentence critique — what sounds literal, awkward, or machine-translated.\n' +
                '3. "native": the improved translation a native speaker would actually say.\n' +
                'Respond with ONLY a JSON object using EXACTLY the same keys as the input; each value is an object ' +
                'with "initial", "reflection" and "native" — no extra text, no code fences.'
            );
            lines.push([
                'Rules:',
                '- One-to-one: never merge, split, drop, or add entries.',
                '- Values are live speech transcripts: keep names, numbers and units accurate.',
                '- If a value is unintelligible noise, return it unchanged as "native".',
            ].join('\n'));
        } else {
            lines.push([
                'Rules:',
                '- Respond with ONLY a JSON object using EXACTLY the same keys as the input — no extra text, no code fences.',
                '- One-to-one: never merge, split, drop, or add entries.',
                '- Values are live speech transcripts: translate naturally and idiomatically; keep names, numbers and units accurate.',
                '- If a value is unintelligible noise, return it unchanged.',
            ].join('\n'));
        }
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

    /**
     * Usable translation out of one response value: plain string (standard) or
     * the "native" field of a reflection object (falling back to "initial" when
     * the model deemed its draft already natural and skipped the rewrite).
     */
    _normalizeValue(v) {
        if (typeof v === 'string' && v.trim()) return v.trim();
        if (v && typeof v === 'object') {
            const cand = v.native ?? v.native_translation ?? v.initial ?? v.initial_translation;
            if (typeof cand === 'string' && cand.trim()) return cand.trim();
        }
        return null;
    }

    _covers(result, keys) {
        return result && typeof result === 'object' &&
            keys.every(k => this._normalizeValue(result[k]) !== null);
    }
}

// Singleton
export const rewriter = new Rewriter();
