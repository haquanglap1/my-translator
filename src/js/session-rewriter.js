/**
 * SessionRewriter — offline re-translation of a SAVED session through any
 * OpenAI-compatible LLM, VideoCaptioner-style. Unlike the realtime rewriter
 * (rewriter.js), a finished session allows the full pipeline:
 *
 * 1. One "context brief" call over the whole source transcript (topic, tone,
 *    glossary) — injected into every batch so terminology stays consistent.
 * 2. Fixed batches of 10 source lines, index-keyed JSON, run by a worker pool
 *    (concurrency from the Rewrite settings).
 * 3. Up to 3 validation rounds per batch (offline can afford the retries the
 *    realtime path cannot).
 * 4. Results land in each segment's `rw` field and the session file pair
 *    (.json + .md) is re-persisted — the ✨ export buttons pick them up.
 *
 * Only the SOURCE text (`seg.src`) is sent; the Soniox translation is never
 * shown to the model.
 */

import { SessionStore } from './session-store.js';
import { rewriter, LANG_NAMES } from './rewriter.js';

const { invoke } = window.__TAURI__.core;

const BATCH_SIZE = 10;        // VideoCaptioner's default batch_num
const MAX_ROUNDS = 3;         // initial call + up to 2 corrective rounds
const CONTEXT_MAX_CHARS = 12000; // brief input cap — sample head/mid/tail beyond

export class SessionRewriter {
    constructor() {
        this.busy = false;
        this._cancelled = false;
    }

    cancel() {
        this._cancelled = true;
    }

    /**
     * Rewrite a saved session by id. `cfg` mirrors rewriter.configure() fields
     * (baseUrl, apiKey, model, targetLanguage, terms, generalContext,
     * promptExtra, reflection, concurrency). `onProgress(done, total, label)`
     * drives the UI. Returns { total, ok, failed, cancelled, persist }.
     */
    async rewriteSession(id, cfg, onProgress) {
        const store = await SessionStore.resume(id);
        return await this.rewriteStore(store, cfg, onProgress);
    }

    /** Testable core: operates on a SessionStore instance. */
    async rewriteStore(store, cfg, onProgress) {
        if (this.busy) throw new Error('Đang có phiên khác được dịch');
        this.busy = true;
        this._cancelled = false;
        try {
            // Flatten every segment that has source text; key = running index
            // (stable across the whole session, VideoCaptioner-style).
            const entries = [];
            for (const chunk of store.chunks) {
                for (const seg of chunk.segments) {
                    if (seg.src && seg.src.trim()) entries.push({ seg, src: seg.src.trim() });
                }
            }
            if (entries.length === 0) {
                return { total: 0, ok: 0, failed: 0, cancelled: false, persist: 'skipped' };
            }

            // Stage 1 — context brief (best-effort: translation proceeds on "")
            onProgress?.(0, 0, 'context');
            const brief = await this._buildBrief(entries, cfg);
            if (this._cancelled) return this._done(store, entries, 0, true);

            // Stage 2 — batches through a worker pool
            const batches = [];
            for (let i = 0; i < entries.length; i += BATCH_SIZE) {
                batches.push(entries.slice(i, i + BATCH_SIZE).map((e, j) => ({ ...e, key: String(i + j) })));
            }
            let done = 0;
            let ok = 0;
            const queue = [...batches];
            const workers = Array.from(
                { length: Math.max(1, Math.min(8, cfg.concurrency || 3)) },
                async () => {
                    while (queue.length > 0 && !this._cancelled) {
                        const batch = queue.shift();
                        // Await FIRST, then add — `ok += await ...` snapshots ok
                        // before the await and loses other workers' increments.
                        const n = await this._processBatch(batch, brief, cfg);
                        ok += n;
                        done++;
                        onProgress?.(done, batches.length, 'batch');
                    }
                }
            );
            await Promise.all(workers);
            return this._done(store, entries, ok, this._cancelled);
        } finally {
            this.busy = false;
        }
    }

    async _done(store, entries, ok, cancelled) {
        // Persist whatever succeeded — a cancelled run keeps its partial work.
        let persist = 'skipped';
        if (ok > 0) {
            store._mutations++;
            persist = await store.persist();
        }
        return { total: entries.length, ok, failed: entries.length - ok, cancelled, persist };
    }

    /** One batch: call → validate keys → ≤2 corrective rounds → write seg.rw. */
    async _processBatch(batch, brief, cfg) {
        const payload = {};
        for (const item of batch) payload[item.key] = item.src;
        const keys = Object.keys(payload);
        const system = this._batchPrompt(brief, cfg);

        let result = null;
        for (let round = 0; round < MAX_ROUNDS && !this._cancelled; round++) {
            let content;
            if (round === 0) {
                content = JSON.stringify(payload);
            } else {
                const missing = keys.filter(k => !rewriter._normalizeValue(result?.[k]));
                content = `${JSON.stringify(payload)}\n\n` +
                    `Your previous response was invalid or missed keys [${missing.join(', ')}]. ` +
                    `Respond with ONLY a valid JSON object containing ALL ${keys.length} keys shown above.`;
            }
            try {
                const parsed = rewriter._parseLoose(await this._call(system, content, cfg));
                // Merge across rounds so a partial first answer isn't thrown away.
                if (parsed && typeof parsed === 'object') result = { ...(result || {}), ...parsed };
            } catch (err) {
                console.warn('[SessionRewriter] batch call failed (round', round, '):', err);
            }
            if (keys.every(k => rewriter._normalizeValue(result?.[k]))) break;
        }

        let ok = 0;
        for (const item of batch) {
            const text = rewriter._normalizeValue(result?.[item.key]);
            if (text) {
                item.seg.rw = text;
                ok++;
            }
            // Failed keys leave `rw` absent — exports fall back to the Soniox text.
        }
        return ok;
    }

    /** Stage-1 brief: VideoCaptioner's context.md, condensed. */
    async _buildBrief(entries, cfg) {
        try {
            const full = entries.map(e => e.src).join('\n');
            let sample = full;
            if (full.length > CONTEXT_MAX_CHARS) {
                const part = Math.floor(CONTEXT_MAX_CHARS / 3);
                const mid = Math.floor(full.length / 2);
                sample = full.slice(0, part) +
                    '\n[...]\n' + full.slice(mid, mid + part) +
                    '\n[...]\n' + full.slice(-part);
            }
            const langName = LANG_NAMES[cfg.targetLanguage] || cfg.targetLanguage;
            const system =
                'You prepare a translation brief. Analyze the transcript and output a compact brief (max 250 words) with sections:\n' +
                'TOPIC & GENRE, TONE & REGISTER, GLOSSARY (recurring names/terms and how to render them in ' +
                `${langName}), NOTES. Output only the brief.`;
            const brief = await this._call(system, sample, cfg);
            return (brief || '').trim().slice(0, 4000);
        } catch (err) {
            console.warn('[SessionRewriter] context brief failed, continuing without:', err);
            return '';
        }
    }

    _batchPrompt(brief, cfg) {
        const langName = LANG_NAMES[cfg.targetLanguage] || cfg.targetLanguage;
        const lines = [
            `You are a professional subtitle translator. Translate each value of the JSON object you receive into ${langName}.`,
        ];
        if (cfg.reflection) {
            lines.push(
                'For EACH key work in three stages and output all of them:\n' +
                '1. "initial": your direct translation.\n' +
                '2. "reflection": a one-sentence critique — what sounds literal, awkward, or machine-translated.\n' +
                '3. "native": the improved translation a native speaker would actually say.\n' +
                'Respond with ONLY a JSON object using EXACTLY the same keys as the input; each value is an object ' +
                'with "initial", "reflection" and "native" — no extra text, no code fences.'
            );
        } else {
            lines.push(
                'Respond with ONLY a JSON object using EXACTLY the same keys as the input — no extra text, no code fences.'
            );
        }
        lines.push([
            'Rules:',
            '- One-to-one: never merge, split, drop, or add entries.',
            '- These are speech transcripts: translate naturally and idiomatically; keep names, numbers and units accurate.',
            '- Stay consistent with the brief below across the whole file.',
            '- If a value is unintelligible noise, return it unchanged.',
        ].join('\n'));
        if (brief) lines.push('<translation_brief>\n' + brief + '\n</translation_brief>');
        if (cfg.terms?.length > 0) {
            const glossary = cfg.terms
                .filter(t => t.source && t.target)
                .map(t => `  "${t.source}" -> "${t.target}"`)
                .join('\n');
            if (glossary) lines.push('User glossary (always use these renderings):\n' + glossary);
        }
        if (cfg.generalContext?.length > 0) {
            const ctx = cfg.generalContext
                .filter(g => g.key && g.value)
                .map(g => `  ${g.key}: ${g.value}`)
                .join('\n');
            if (ctx) lines.push('Context about this conversation:\n' + ctx);
        }
        if (cfg.promptExtra) lines.push('Additional instructions:\n' + cfg.promptExtra);
        return lines.join('\n\n');
    }

    /** Single LLM round-trip via the Rust command (overridable in tests). */
    _call(systemPrompt, userContent, cfg) {
        return invoke('llm_rewrite', {
            baseUrl: cfg.baseUrl,
            apiKey: cfg.apiKey,
            model: cfg.model,
            systemPrompt,
            userContent,
        });
    }
}

// Singleton
export const sessionRewriter = new SessionRewriter();
