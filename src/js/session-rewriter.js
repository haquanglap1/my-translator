/**
 * SessionRewriter — offline re-translation of a SAVED session through any
 * OpenAI-compatible LLM, VideoCaptioner-style. Unlike the realtime rewriter
 * (rewriter.js), a finished session allows the full pipeline:
 *
 * 1. One "conversation brief" call over the whole source transcript (topic,
 *    tone, glossary) — injected into every batch so terminology stays consistent.
 * 2. Segments already in the target language are neither sent nor translated;
 *    they keep their own text. The rest are batched in document order, splitting
 *    whenever the translation direction changes, so every request states an
 *    unambiguous "X → Y".
 * 3. Each batch also carries the lines immediately before and after it as
 *    read-only context — offline is the one place we know the future, and it is
 *    what stops batch boundaries from breaking pronouns and running topics.
 * 4. Up to 3 agent-loop rounds per batch, replaying the model's own reply and
 *    re-asking only for the keys still missing.
 * 5. Results land in each segment's `rw` field and the session file pair
 *    (.json + .md) is re-persisted — the ✨ export buttons pick them up.
 *
 * Only the SOURCE text (`seg.src`) is sent; the Soniox translation is never
 * shown to the model.
 */

import { SessionStore } from './session-store.js';
import {
    routeLine, buildSystemPrompt, buildUserContent, runAgentLoop, callLLM, buildBrief,
} from './rewrite-core.js';

const BATCH_SIZE = 10;        // VideoCaptioner's default batch_num
const MAX_ROUNDS = 3;         // initial call + up to 2 corrective rounds
const CONTEXT_LINES = 4;      // neighbouring lines quoted around each batch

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
     * (baseUrl, apiKey, model, targetLanguage, translationType, languageA/B,
     * terms, generalContext, promptExtra, reflection, concurrency).
     * `onProgress(done, total, label)` drives the UI.
     * Returns { total, ok, skipped, failed, cancelled, persist }.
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
            // Flatten every segment that has source text, in document order.
            // The running index is the JSON key (stable across the whole
            // session, VideoCaptioner-style) and also indexes the context window.
            const all = [];
            for (const chunk of store.chunks) {
                for (const seg of chunk.segments) {
                    if (!seg.src || !seg.src.trim()) continue;
                    const src = seg.src.trim();
                    all.push({ seg, src, key: String(all.length), route: routeLine(seg.lang, cfg) });
                }
            }
            if (all.length === 0) {
                return { total: 0, ok: 0, skipped: 0, failed: 0, cancelled: false, persist: 'skipped' };
            }

            // Lines already in the target language are their own translation —
            // recorded so the ✨ export stays complete, but never sent anywhere.
            let skipped = 0;
            for (const e of all) {
                if (e.route.skip) {
                    e.seg.rw = e.src;
                    skipped++;
                }
            }
            const work = all.filter(e => !e.route.skip);
            if (work.length === 0) {
                return await this._done(store, all, 0, skipped, false);
            }

            // Stage 1 — conversation brief (best-effort: translation proceeds on "")
            onProgress?.(0, 0, 'context');
            const brief = await buildBrief(all.map(e => e.src), cfg);
            if (this._cancelled) return await this._done(store, all, 0, skipped, true);

            // Stage 2 — batches through a worker pool. Split on a direction
            // change so a bilingual session never mixes directions in one prompt.
            const batches = [];
            let cur = [];
            for (const e of work) {
                const head = cur[0];
                if (head && (head.route.to !== e.route.to || head.route.from !== e.route.from || cur.length >= BATCH_SIZE)) {
                    batches.push(cur);
                    cur = [];
                }
                cur.push(e);
            }
            if (cur.length > 0) batches.push(cur);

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
                        const n = await this._processBatch(batch, all, brief, cfg);
                        ok += n;
                        done++;
                        onProgress?.(done, batches.length, 'batch');
                    }
                }
            );
            await Promise.all(workers);
            return await this._done(store, all, ok, skipped, this._cancelled);
        } finally {
            this.busy = false;
        }
    }

    async _done(store, all, ok, skipped, cancelled) {
        // Persist whatever succeeded — a cancelled run keeps its partial work.
        let persist = 'skipped';
        if (ok > 0 || skipped > 0) {
            store._mutations++;
            persist = await store.persist();
        }
        return {
            total: all.length,
            ok,
            skipped,
            failed: all.length - skipped - ok,
            cancelled,
            persist,
        };
    }

    /** One batch: agent loop → write seg.rw for every key that came back. */
    async _processBatch(batch, all, brief, cfg) {
        const payload = {};
        for (const item of batch) payload[item.key] = item.src;

        // Neighbours from the FULL ordered list (skipped lines included — they
        // are part of the conversation even though they need no translation).
        const first = Number(batch[0].key);
        const last = Number(batch[batch.length - 1].key);
        const before = all.slice(Math.max(0, first - CONTEXT_LINES), first).map(e => ({ src: e.src }));
        const after = all.slice(last + 1, last + 1 + CONTEXT_LINES).map(e => ({ src: e.src }));

        const { values } = await runAgentLoop({
            system: buildSystemPrompt({
                from: batch[0].route.from,
                to: batch[0].route.to,
                reflection: cfg.reflection,
                brief,
                terms: cfg.terms,
                generalContext: cfg.generalContext,
                promptExtra: cfg.promptExtra,
                speech: false,
            }),
            userContent: buildUserContent(payload, { before, after }),
            payload,
            maxRounds: MAX_ROUNDS,
            call: messages => this._call(cfg, messages),
            shouldStop: () => this._cancelled,
        });

        let ok = 0;
        for (const item of batch) {
            const text = values[item.key];
            if (text) {
                item.seg.rw = text;
                ok++;
            }
            // Failed keys leave `rw` absent — exports fall back to the Soniox text.
        }
        return ok;
    }

    /** Single LLM round-trip via the Rust command (overridable in tests). */
    _call(cfg, messages) {
        return callLLM(cfg, messages);
    }
}

// Singleton
export const sessionRewriter = new SessionRewriter();
