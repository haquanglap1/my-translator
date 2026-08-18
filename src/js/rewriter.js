/**
 * Rewriter — re-translates Soniox SOURCE transcripts through any OpenAI-compatible
 * LLM (OpenAI, DeepSeek, Gemini, Ollama, custom base URL...), independent of the
 * Soniox translation shown in the left column.
 *
 * Pipeline (VideoCaptioner's llm_translator, tuned for realtime — see
 * rewrite-core.js for the prompts, agent loop and cache):
 * - Soniox fragments are first ASSEMBLED INTO SENTENCES. Nothing downstream ever
 *   sees a half-clause like "저한테 그 내부 이슈로", which is untranslatable on its
 *   own and was the main source of wrong-context output. VideoCaptioner does the
 *   same thing offline in `core/split/split.py`.
 * - Sentences are then ROUTED: one already in the target language is never sent
 *   and never translated, and sentences are grouped by source language so each
 *   request states its direction explicitly instead of guessing.
 * - Short repeats ("네", "okay") are served from an in-memory cache with no call.
 * - Whatever is left micro-batches until batchSize or the flush delay, then goes
 *   out as an index-keyed JSON payload through a bounded worker pool.
 * - Each batch carries the lines immediately before it (source + translation, in
 *   dispatch order) plus a periodically refreshed conversation brief, so a batch
 *   is never translated blind to the conversation around it.
 * - Results attach by segment id, never FIFO — out-of-order responses are safe,
 *   and partial batches paint as soon as their keys resolve. One sentence can
 *   span several segment ids, so every callback reports an id ARRAY.
 */

import {
    LANG_NAMES, routeLine, buildSystemPrompt, buildUserContent, runAgentLoop,
    callLLM, RewriteCache, settingsSignature, buildBrief,
    SentenceAggregator, resolveLang,
} from './rewrite-core.js';

// Batch size and concurrency are user-configurable (Settings → Rewrite,
// VideoCaptioner's batch_size/thread_num) — these are the fallbacks/limits.
const DEFAULT_BATCH_SIZE = 5;   // segments bundled per request
const MAX_BATCH_SIZE = 10;
const DEFAULT_CONCURRENCY = 3;  // concurrent LLM requests
const MAX_CONCURRENCY = 8;
const FLUSH_DELAY_MS = 800;     // dispatch a short batch after this long anyway
const IDLE_FLUSH_MS = 250;      // ...much sooner when nothing else is in flight
const MAX_ROUNDS = 2;           // initial call + 1 corrective round (realtime budget)
const CONTEXT_LINES = 6;        // preceding lines quoted as context per batch
const HISTORY_CAP = 60;
const MAX_CONSECUTIVE_ERRORS = 3;

// Sentence assembly: how long to wait for the rest of an unpunctuated utterance
// before translating what we have. Soniox's own endpoint delay is 3000ms, so
// fragments within one breath arrive far faster than this.
const SENTENCE_GAP_MS = 900;

// Conversation brief: first one early enough to help, then occasional refreshes.
const BRIEF_FIRST_AT = 20;      // source lines before the first brief
const BRIEF_EVERY = 60;         // ...and every this many lines after
const BRIEF_LINES_CAP = 400;

export { LANG_NAMES };

export class Rewriter {
    constructor() {
        this.enabled = false;
        this._cfg = null;

        this._buffer = [];         // [{ids, text, from, to}] not yet flushed
        this._flushTimer = null;
        this._waitingBatches = []; // flushed batches waiting for an inflight slot
        this._inflight = 0;
        this._consecutiveErrors = 0;
        // Bumped on disable/abort — any response from an older generation is stale
        // and must not touch the UI.
        this._generation = 0;

        // Fragments in, whole sentences out. Everything below this line works in
        // sentences; nothing downstream ever sees a Soniox fragment.
        this._agg = new SentenceAggregator({
            gapMs: SENTENCE_GAP_MS,
            onFlush: unit => this._ingest(unit),
        });

        this._cache = new RewriteCache();
        this._resetConversation();

        // Callbacks. `ids` is every segment the sentence was assembled from, in
        // order; the caller renders them as one unit.
        this.onRewrite = null;      // (ids, text) => {}
        this.onSkip = null;         // (ids, text) => {} — already in target language
        this.onRewriteError = null; // (ids) => {}
        this.onFatal = null;        // (message) => {} — caller should toggle off
    }

    /** Per-conversation state: context history and the running brief. */
    _resetConversation() {
        this._history = [];        // [{src, dst}] in dispatch order
        this._brief = '';
        this._briefLines = [];
        this._briefInFlight = false;
        this._nextBriefAt = BRIEF_FIRST_AT;
        this._sig = '';
    }

    /**
     * (Re)configure from settings. Safe to call while enabled — applies to the
     * next request. `terms` = [{source, target}], `generalContext` = [{key, value}].
     * `translationType` 'two_way' + languageA/B translates each line toward the
     * other language of the pair; default 'one_way' targets targetLanguage and
     * skips lines already in it. `reflection` switches to the 3-stage prompt;
     * `autoContext` enables the periodic conversation brief.
     */
    configure({ baseUrl, apiKey, model, targetLanguage, terms, generalContext, promptExtra,
                reflection, translationType, languageA, languageB, batchSize, concurrency,
                autoContext }) {
        const clamp = (v, lo, hi, dflt) => {
            const n = parseInt(v, 10);
            return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : dflt;
        };
        const next = {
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
            autoContext: autoContext !== false,
        };

        // A different model or language pair invalidates the brief and every
        // cached line; batch/concurrency tweaks do not.
        const prev = this._cfg;
        const meaningChanged = !prev ||
            prev.model !== next.model ||
            prev.targetLanguage !== next.targetLanguage ||
            prev.translationType !== next.translationType ||
            prev.languageA !== next.languageA ||
            prev.languageB !== next.languageB;
        this._cfg = next;
        if (meaningChanged) {
            this._cache.clear();
            this._resetConversation();
        }
        this._sig = settingsSignature(next, this._brief);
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
        this._agg.reset();
        this._buffer = [];
        this._waitingBatches = [];
        if (this._flushTimer) {
            clearTimeout(this._flushTimer);
            this._flushTimer = null;
        }
    }

    /** New recording session: forget the previous conversation's context. */
    reset() {
        this.disable();
        this._cache.clear();
        this._resetConversation();
        if (this._cfg) this._sig = settingsSignature(this._cfg, '');
    }

    /**
     * Queue one finalized Soniox fragment. It is buffered until the sentence it
     * belongs to is complete — see SentenceAggregator — so most calls here do no
     * work at all. `language` is Soniox's detected tag (often null, in which case
     * the text itself is used) and decides both whether the sentence is sent and
     * which direction it goes.
     */
    push(segmentId, text, language = null, speaker = null) {
        if (!this.enabled || !this.isConfigured || !text?.trim()) return;
        this._agg.push({ id: segmentId, text, lang: language, speaker });
    }

    /**
     * Close the sentence in progress and dispatch everything buffered. Called on
     * pause/stop so the last utterance isn't left sitting in the aggregator
     * waiting for a continuation that will never arrive.
     */
    flushPending() {
        if (!this.enabled || !this.isConfigured) return;
        this._agg.flush();
        this._flush();
    }

    /** Sentences dispatched or queued whose translation hasn't come back yet. */
    get pendingCount() {
        return this._agg.pending +
            this._buffer.length +
            this._inflight +
            this._waitingBatches.reduce((n, b) => n + b.length, 0);
    }

    /**
     * Wait for everything in flight to land, up to `timeoutMs`. Stop calls this
     * before persisting so the last few sentences of a meeting are saved with
     * their AI translation instead of only the Soniox one.
     *
     * Bounded on purpose: a wedged provider must not be able to hold the Stop
     * button. Returns true if the pipeline drained, false if it timed out — the
     * unfinished sentences then keep their Soniox translation, exactly as before.
     */
    async waitIdle(timeoutMs = 5000) {
        if (!this.enabled || !this.isConfigured) return true;
        const deadline = Date.now() + timeoutMs;
        while (this.pendingCount > 0) {
            if (Date.now() >= deadline) return false;
            await new Promise(resolve => setTimeout(resolve, 100));
        }
        return true;
    }

    /** One assembled sentence: route it, serve it from cache, or batch it. */
    _ingest(unit) {
        if (!this.enabled || !this.isConfigured) return;
        const clean = unit.text;
        if (!clean) return;

        this._recordForBrief(clean);

        // The engine tag when there is one, otherwise read it off the text —
        // Soniox leaves `language` null on most frames, and without a language
        // both the skip rule and the explicit "X → Y" prompt silently stop working.
        const lang = resolveLang(unit.lang, clean);
        const route = routeLine(lang, this._cfg);
        if (route.skip) {
            // Already in the target language: not sent, not translated — it is
            // its own output. It still counts as conversation context.
            this._history.push({ src: clean, dst: null });
            this._trimHistory();
            this.onSkip?.(unit.ids, clean);
            return;
        }

        const dir = `${route.from}>${route.to}`;
        const cached = this._cache.get(this._sig, dir, clean);
        if (cached) {
            this._history.push({ src: clean, dst: cached });
            this._trimHistory();
            this.onRewrite?.(unit.ids, cached);
            return;
        }

        this._buffer.push({ ids: unit.ids, text: clean, from: route.from, to: route.to });
        if (this._buffer.length >= this._cfg.batchSize) {
            this._flush();
        } else if (this._inflight === 0 && this._waitingBatches.length === 0 && this._buffer.length === 1) {
            // Idle pipeline: don't sit on a lone sentence for the full delay —
            // a short debounce only gathers what's said in the same breath.
            clearTimeout(this._flushTimer);
            this._flushTimer = setTimeout(() => this._flush(), IDLE_FLUSH_MS);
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
        const pending = this._buffer;
        this._buffer = [];

        // One request per direction: a mixed Korean/English burst in two-way mode
        // becomes two batches, each with an unambiguous "X → Y" prompt, instead of
        // one batch where the model has to infer the direction line by line.
        const groups = new Map();
        for (const seg of pending) {
            const key = `${seg.from}>${seg.to}`;
            if (!groups.has(key)) groups.set(key, []);
            groups.get(key).push(seg);
        }
        for (const group of groups.values()) {
            for (let i = 0; i < group.length; i += this._cfg.batchSize) {
                this._dispatch(group.slice(i, i + this._cfg.batchSize));
            }
        }
    }

    _dispatch(batch) {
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
                dropped.forEach(s => this.onRewriteError?.(s.ids));
                console.warn('[Rewriter] Backlog full — dropped', dropped.length, 'sentence(s)');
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
        const cfg = this._cfg;
        const dir = `${batch[0].from}>${batch[0].to}`;
        try {
            // Context = the lines dispatched before this batch, in order. Taken
            // from dispatch order rather than completion order, so concurrent
            // batches can't shuffle the conversation the model is shown.
            const before = this._history.slice(-CONTEXT_LINES).map(h => ({ src: h.src, dst: h.dst }));
            const slots = batch.map(seg => {
                const slot = { src: seg.text, dst: null };
                this._history.push(slot);
                return slot;
            });
            this._trimHistory();

            // A sentence is keyed by its FIRST segment id — stable, unique, and
            // it lets the result be attached back to the whole id span.
            const payload = {};
            for (const seg of batch) payload[String(seg.ids[0])] = seg.text;

            const emitted = new Set();
            const emit = values => {
                if (gen !== this._generation) return;
                batch.forEach((seg, i) => {
                    const key = String(seg.ids[0]);
                    const text = values[key];
                    if (text === undefined || emitted.has(key)) return;
                    emitted.add(key);
                    slots[i].dst = text;
                    this._cache.set(this._sig, dir, seg.text, text);
                    this.onRewrite?.(seg.ids, text);
                });
            };

            const { values, missing, error } = await runAgentLoop({
                system: buildSystemPrompt({
                    from: batch[0].from,
                    to: batch[0].to,
                    reflection: cfg.reflection,
                    brief: this._brief,
                    terms: cfg.terms,
                    generalContext: cfg.generalContext,
                    promptExtra: cfg.promptExtra,
                    speech: true,
                }),
                userContent: buildUserContent(payload, { before }),
                payload,
                maxRounds: MAX_ROUNDS,
                call: messages => callLLM(cfg, messages),
                onPartial: emit,
                shouldStop: () => gen !== this._generation,
            });

            if (gen !== this._generation) return; // disabled while in flight
            emit(values); // no-op unless onPartial missed the final round

            // A transport error that produced nothing is a real failure and feeds
            // the consecutive-error trip. Rethrow before marking, so the catch
            // below owns the per-segment error reporting.
            if (error && missing.length === batch.length) throw error;

            for (const seg of batch) {
                if (!emitted.has(String(seg.ids[0]))) this.onRewriteError?.(seg.ids);
            }
            this._consecutiveErrors = 0;
        } catch (err) {
            if (gen !== this._generation) return;
            console.error('[Rewriter] Batch failed:', err);
            batch.forEach(s => this.onRewriteError?.(s.ids));
            this._consecutiveErrors++;
            if (this._consecutiveErrors >= MAX_CONSECUTIVE_ERRORS) {
                this.onFatal?.(String(err));
            }
        } finally {
            this._inflight--;
            this._next();
        }
    }

    _trimHistory() {
        while (this._history.length > HISTORY_CAP) this._history.shift();
    }

    /**
     * Feed the running conversation brief. VideoCaptioner can read the whole
     * subtitle file up front; live audio can't, so the brief is rebuilt from
     * what has been heard so far — once early, then occasionally as the
     * conversation moves on. One cheap call every few minutes.
     */
    _recordForBrief(text) {
        if (!this._cfg.autoContext) return;
        this._briefLines.push(text);
        while (this._briefLines.length > BRIEF_LINES_CAP) this._briefLines.shift();
        if (this._briefInFlight || this._briefLines.length < this._nextBriefAt) return;

        this._briefInFlight = true;
        this._nextBriefAt = this._briefLines.length + BRIEF_EVERY;
        const gen = this._generation;
        const cfg = this._cfg;
        // Fire-and-forget: batches keep flowing with the previous brief (or none)
        // while this resolves. Never awaited on the transcription path.
        buildBrief(this._briefLines.slice(), cfg)
            .then(brief => {
                if (gen !== this._generation || !brief) return;
                this._brief = brief;
                // The brief is part of what a translation depends on, so cache
                // entries made before it must not be served after it.
                this._cache.clear();
                this._sig = settingsSignature(this._cfg, brief);
            })
            .finally(() => { this._briefInFlight = false; });
    }
}

// Singleton
export const rewriter = new Rewriter();
