/**
 * rewrite-core — the batch translation pipeline shared by the realtime rewriter
 * (rewriter.js) and the offline session rewriter (session-rewriter.js).
 *
 * Ported from VideoCaptioner's `core/translate/llm_translator.py` +
 * `core/prompts/translate/*.md`, with three deliberate departures:
 *
 * 1. **Never translate text that is already in the target language.** Soniox
 *    tags every finalized segment with a detected language; segments already in
 *    the target language are dropped before batching (they never reach the LLM)
 *    and the prompt repeats the rule for anything that slips through untagged.
 *    In a bilingual meeting that is most of the traffic — skipping it is both
 *    the single biggest speedup and the fix for "Vietnamese paraphrased into
 *    different Vietnamese".
 * 2. **Explicit direction per batch.** Batches are grouped by detected source
 *    language, so the prompt says "Korean → Vietnamese" instead of asking the
 *    model to guess the direction line by line.
 * 3. **Partial results are kept.** VideoCaptioner throws a whole chunk away and
 *    re-asks for all N keys; here every usable value is banked on the first
 *    round and corrective rounds only ask for the keys still missing.
 */

const { invoke } = window.__TAURI__.core;

/** Prompt-friendly names for the language codes offered in Settings. */
export const LANG_NAMES = {
    vi: 'Vietnamese', en: 'English', ja: 'Japanese', ko: 'Korean',
    zh: 'Chinese', fr: 'French', de: 'German', es: 'Spanish',
    th: 'Thai', id: 'Indonesian', pt: 'Portuguese', ru: 'Russian',
};

export function langName(code) {
    return LANG_NAMES[normalizeLang(code)] || LANG_NAMES[code] || code || '';
}

/** Soniox emits BCP-47-ish tags ("zh", "pt-BR"); compare on the base subtag. */
export function normalizeLang(code) {
    if (!code) return '';
    return String(code).trim().toLowerCase().split(/[-_]/)[0];
}

export function sameLang(a, b) {
    const x = normalizeLang(a);
    const y = normalizeLang(b);
    return !!x && x === y;
}

/**
 * Where one line should go, given its detected language.
 * - one_way: everything targets `targetLanguage`; a line already in it is skipped.
 * - two_way: a line in A goes to B and vice versa; a line in neither (a third
 *   language, or untagged) falls back to `targetLanguage`.
 * Returns { to, from, skip } — `from` is '' when the language is unknown.
 */
export function routeLine(lang, cfg) {
    const from = normalizeLang(lang);
    if (cfg.translationType === 'two_way' && cfg.languageA && cfg.languageB) {
        if (sameLang(from, cfg.languageA)) return { from, to: normalizeLang(cfg.languageB), skip: false };
        if (sameLang(from, cfg.languageB)) return { from, to: normalizeLang(cfg.languageA), skip: false };
        return { from, to: normalizeLang(cfg.targetLanguage), skip: false };
    }
    const to = normalizeLang(cfg.targetLanguage);
    // The user's rule: text already in the target language is neither sent nor
    // translated. Only an explicit language tag can trigger this — an untagged
    // line is always translated, so a missing tag can never silently drop work.
    return { from, to, skip: !!from && from === to };
}

// ─── Prompts (VideoCaptioner translate/standard.md + translate/reflect.md) ────

/**
 * System prompt for one batch. Everything here is stable for the whole session
 * (task, rules, brief, glossary) so providers with automatic prompt caching can
 * reuse the prefix; per-batch context lives in the user message instead.
 */
export function buildSystemPrompt({ from, to, reflection, brief, terms, generalContext, promptExtra, speech }) {
    const toName = langName(to);
    const fromName = langName(from);
    const lines = [];

    const who = speech
        ? 'a professional real-time interpreter'
        : 'a professional subtitle translator';
    lines.push(
        fromName
            ? `You are ${who} translating ${fromName} into ${toName}. Your goal is a translation that is natural, fluent and easy to understand.`
            : `You are ${who} specializing in ${toName}. Your goal is a translation that is natural, fluent and easy to understand.`
    );

    const guidelines = [
        `- Translations must follow ${toName} expression conventions and flow naturally, not word-for-word.`,
        '- For proper nouns and technical terms, keep the original or transliterate when appropriate.',
        '- Strictly maintain one-to-one correspondence with the input entries — never merge, split, drop or add entries.',
        `- If an entry is ALREADY written in ${toName}, return it unchanged. Never paraphrase or "improve" it.`,
        '- If an entry is unintelligible noise, return it unchanged.',
    ];
    if (speech) {
        guidelines.push(
            '- These are live speech transcripts: keep names, numbers, units and dates exact.',
            '- An entry may end mid-sentence; translate what is there and do not add ellipsis — the next entry continues it.'
        );
    } else {
        guidelines.push(
            '- These are speech transcripts: keep names, numbers, units and dates exact.',
            '- If the last entry is incomplete, do not add ellipsis (the next subtitle continues it).'
        );
    }
    lines.push('<guidelines>\n' + guidelines.join('\n') + '\n</guidelines>');

    if (brief) {
        lines.push(
            '<conversation_context>\n' +
            'This brief describes the whole conversation (topic, tone, recurring terms). Use it to keep ' +
            'terminology and register consistent across batches.\n' +
            brief +
            '\n</conversation_context>'
        );
    }

    const requirements = [];
    const glossary = (terms || [])
        .filter(t => t.source && t.target)
        .map(t => `  "${t.source}" -> "${t.target}"`)
        .join('\n');
    if (glossary) requirements.push('Glossary (always use these renderings):\n' + glossary);
    const ctx = (generalContext || [])
        .filter(g => g.key && g.value)
        .map(g => `  ${g.key}: ${g.value}`)
        .join('\n');
    if (ctx) requirements.push('Background:\n' + ctx);
    if (promptExtra) requirements.push(promptExtra);
    if (requirements.length > 0) {
        lines.push('<terminology_and_requirements>\n' + requirements.join('\n\n') + '\n</terminology_and_requirements>');
    }

    if (reflection) {
        // VideoCaptioner's reflect.md — including its "be selective" clause, which
        // is what keeps the 3-stage mode usable: only lines that actually sound
        // machine-translated pay for the extra two fields.
        lines.push(
            '<instructions>\n' +
            '**Stage 1 — Initial translation.** Translate the entry, preserving all information.\n' +
            '**Stage 2 — Machine-translation detection.** Critique your own draft: rigid source-language word order, ' +
            'over-literal word choices, missing implicit meaning, wrong register, and whether it reads smoothly after ' +
            'the previous line. Would a native speaker actually say it this way?\n' +
            `**Stage 3 — Native rewrite.** Rewrite it the way a native ${toName} speaker would say it.\n\n` +
            '**Be selective to save time:** most lines do not need this. If your first translation is already natural, ' +
            'output ONLY "native_translation" and skip the other two fields. Spend the reflection budget on the lines ' +
            'that genuinely sound machine-translated.\n' +
            '</instructions>'
        );
        lines.push(
            '<output_format>\n' +
            'A single JSON object using EXACTLY the input keys. No commentary, no code fences.\n' +
            'A line that needs work:\n' +
            '{ "12": { "initial_translation": "...", "reflection": "...", "native_translation": "..." } }\n' +
            'A line that is already natural:\n' +
            '{ "13": { "native_translation": "..." } }\n' +
            'Every key MUST contain "native_translation".\n' +
            '</output_format>'
        );
    } else {
        lines.push(
            '<output_format>\n' +
            'A single JSON object using EXACTLY the input keys, values are the translated strings. ' +
            'No commentary, no code fences.\n' +
            '{\n  "0": "translated entry",\n  "1": "translated entry"\n}\n' +
            '</output_format>'
        );
    }

    return lines.join('\n\n');
}

/**
 * User message for one batch: the index-keyed JSON payload, optionally preceded
 * by read-only neighbouring lines. The context block is what fixes translations
 * that are individually correct but wrong for the conversation — a batch of 5
 * sentences ripped out of a meeting has no idea what "it" refers to.
 */
export function buildUserContent(payload, { before, after } = {}) {
    const blocks = [];
    if (before?.length || after?.length) {
        const render = list => list.map(l => (l.dst ? `${l.src}\n  -> ${l.dst}` : l.src)).join('\n');
        const parts = [];
        if (before?.length) parts.push('Lines immediately BEFORE this batch:\n' + render(before));
        if (after?.length) parts.push('Lines immediately AFTER this batch:\n' + render(after));
        blocks.push(
            '<context>\n' +
            'Reference only — for pronouns, continuity and terminology. Do NOT translate or output these.\n\n' +
            parts.join('\n\n') +
            '\n</context>'
        );
    }
    blocks.push('<subtitles>\n' + JSON.stringify(payload) + '\n</subtitles>');
    if (blocks.length > 1) {
        blocks.push('Translate ONLY the entries inside <subtitles> and reply with their keys.');
    }
    return blocks.join('\n\n');
}

// ─── Response handling ───────────────────────────────────────────────────────

/**
 * Tolerant JSON parse: models love ```json fences, stray prose, trailing commas,
 * and — the expensive one — replies truncated mid-object at the token cap.
 * Salvaging a truncated reply keeps the entries that did arrive instead of
 * spending a whole extra round-trip on them.
 */
export function parseLoose(text) {
    if (typeof text !== 'string') return null;
    let t = text.trim();
    const fence = t.match(/```(?:json)?\s*([\s\S]*?)```/);
    if (fence) t = fence[1].trim();

    const start = t.indexOf('{');
    if (start === -1) return null;
    const body = t.slice(start);

    const candidates = [];
    const end = body.lastIndexOf('}');
    if (end > 0) candidates.push(body.slice(0, end + 1));
    // Truncated: cut back to the last complete entry and close the object.
    const lastComplete = Math.max(body.lastIndexOf('",'), body.lastIndexOf('},'));
    if (lastComplete > 0) candidates.push(body.slice(0, lastComplete + 1) + '}');

    for (const candidate of candidates) {
        for (const attempt of [candidate, candidate.replace(/,\s*([}\]])/g, '$1')]) {
            try {
                const parsed = JSON.parse(attempt);
                if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed;
            } catch { /* try the next shape */ }
        }
    }
    return null;
}

/**
 * The usable translation out of one response value: a plain string (standard
 * mode) or the "native_translation" of a reflection object — falling back to the
 * draft when the model judged it already natural and skipped the rewrite.
 */
export function normalizeValue(v) {
    if (typeof v === 'string' && v.trim()) return v.trim();
    if (v && typeof v === 'object') {
        const cand = v.native_translation ?? v.native ?? v.initial_translation ?? v.initial ?? v.translation;
        if (typeof cand === 'string' && cand.trim()) return cand.trim();
    }
    return null;
}

/**
 * VideoCaptioner's agent loop, with partial results banked between rounds.
 *
 * `call(messages)` performs one round-trip. `onPartial(map)` fires as soon as
 * any key resolves, so the UI can paint the lines that came back while a
 * corrective round is still chasing the stragglers. Returns { values, missing }.
 */
export async function runAgentLoop({ system, userContent, payload, call, maxRounds = 3, onPartial, shouldStop }) {
    const keys = Object.keys(payload);
    const messages = [
        { role: 'system', content: system },
        { role: 'user', content: userContent },
    ];
    const values = {};
    let lastError = null;

    for (let round = 0; round < maxRounds; round++) {
        if (shouldStop?.()) break;

        let raw = null;
        try {
            raw = await call(messages);
        } catch (err) {
            lastError = err;
            // A transport failure on the first round is fatal for this batch —
            // there is nothing to correct, and retrying blind costs latency the
            // realtime path cannot spare.
            break;
        }
        if (shouldStop?.()) break;

        const parsed = parseLoose(raw);
        let gained = 0;
        if (parsed) {
            for (const k of keys) {
                if (values[k] !== undefined) continue;
                const v = normalizeValue(parsed[k]);
                if (v !== null) {
                    values[k] = v;
                    gained++;
                }
            }
        }
        if (gained > 0) onPartial?.(values);

        const missing = keys.filter(k => values[k] === undefined);
        if (missing.length === 0) return { values, missing: [], error: null };
        if (round === maxRounds - 1) break;

        // Replay the model's own reply as an assistant turn so it can see what
        // it got wrong (VideoCaptioner's feedback loop), then ask for ONLY the
        // keys still missing — a fraction of the output tokens of a full re-ask.
        messages.push({ role: 'assistant', content: String(raw ?? '').slice(0, 4000) });
        messages.push({
            role: 'user',
            content:
                `Your reply was missing ${missing.length} of ${keys.length} entries.\n` +
                'Reply with ONLY a JSON object containing exactly these keys, same rules as before ' +
                '(no extra keys, no commentary, no code fences):\n' +
                JSON.stringify(Object.fromEntries(missing.map(k => [k, payload[k]]))),
        });
    }

    return { values, missing: keys.filter(k => values[k] === undefined), error: lastError };
}

/** One chat round-trip through the Rust bridge (CSP/CORS live there). */
export function callLLM(cfg, messages, temperature) {
    return invoke('llm_chat', {
        baseUrl: cfg.baseUrl,
        apiKey: cfg.apiKey,
        model: cfg.model,
        messages,
        temperature: temperature ?? 0.3,
    });
}

// ─── Repeat cache ────────────────────────────────────────────────────────────

/**
 * Short lines repeat constantly in speech ("네", "okay", "thank you", "uh-huh")
 * and each one otherwise costs a full round-trip. Only SHORT entries are cached:
 * they are the high-hit-rate ones, and they are also the ones whose translation
 * does not meaningfully depend on the surrounding context.
 */
export class RewriteCache {
    constructor(limit = 400, maxLen = 40) {
        this.limit = limit;
        this.maxLen = maxLen;
        this._map = new Map();
    }

    cacheable(text) {
        return typeof text === 'string' && text.length <= this.maxLen;
    }

    _key(sig, dir, text) {
        return `${sig}|${dir}|${text.trim().toLowerCase()}`;
    }

    get(sig, dir, text) {
        if (!this.cacheable(text)) return null;
        const key = this._key(sig, dir, text);
        const hit = this._map.get(key);
        if (hit === undefined) return null;
        // Refresh recency (Map preserves insertion order → cheap LRU).
        this._map.delete(key);
        this._map.set(key, hit);
        return hit;
    }

    set(sig, dir, text, value) {
        if (!this.cacheable(text) || !value) return;
        this._map.set(this._key(sig, dir, text), value);
        while (this._map.size > this.limit) {
            this._map.delete(this._map.keys().next().value);
        }
    }

    clear() {
        this._map.clear();
    }
}

/**
 * Signature of everything that changes what a translation should look like.
 * Cache entries made under one glossary/brief/model must not be served under
 * another (VideoCaptioner folds the same fields into its disk cache key).
 */
export function settingsSignature(cfg, brief) {
    const parts = [
        cfg.model,
        cfg.reflection ? 'r1' : 'r0',
        JSON.stringify(cfg.terms || []),
        JSON.stringify(cfg.generalContext || []),
        cfg.promptExtra || '',
        brief || '',
    ].join('');
    // FNV-1a — short, stable, and this only has to separate configurations.
    let h = 0x811c9dc5;
    for (let i = 0; i < parts.length; i++) {
        h ^= parts.charCodeAt(i);
        h = Math.imul(h, 0x01000193);
    }
    return (h >>> 0).toString(36);
}

// ─── Conversation brief (VideoCaptioner's _build_global_context) ──────────────

export const BRIEF_MAX_CHARS = 12000;

/** Head/middle/tail sample so a long transcript still fits one brief call. */
export function sampleTranscript(lines, maxChars = BRIEF_MAX_CHARS) {
    const full = lines.join('\n');
    if (full.length <= maxChars) return full;
    const third = Math.floor(maxChars / 3);
    const midStart = Math.floor((full.length - third) / 2);
    return full.slice(0, third) +
        '\n...\n' + full.slice(midStart, midStart + third) +
        '\n...\n' + full.slice(-third);
}

/**
 * One call over the transcript so far, producing the topic/tone/glossary brief
 * every batch then carries. Best-effort: on failure the caller keeps its old
 * brief (or none) and translation proceeds — this must never block the pipeline.
 */
export async function buildBrief(lines, cfg, call = callLLM) {
    if (!lines || lines.length === 0) return '';
    const toName = langName(cfg.targetLanguage);
    const system =
        'You prepare a translation brief for a live conversation transcript. Output a compact brief ' +
        '(max 200 words) with these sections and nothing else:\n' +
        'TOPIC — what is being discussed.\n' +
        'TONE & REGISTER — formal/casual, and who is speaking to whom.\n' +
        `GLOSSARY — recurring names, products and jargon, with the rendering to use in ${toName}.\n` +
        'NOTES — anything a translator would otherwise get wrong (ambiguous pronouns, running jokes, acronyms).';
    try {
        const brief = await call(
            cfg,
            [
                { role: 'system', content: system },
                { role: 'user', content: sampleTranscript(lines) },
            ],
            0.2
        );
        return (brief || '').trim().slice(0, 4000);
    } catch (err) {
        console.warn('[rewrite-core] brief failed, continuing without it:', err);
        return '';
    }
}
