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

// ─── Local language detection ────────────────────────────────────────────────

/**
 * Scripts that identify a language on sight. Order matters: Japanese text is
 * full of kanji and Korean text can contain hanja, so kana and hangul are
 * tested before the shared Han block — otherwise both would come out as "zh".
 */
const SCRIPT_RANGES = [
    ['ko', /[가-힯ᄀ-ᇿ㄰-㆏]/g],
    ['ja', /[぀-ゟ゠-ヿ]/g],
    ['th', /[฀-๿]/g],
    ['ru', /[Ѐ-ӿ]/g],
    ['zh', /[一-鿿㐀-䶿]/g],
];

/** Letters written with the Latin alphabet, including every Vietnamese form.
 *  Spelled as explicit blocks: the naive `À-ỹ` range also swallows Greek,
 *  Cyrillic, Thai and Hangul Jamo, which would double-count them as Latin. */
const LATIN_LETTER = /[A-Za-zÀ-ɏḀ-ỿ]/g;

/** Vietnamese is the one Latin-script language here with unmistakable letters. */
const VI_CHARS = /[ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]/i;
/** Undiacriticized Vietnamese and English are separated by function words. */
const VI_WORDS = /\b(la|va|cua|khong|duoc|toi|nguoi|nhung|cho|voi|nay|thi|nhu|se|da|co|minh|ban|rat|cung|mot)\b/;
const EN_WORDS = /\b(the|and|is|are|was|to|of|that|you|it|in|for|we|this|with|have|but|on|be)\b/;

/**
 * Best-effort language of a line, from the text alone.
 *
 * This exists because the engine's own tag is not always there — Soniox only
 * fills `language` on some frames, and it never survived the session round-trip
 * at all before the `lang` field was added to the Rust segment struct. Without a
 * language, the two rules that make the rewrite fast and correct both go dead:
 * "already in the target language → don't send it" never fires, and every prompt
 * falls back to "specializing in Vietnamese" instead of "Korean → Vietnamese".
 *
 * Dominance, not first-match: one Korean product name inside a Vietnamese
 * sentence must not flip the whole line to Korean. Returns '' when genuinely
 * unsure — callers treat that as "translate it", so a miss can never silently
 * drop work.
 */
export function detectLang(text) {
    if (typeof text !== 'string') return '';
    const s = text.trim();
    if (!s) return '';

    let best = '';
    let bestCount = 0;
    let scripted = 0;
    for (const [code, re] of SCRIPT_RANGES) {
        const n = (s.match(re) || []).length;
        scripted += n;
        if (n > bestCount) {
            bestCount = n;
            best = code;
        }
    }
    const latin = (s.match(LATIN_LETTER) || []).length;
    const letters = scripted + latin;
    if (letters === 0) return '';                       // digits/punctuation only
    if (bestCount / letters >= 0.3) return best;
    if (latin / letters < 0.6) return '';               // mixed, nothing dominant

    if (VI_CHARS.test(s)) return 'vi';
    const lower = s.toLowerCase();
    if (VI_WORDS.test(lower)) return 'vi';
    if (EN_WORDS.test(lower)) return 'en';
    return '';
}

/** The engine's own tag when it gave one, else the local guess. */
export function resolveLang(engineTag, text) {
    return normalizeLang(engineTag) || detectLang(text);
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

// ─── Sentence assembly ───────────────────────────────────────────────────────

/**
 * Soniox finalizes tokens as it hears them, so one "segment" is whatever became
 * final in a single WebSocket frame — a clause fragment, not a sentence. Real
 * sessions come out at a median of 13–22 characters per segment:
 *
 *     "근데 패치 경우에는"  "그 5분 전에 정리원 통해서"  "저한테 그 내부 이슈로"
 *
 * Handing those to a translator one at a time is the whole "sai ngữ cảnh"
 * problem — no model can translate "저한테 그 내부 이슈로" correctly, because in
 * isolation it does not mean anything. It is also the "chậm" problem: an hour of
 * speech becomes ~800 fragments and hundreds of round-trips.
 *
 * VideoCaptioner never translates raw ASR output either — `core/split/split.py`
 * reassembles it into whole sentences first, and only then batches. These
 * helpers are that step, for a stream instead of a finished file.
 */

/** Terminal punctuation, allowing a closing quote/bracket after it. */
const SENTENCE_END = /[.!?。．！？…‥]["'”’»)\]]*$/;

/** Soft cap so an unpunctuated monologue still gets cut somewhere sensible. */
export const SENTENCE_MAX_CHARS = 220;

export function endsSentence(text) {
    return SENTENCE_END.test(String(text || '').trimEnd());
}

/** Fragments carry Soniox's own leading spaces, so raw concatenation restores
 *  the original spacing exactly — CJK stays tight, Korean/Latin keep their gaps. */
function joinParts(parts) {
    return parts.map(p => p.text).join('').trim();
}

/**
 * One assembled sentence: the text to translate plus every segment id it came
 * from, so the result can be attached back to all of them.
 */
function makeUnit(parts) {
    const text = joinParts(parts);
    return {
        ids: parts.map(p => p.id),
        text,
        speaker: parts[0].speaker ?? null,
        lang: resolveLang(parts.find(p => p.lang)?.lang, text),
    };
}

/**
 * Group already-collected fragments into sentences (offline path — the whole
 * transcript is known, so no timers are involved).
 */
export function groupSentences(parts, maxChars = SENTENCE_MAX_CHARS) {
    const units = [];
    let cur = [];
    let len = 0;
    for (const part of parts) {
        const text = String(part.text || '');
        if (!text.trim()) continue;
        // A change of speaker starts a new sentence: two people's half-lines are
        // not one utterance, however the punctuation happens to fall.
        if (cur.length > 0 && part.speaker != null && cur[0].speaker != null && part.speaker !== cur[0].speaker) {
            units.push(makeUnit(cur));
            cur = [];
            len = 0;
        }
        cur.push(part);
        len += text.length;
        if (endsSentence(text) || len >= maxChars) {
            units.push(makeUnit(cur));
            cur = [];
            len = 0;
        }
    }
    if (cur.length > 0) units.push(makeUnit(cur));
    return units;
}

/**
 * Streaming version: fragments arrive one at a time and a sentence closes on
 * terminal punctuation, a speaker change, the length cap, or a pause.
 *
 * The pause timer is what keeps an unpunctuated trailing fragment from sitting
 * in the buffer forever. It costs up to `gapMs` of extra latency on lines that
 * do not end cleanly — paid back many times over by translating a whole sentence
 * in one request instead of four fragments in four.
 */
export class SentenceAggregator {
    constructor({ maxChars = SENTENCE_MAX_CHARS, gapMs = 900, onFlush = null } = {}) {
        this.maxChars = maxChars;
        this.gapMs = gapMs;
        this.onFlush = onFlush;
        this._parts = [];
        this._len = 0;
        this._timer = null;
    }

    get pending() {
        return this._parts.length;
    }

    /** `part` = { id, text, speaker, lang } — one finalized Soniox fragment. */
    push(part) {
        const text = String(part?.text || '');
        if (!text.trim()) return;

        const head = this._parts[0];
        if (head && part.speaker != null && head.speaker != null && part.speaker !== head.speaker) {
            this._emit();
        }

        this._parts.push({ ...part, text });
        this._len += text.length;

        if (endsSentence(text) || this._len >= this.maxChars) {
            this._emit();
            return;
        }
        this._arm();
    }

    /** Close whatever is buffered right now (end of utterance, stop, teardown). */
    flush() {
        this._emit();
    }

    /** Drop everything without emitting — the buffered text is being abandoned. */
    reset() {
        this._disarm();
        this._parts = [];
        this._len = 0;
    }

    _arm() {
        this._disarm();
        this._timer = setTimeout(() => {
            this._timer = null;
            this._emit();
        }, this.gapMs);
    }

    _disarm() {
        if (this._timer) {
            clearTimeout(this._timer);
            this._timer = null;
        }
    }

    _emit() {
        this._disarm();
        if (this._parts.length === 0) return;
        const parts = this._parts;
        this._parts = [];
        this._len = 0;
        this.onFlush?.(makeUnit(parts));
    }
}

/**
 * Pack sentences into requests by character budget, not by a fixed count.
 *
 * Conversation is mostly short turns — "네.", "오케이.", "vâng ạ" — and sending
 * five of those per request wastes a whole round-trip on ~30 characters. A
 * budget lets a burst of backchannels ride along in one call while a batch of
 * long sentences still stops at `maxUnits`. Callers group by direction first,
 * so every batch keeps one unambiguous "X → Y".
 */
export function packBatches(units, { maxUnits = 10, maxChars = 900, textOf = u => u.text } = {}) {
    const batches = [];
    let cur = [];
    let len = 0;
    for (const u of units) {
        const n = (textOf(u) || '').length;
        if (cur.length > 0 && (cur.length >= maxUnits || len + n > maxChars)) {
            batches.push(cur);
            cur = [];
            len = 0;
        }
        cur.push(u);
        len += n;
    }
    if (cur.length > 0) batches.push(cur);
    return batches;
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
        // The entries in one request are consecutive turns of the same
        // conversation, not independent sentences. VideoCaptioner's reflect
        // prompt calls this out explicitly and it is the difference between a
        // batch that reads as dialogue and one that reads as a word list.
        '- The entries are CONSECUTIVE lines of one conversation: resolve pronouns and elisions from the ' +
            'surrounding lines, and make sure they read as a continuous exchange when read in order.',
        '- These are speech transcripts: keep names, numbers, units and dates exact, and keep the speaker\'s ' +
            'register — do not tidy casual speech into formal prose.',
    ];
    if (speech) {
        guidelines.push(
            '- An entry may end mid-sentence; translate what is there and do not add ellipsis — the next entry continues it.'
        );
    } else {
        guidelines.push(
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
        // VideoCaptioner's reflect.md ships a worked example, and it earns its
        // tokens twice over: it pins the mixed-shape JSON (some keys with three
        // fields, some with one) that the format alone tends to get wrong, and it
        // shows what a reflection is actually FOR — carrying a thought across
        // consecutive lines rather than polishing each one in isolation.
        lines.push(
            '<example>\n' +
            'Input:\n' +
            '{ "4": "인생은 마라톤이에요", "5": "얼마나 빨리 뛰는지가 중요한 게 아니라", "6": "네" }\n' +
            'Output:\n' +
            '{\n' +
            '  "4": {\n' +
            '    "initial_translation": "Cuộc đời giống như một cuộc chạy marathon.",\n' +
            '    "reflection": "Accurate but closes the thought with a full stop, when line 5 continues it. ' +
            'A dash keeps the two lines reading as one sentence, and the direct metaphor is stronger than the simile.",\n' +
            '    "native_translation": "Cuộc đời là một cuộc chạy marathon —"\n' +
            '  },\n' +
            '  "5": { "native_translation": "không phải chạy nhanh đến đâu mới là quan trọng," },\n' +
            '  "6": { "native_translation": "Vâng." }\n' +
            '}\n' +
            'Note keys 5 and 6: already natural, so only "native_translation" — no reflection budget spent.\n' +
            '</example>'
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
