// 检索侧外部调用(嵌入 / 重排)的错误分类、重试规则、凭据冷却与总预算。
// 纯逻辑与可注入的 fetch / 时钟,供 index.js 使用,也供 tests/ 直接 require。
// 约束:任何日志与错误文字都不得出现 key 明文,凭据只以哈希指纹出现。
const crypto = require("node:crypto");

// 八类错误。cooldown / aborted 不是服务商错误:前者是冷却期内主动不发请求,
// 后者是客户端已断开、本轮结果无人接收。
const CATEGORIES = Object.freeze([
    "auth",
    "quota",
    "rate_limit",
    "bad_request",
    "server",
    "timeout",
    "network",
    "contract",
]);
const RETRYABLE = new Set(["rate_limit", "server", "timeout", "network"]);
const COOLDOWN_CATEGORIES = new Set(["auth", "quota"]);

const RETRY_AFTER_CAP_MS = 5000;
const RATE_LIMIT_DEFAULT_WAIT_MS = 1000;
const DEFAULT_COOLDOWN_MINUTES = 30;
const BUDGET_DEFAULT_MS = 24000;
const BUDGET_MIN_MS = 5000;
// 前端 /query 超时是 30 秒,预算上限必须留出回包余量
const BUDGET_MAX_MS = 28000;

// 硅基官方错误页没有列出余额不足的状态码与错误码;社区报错为 403 + 余额文字,
// 另见错误码 30001。文字匹配刻意不收单独的 insufficient,避免把"权限不足"判成余额。
const QUOTA_CODES = new Set(["30001"]);
const QUOTA_TEXT_RE =
    /余额|欠费|充值|balance|recharge|arrears|payment required|insufficient[\s_-]*(?:balance|funds?|credits?|quota)/i;

const NETWORK_CODES = new Set([
    "ECONNRESET",
    "ECONNREFUSED",
    "ENOTFOUND",
    "EAI_AGAIN",
    "EPIPE",
    "EHOSTUNREACH",
    "ENETUNREACH",
    "ECONNABORTED",
    "CERT_HAS_EXPIRED",
    "UNABLE_TO_VERIFY_LEAF_SIGNATURE",
    "DEPTH_ZERO_SELF_SIGNED_CERT",
]);
const TIMEOUT_CODES = new Set([
    "ETIMEDOUT",
    "UND_ERR_CONNECT_TIMEOUT",
    "UND_ERR_HEADERS_TIMEOUT",
    "UND_ERR_BODY_TIMEOUT",
]);

class RetrievalError extends Error {
    constructor(category, message, info = {}) {
        super(message);
        this.name = "RetrievalError";
        this.isRetrievalError = true;
        this.category = category;
        this.reason = info.reason ?? null;
        this.status = info.status ?? null;
        this.code = info.code ?? null;
        this.retryAfterMs = info.retryAfterMs ?? null;
        this.until = info.until ?? null;
        this.fp = info.fp ?? null;
        this.attempts = info.attempts ?? null;
    }
}

function redactSecrets(text) {
    return String(text ?? "")
        .replace(/(Bearer\s+)[^\s"',;]+/gi, "$1***")
        .replace(/\bsk-[A-Za-z0-9_\-]{6,}/g, "sk-***");
}

// 本次请求实际用到的 key 原文(含 URL 编码形式)一律替换成 ***,不依赖 key 的格式
function redactKey(text, key) {
    let s = String(text ?? "");
    const k = String(key ?? "");
    if (k.length < 4) return s;
    for (const form of new Set([k, encodeURIComponent(k)])) {
        if (form) s = s.split(form).join("***");
    }
    return s;
}

function redactAll(text, key) {
    return redactSecrets(redactKey(text, key));
}

// 服务商错误体:JSON 取 code/type/message;HTML 拦截页(代理、防火墙、CDN)标 looksHtml
function extractProviderError(bodyText) {
    const raw = String(bodyText ?? "");
    let code = null;
    let type = null;
    let message = "";
    let isJson = false;
    try {
        const j = JSON.parse(raw);
        if (j && typeof j === "object") {
            isJson = true;
            code = j.code ?? j.error?.code ?? j.error_code ?? null;
            type = j.error?.type ?? j.type ?? null;
            message =
                j.message ??
                j.error?.message ??
                (typeof j.error === "string" ? j.error : null) ??
                j.detail ??
                "";
            if (typeof message !== "string") message = JSON.stringify(message);
        }
    } catch (e) {
        message = raw.replace(/<[^>]*>?/gm, " ");
    }
    const looksHtml = !isJson && /<\s*(!doctype|html|head|body|title|script|div|center|h1)\b/i.test(raw);
    message = redactSecrets(message).replace(/\s+/g, " ").trim().slice(0, 200);
    if (code !== null && typeof code !== "string" && typeof code !== "number")
        code = null;
    if (type !== null && typeof type !== "string") type = null;
    return { code, type, message, isJson, looksHtml };
}

function isQuotaSignal(code, message, type = null) {
    if (code !== null && code !== undefined && QUOTA_CODES.has(String(code)))
        return true;
    for (const s of [code, type, message]) {
        if (s !== null && s !== undefined && QUOTA_TEXT_RE.test(String(s))) return true;
    }
    return false;
}

function classifyHttp(status, bodyText = "") {
    const s = Number(status);
    const { code, type, message, looksHtml } = extractProviderError(bodyText);
    let category;
    let reason = null;
    if (s === 402) category = "quota";
    else if (
        (s === 400 || s === 401 || s === 403 || s === 429) &&
        isQuotaSignal(code, message, type)
    )
        category = "quota";
    else if ((s === 401 || s === 403) && looksHtml) {
        // HTML 拦截页不是服务商拒绝凭据:不进冷却,也不重试(见 noRetry)
        category = "network";
        reason = "intercepted_html";
    } else if (s === 401 || s === 403) category = "auth";
    else if (s === 429) category = "rate_limit";
    else if (s === 408) category = "timeout";
    else if (s >= 500) category = "server";
    else if (s >= 400) category = "bad_request";
    else category = "contract";
    return {
        category,
        reason,
        status: Number.isFinite(s) ? s : null,
        code: code ?? null,
        message:
            reason === "intercepted_html"
                ? `非服务商响应(HTTP ${s} HTML 页面,疑似代理/防火墙拦截)${message ? `: ${message.slice(0, 120)}` : ""}`
                : message || `HTTP ${s}`,
    };
}

// ctx.clientAbort:外部信号(响应连接已断)触发;ctx.budgetAbort:本次超时由总预算压缩而来
function classifyException(err, ctx = {}) {
    if (err && err.isRetrievalError && typeof err.category === "string") {
        return { category: err.category, reason: err.reason ?? null };
    }
    const name = err?.name || "";
    if (name === "AbortError" || name === "TimeoutError") {
        if (ctx.clientAbort) return { category: "aborted", reason: "client_closed" };
        if (ctx.budgetAbort) return { category: "timeout", reason: "budget" };
        return { category: "timeout", reason: "request" };
    }
    const code = String(err?.cause?.code || err?.code || "");
    if (TIMEOUT_CODES.has(code)) return { category: "timeout", reason: code };
    if (NETWORK_CODES.has(code) || /^UND_ERR_/.test(code))
        return { category: "network", reason: code };
    if (name === "SyntaxError") return { category: "contract", reason: "invalid_json" };
    // 地址写错(缺协议头等)是配置问题,重试无用
    if (code === "ERR_INVALID_URL" || /Failed to parse URL|Invalid URL/i.test(String(err?.message || "")))
        return { category: "bad_request", reason: "invalid_url" };
    // undici 对连接层失败一律抛 TypeError('fetch failed'),具体原因在 cause 上
    return { category: "network", reason: name === "TypeError" ? "fetch_failed" : "unknown" };
}

function isRetryable(category) {
    return RETRYABLE.has(category);
}

// 只有服务商拒绝了凭据(鉴权/余额)才冷却;本地没填 key/url 不是凭据问题,冷却只会掩盖配置错误
function shouldEnterCooldown(err) {
    return !!err && COOLDOWN_CATEGORIES.has(err.category) && err.reason !== "missing_config";
}

function parseRetryAfter(value, nowMs = Date.now()) {
    if (value === null || value === undefined) return null;
    const s = String(value).trim();
    if (!s) return null;
    let ms = null;
    if (/^\d+(\.\d+)?$/.test(s)) {
        ms = Math.round(Number(s) * 1000);
    } else {
        const t = Date.parse(s);
        if (Number.isFinite(t)) ms = Math.max(0, t - nowMs);
    }
    if (ms === null || !Number.isFinite(ms)) return null;
    return Math.min(RETRY_AFTER_CAP_MS, Math.max(0, ms));
}

function hostOf(url) {
    try {
        return new URL(String(url)).host.toLowerCase();
    } catch (e) {
        return String(url || "")
            .replace(/^[a-z][a-z0-9+.-]*:\/\//i, "")
            .split(/[/?#]/)[0]
            .toLowerCase();
    }
}

function fingerprint(url, model, key) {
    return crypto
        .createHash("sha256")
        .update(`${hostOf(url)}|${String(model ?? "")}|${String(key ?? "")}`)
        .digest("hex")
        .slice(0, 12);
}

function normalizeGuardPrefs(raw, fallback = null) {
    const base = fallback || {
        cooldown_enabled: true,
        cooldown_minutes: DEFAULT_COOLDOWN_MINUTES,
        embed_guard_enabled: true,
    };
    if (!raw || typeof raw !== "object") return { ...base };
    const minutes = Number(raw.cooldown_minutes);
    return {
        cooldown_enabled: raw.cooldown_enabled !== false,
        cooldown_minutes:
            Number.isFinite(minutes) && minutes > 0
                ? Math.min(1440, Math.max(1, minutes))
                : DEFAULT_COOLDOWN_MINUTES,
        embed_guard_enabled: raw.embed_guard_enabled !== false,
    };
}

class CooldownStore {
    constructor({ now = () => Date.now() } = {}) {
        this._now = now;
        this._map = new Map();
    }

    set(fp, info = {}) {
        const now = this._now();
        const minutes = Number.isFinite(Number(info.minutes))
            ? Number(info.minutes)
            : DEFAULT_COOLDOWN_MINUTES;
        const until = Number.isFinite(Number(info.until))
            ? Number(info.until)
            : now + minutes * 60000;
        const rec = {
            fp,
            channel: info.channel || "",
            category: info.category || "",
            since: now,
            until,
            status: info.status ?? null,
            code: info.code ?? null,
        };
        this._map.set(fp, rec);
        return { ...rec };
    }

    get(fp) {
        const rec = this._map.get(fp);
        if (!rec) return null;
        if (rec.until <= this._now()) {
            this._map.delete(fp);
            return null;
        }
        return { ...rec };
    }

    clear(fp) {
        if (fp) return this._map.delete(fp) ? 1 : 0;
        const n = this._map.size;
        this._map.clear();
        return n;
    }

    list() {
        const now = this._now();
        const out = [];
        for (const [fp, rec] of this._map) {
            if (rec.until <= now) {
                this._map.delete(fp);
                continue;
            }
            out.push({ ...rec });
        }
        return out.sort((a, b) => a.until - b.until);
    }
}

function clampBudgetMs(value) {
    const n = Number(value);
    if (!Number.isFinite(n) || n <= 0) return BUDGET_DEFAULT_MS;
    return Math.min(BUDGET_MAX_MS, Math.max(BUDGET_MIN_MS, Math.round(n)));
}

class Budget {
    constructor(budgetMs, { now = () => Date.now(), t0 = null } = {}) {
        this._now = now;
        this.t0 = t0 ?? now();
        this.budgetMs = budgetMs;
        this.exhausted = [];
    }

    elapsed() {
        return Math.max(0, this._now() - this.t0);
    }

    remaining() {
        return Math.max(0, this.budgetMs - this.elapsed());
    }

    // 单次外部调用的超时:不超过 capMs,且给后续步骤留出 reserveMs
    timeoutFor(capMs, reserveMs = 0) {
        return Math.max(0, Math.min(capMs, this.remaining() - reserveMs));
    }

    markExhausted(step) {
        if (!this.exhausted.includes(step)) this.exhausted.push(step);
    }

    snapshot() {
        return {
            budget_ms: this.budgetMs,
            used_ms: this.elapsed(),
            exhausted: [...this.exhausted],
        };
    }
}

// 重试规则:只有限流 / 服务端 / 超时 / 网络四类重试;限流按服务商等待时间
// (封顶 5 秒)只重试一次;被预算压缩出来的超时不重试;剩余预算不够再跑一次就停。
async function runWithRetry(attemptFn, options = {}) {
    const {
        maxAttempts = 3,
        budget = null,
        minAttemptMs = 1000,
        baseDelayMs = 800,
        sleep = (ms) => new Promise((r) => setTimeout(r, ms)),
        onRetry = null,
        signal = null,
    } = options;
    let lastErr = null;
    let rateLimitRetried = false;
    let attempts = 0;
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
        attempts++;
        try {
            return await attemptFn(attempt);
        } catch (e) {
            lastErr = e;
            const category = e?.category || classifyException(e).category;
            if (!isRetryable(category) || signal?.aborted) break;
            if (e?.reason === "budget" || e?.noRetry) break;
            if (attempt + 1 >= maxAttempts) break;
            let delay;
            if (category === "rate_limit") {
                if (rateLimitRetried) break;
                rateLimitRetried = true;
                delay = Math.min(
                    RETRY_AFTER_CAP_MS,
                    e?.retryAfterMs ?? RATE_LIMIT_DEFAULT_WAIT_MS,
                );
            } else {
                delay = baseDelayMs * (attempt + 1);
            }
            if (budget && budget.remaining() - delay < minAttemptMs) {
                if (lastErr && typeof lastErr === "object") lastErr.budgetStopped = true;
                break;
            }
            if (onRetry) {
                try {
                    onRetry(attempt, e, delay);
                } catch (_) {}
            }
            await sleep(delay);
        }
    }
    if (lastErr && typeof lastErr === "object") lastErr.attempts = attempts;
    throw lastErr;
}

// 本轮 Base + Important 要分配的名额
function rerankQuota(baseStep, importantStep) {
    const base = baseStep ? Number(baseStep.count) || 0 : 0;
    const imp =
        importantStep && Array.isArray(importantStep.labels)
            ? (Number(importantStep.count) || 0) * importantStep.labels.length
            : 0;
    return base + imp;
}

// 重排请求至少要有 1 秒超时,并给后续步骤留 1.5 秒;剩余预算低于两者之和就不发
const RERANK_MIN_BUDGET_MS = 2500;

// 按装盘规则试装(不改动入参):Base 取前 count 条未用的;Important 每个标签取前 count 条
// 带该标签且未用的。返回能装进的条数
function simulateAllocation(rankedItems, baseStep, importantStep, usedIds = null) {
    const used = new Set(usedIds || []);
    const idOf = (res) => res?.item?.id;
    let placed = 0;
    if (baseStep) {
        let added = 0;
        const cap = Number(baseStep.count) || 0;
        for (const res of rankedItems || []) {
            if (added >= cap) break;
            if (used.has(idOf(res))) continue;
            used.add(idOf(res));
            added++;
            placed++;
        }
    }
    if (importantStep && Array.isArray(importantStep.labels)) {
        const cap = Number(importantStep.count) || 0;
        for (const label of importantStep.labels) {
            let n = 0;
            const want = String(label).toLowerCase();
            for (const res of rankedItems || []) {
                if (n >= cap) break;
                if (used.has(idOf(res))) continue;
                const tags = (res?.item?.metadata?.tags || []).map((t) => String(t).toLowerCase());
                if (!tags.includes(want)) continue;
                used.add(idOf(res));
                n++;
                placed++;
            }
        }
    }
    return placed;
}

// 返回跳过原因,null 表示应当发起重排。allFit=按装盘规则试装后全部候选都能装进:
// 此时注入集合已是全部候选,重排只会改排序,省一次调用。未传 allFit 时退回按名额比较(旧口径)
function decideRerankSkip({
    aborted = false,
    cooldown = null,
    docCount = 0,
    quota = 0,
    allFit = undefined,
    budgetRemainingMs = null,
} = {}) {
    if (aborted) return "aborted";
    if (cooldown) return "cooldown";
    if (typeof allFit === "boolean" ? allFit : docCount <= quota) return "few_candidates";
    if (budgetRemainingMs !== null && budgetRemainingMs < RERANK_MIN_BUDGET_MS) return "budget";
    return null;
}

function validateEmbeddingPayload(data, expectedCount = 1) {
    if (!data || !Array.isArray(data.data)) {
        throw new RetrievalError("contract", "嵌入响应缺少 data 数组", {
            reason: "missing_data",
        });
    }
    if (data.data.length !== expectedCount) {
        throw new RetrievalError(
            "contract",
            `嵌入响应条数不符(期望 ${expectedCount},实得 ${data.data.length})`,
            { reason: "count_mismatch" },
        );
    }
    const out = [];
    for (const row of data.data) {
        const v = row?.embedding;
        if (!Array.isArray(v) || v.length === 0) {
            throw new RetrievalError("contract", "嵌入响应缺少 embedding 向量", {
                reason: "missing_vector",
            });
        }
        for (const x of v) {
            if (typeof x !== "number" || !Number.isFinite(x)) {
                throw new RetrievalError("contract", "嵌入向量含非有限数", {
                    reason: "non_finite",
                });
            }
        }
        out.push(v);
    }
    return out;
}

// 服务商文档没有承诺 results 按分数降序,也可能少于送审条数;由这里校验后自行排序
function validateRerankPayload(data, docCount) {
    const results = data?.results;
    if (!Array.isArray(results)) {
        throw new RetrievalError("contract", "重排响应缺少 results 数组", {
            reason: "missing_results",
        });
    }
    if (docCount > 0 && results.length === 0) {
        throw new RetrievalError("contract", "重排响应 results 为空", {
            reason: "empty_results",
        });
    }
    const seen = new Set();
    for (const r of results) {
        const idx = r?.index;
        if (!Number.isInteger(idx) || idx < 0 || idx >= docCount) {
            throw new RetrievalError("contract", "重排响应 index 越界或非整数", {
                reason: "bad_index",
            });
        }
        if (seen.has(idx)) {
            throw new RetrievalError("contract", "重排响应 index 重复", {
                reason: "duplicate_index",
            });
        }
        seen.add(idx);
        if (typeof r.relevance_score !== "number" || !Number.isFinite(r.relevance_score)) {
            throw new RetrievalError("contract", "重排响应 relevance_score 非有限数", {
                reason: "non_finite",
            });
        }
    }
    return results
        .map((r) => ({ index: r.index, relevance_score: r.relevance_score }))
        .sort((a, b) => b.relevance_score - a.relevance_score || a.index - b.index);
}

function timeoutMessage(channel, cls, timeoutMs) {
    const sec = Math.max(1, Math.round((timeoutMs || 0) / 1000));
    if (cls.reason === "budget") return `${channel}请求因检索总预算耗尽被中止(${sec}s)`;
    return `${channel}请求超时无响应(${sec}s),请检查代理节点或网络稳定性`;
}

async function postJson({ url, key, body, fetchImpl, signal, timeoutMs, budgetLimited, channel }) {
    const doFetch = fetchImpl || globalThis.fetch;
    const ms = Math.max(1, Math.floor(timeoutMs));
    const timeoutSignal = AbortSignal.timeout(ms);
    const combined = signal ? AbortSignal.any([signal, timeoutSignal]) : timeoutSignal;
    const t0 = Date.now();
    try {
        const res = await doFetch(url, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                Authorization: `Bearer ${key}`,
            },
            body: JSON.stringify(body),
            signal: combined,
        });
        if (!res.ok) {
            const text = await res.text().catch(() => "");
            const info = classifyHttp(res.status, redactKey(text, key));
            const retryAfter = parseRetryAfter(res.headers?.get?.("retry-after"));
            const httpErr = new RetrievalError(
                info.category,
                redactAll(
                    `${channel} HTTP ${info.status}${info.code != null ? ` (code ${info.code})` : ""}: ${info.message}`,
                    key,
                ),
                {
                    status: info.status,
                    code: typeof info.code === "string" ? redactKey(info.code, key) : info.code,
                    retryAfterMs: retryAfter,
                    reason: info.reason,
                },
            );
            if (info.reason === "intercepted_html") httpErr.noRetry = true;
            throw httpErr;
        }
        let data;
        try {
            data = await res.json();
        } catch (e) {
            if (e?.name === "AbortError" || e?.name === "TimeoutError") throw e;
            throw new RetrievalError("contract", `${channel}响应不是合法 JSON`, {
                status: res.status,
                reason: "invalid_json",
            });
        }
        return { data, ms: Date.now() - t0, status: res.status };
    } catch (e) {
        if (e && e.isRetrievalError) {
            if (e.ms == null) e.ms = Date.now() - t0;
            throw e;
        }
        const cls = classifyException(e, {
            clientAbort: !!signal?.aborted,
            budgetAbort: !!budgetLimited && timeoutSignal.aborted,
        });
        const msg =
            cls.category === "timeout"
                ? timeoutMessage(channel, cls, ms)
                : cls.category === "aborted"
                  ? `${channel}请求已中止(客户端断开)`
                  : `${channel}网络错误: ${redactAll(e?.cause?.code || e?.message || String(e), key).slice(0, 160)}`;
        const err = new RetrievalError(cls.category, redactKey(msg, key), { reason: cls.reason });
        err.ms = Date.now() - t0;
        throw err;
    }
}

async function requestEmbedding(input, config, opts = {}) {
    if (!config || !config.key || !config.url) {
        throw new RetrievalError("auth", "嵌入 API 配置缺失", { reason: "missing_config" });
    }
    const url = `${String(config.url).replace(/\/+$/, "")}/embeddings`;
    const { data, ms, status } = await postJson({
        url,
        key: config.key,
        body: { input, model: config.model },
        fetchImpl: opts.fetchImpl,
        signal: opts.signal,
        timeoutMs: opts.timeoutMs ?? 15000,
        budgetLimited: opts.budgetLimited,
        channel: "嵌入",
    });
    const [vector] = validateEmbeddingPayload(data, 1);
    return { vector, ms, status };
}

async function requestRerank(query, texts, config, opts = {}) {
    if (!config || !config.key || !config.url) {
        throw new RetrievalError("auth", "重排 API 配置缺失", { reason: "missing_config" });
    }
    const docs = Array.isArray(texts) ? texts : [];
    if (docs.length === 0) return { results: [], ms: 0, sent: 0 };
    const { data, ms } = await postJson({
        url: config.url,
        key: config.key,
        // 显式 top_n = 送审条数:文档未写缺省截断行为,不传可能丢掉排在后面的切片
        body: {
            model: config.model,
            query,
            documents: docs,
            top_n: docs.length,
            return_documents: false,
        },
        fetchImpl: opts.fetchImpl,
        signal: opts.signal,
        timeoutMs: opts.timeoutMs ?? (Number(config.timeout) || 30) * 1000,
        budgetLimited: opts.budgetLimited,
        channel: "重排",
    });
    const results = validateRerankPayload(data, docs.length);
    return { results, ms, sent: docs.length };
}

module.exports = {
    CATEGORIES,
    COOLDOWN_CATEGORIES,
    RETRY_AFTER_CAP_MS,
    DEFAULT_COOLDOWN_MINUTES,
    BUDGET_DEFAULT_MS,
    BUDGET_MIN_MS,
    BUDGET_MAX_MS,
    RetrievalError,
    redactSecrets,
    redactKey,
    redactAll,
    extractProviderError,
    isQuotaSignal,
    classifyHttp,
    classifyException,
    isRetryable,
    shouldEnterCooldown,
    parseRetryAfter,
    hostOf,
    fingerprint,
    normalizeGuardPrefs,
    CooldownStore,
    clampBudgetMs,
    Budget,
    runWithRetry,
    RERANK_MIN_BUDGET_MS,
    rerankQuota,
    simulateAllocation,
    decideRerankSkip,
    validateEmbeddingPayload,
    validateRerankPayload,
    requestEmbedding,
    requestRerank,
};
