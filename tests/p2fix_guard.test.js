// 检索守卫修正:余额类 429 进冷却、HTML 拦截页不冷却不重试、错误里的 key 原文脱敏、跳过重排的试装判定
const test = require("node:test");
const assert = require("node:assert/strict");

const {
    classifyHttp,
    shouldEnterCooldown,
    requestEmbedding,
    redactKey,
    simulateAllocation,
    decideRerankSkip,
} = require("../retrieval_guard");

function resp(status, body, headers = {}) {
    const text = typeof body === "string" ? body : JSON.stringify(body);
    return {
        ok: status >= 200 && status < 300,
        status,
        headers: { get: (k) => headers[String(k).toLowerCase()] ?? null },
        text: async () => text,
        json: async () => JSON.parse(text),
    };
}

test("429 carrying a balance signal is quota and enters cooldown; plain 429 stays rate_limit", () => {
    const openaiQuota = {
        error: {
            message: "You exceeded your current quota, please check your plan and billing details.",
            type: "insufficient_quota",
            code: "insufficient_quota",
        },
    };
    const q = classifyHttp(429, JSON.stringify(openaiQuota));
    assert.equal(q.category, "quota");
    assert.equal(shouldEnterCooldown({ category: q.category }), true);
    assert.equal(classifyHttp(429, JSON.stringify({ message: "余额不足,请充值" })).category, "quota");
    assert.equal(classifyHttp(429, JSON.stringify({ message: "Rate limit reached for requests" })).category, "rate_limit");
});

test("401/403 HTML interception pages do not enter cooldown and are not retried", async () => {
    const html = "<!DOCTYPE html><html><head><title>Attention Required</title></head><body>blocked</body></html>";
    const cls = classifyHttp(403, html);
    assert.equal(cls.category, "network");
    assert.equal(cls.reason, "intercepted_html");
    assert.equal(shouldEnterCooldown({ category: cls.category, reason: cls.reason }), false);
    assert.match(cls.message, /疑似代理/);
    // 服务商的 JSON / 纯文本拒绝仍是鉴权类,照常冷却
    assert.equal(classifyHttp(401, JSON.stringify({ message: "Invalid token" })).category, "auth");
    assert.equal(classifyHttp(401, "Invalid token").category, "auth");

    let calls = 0;
    const fetchImpl = async () => {
        calls++;
        return resp(403, html);
    };
    const { runWithRetry } = require("../retrieval_guard");
    await assert.rejects(
        runWithRetry(
            () => requestEmbedding("q", { url: "https://e.test/v1", key: "kkkkkkkk", model: "m" }, { fetchImpl, timeoutMs: 2000 }),
            { maxAttempts: 3, sleep: async () => {} },
        ),
        (e) => e.category === "network" && e.reason === "intercepted_html",
    );
    assert.equal(calls, 1, "intercepted page must not be retried");
});

test("the key actually used is redacted from error messages whatever its format", async () => {
    const key = "jina_ABCDEF1234567890";
    const fetchImpl = async () => resp(401, JSON.stringify({ message: `Invalid API key: ${key}` }));
    await assert.rejects(
        requestEmbedding("q", { url: "https://e.test/v1", key, model: "m" }, { fetchImpl, timeoutMs: 2000 }),
        (e) => {
            assert.ok(!e.message.includes(key), e.message);
            assert.match(e.message, /\*\*\*/);
            return true;
        },
    );
    const netFetch = async () => {
        const err = new TypeError("fetch failed");
        err.cause = { code: `EFOO ${key}` };
        throw err;
    };
    await assert.rejects(
        requestEmbedding("q", { url: "https://e.test/v1", key, model: "m" }, { fetchImpl: netFetch, timeoutMs: 2000 }),
        (e) => !e.message.includes(key),
    );
    assert.equal(redactKey(`a ${encodeURIComponent("k/+=?x1")} b`, "k/+=?x1"), "a *** b");
    assert.equal(redactKey("short", "ab"), "short");
});

test("rerank is skipped only when a dry run of the real allocation fits every candidate", () => {
    const doc = (id, tags = []) => ({ item: { id, metadata: { tags } } });
    const docs = [doc("a"), doc("b"), doc("c"), doc("d")];
    const base = { count: 2 };
    const imp = { count: 2, labels: ["Important"] };
    // 名额 2+2=4 与候选数相同,但 Important 只收带标签的:只装得进 2 条,必须重排
    assert.equal(simulateAllocation(docs, base, imp), 2);
    assert.equal(decideRerankSkip({ docCount: 4, quota: 4, allFit: false }), null);
    // 全部装得进才跳过
    const tagged = [doc("a"), doc("b"), doc("c", ["important"]), doc("d", ["Important"])];
    assert.equal(simulateAllocation(tagged, base, imp), 4);
    assert.equal(decideRerankSkip({ docCount: 4, quota: 4, allFit: true }), "few_candidates");
    // 已被前面步骤用掉的条目不算装进
    assert.equal(simulateAllocation(tagged, base, imp, new Set(["a"])), 3);
});
