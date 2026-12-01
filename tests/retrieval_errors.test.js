const test = require("node:test");
const assert = require("node:assert/strict");

const {
    classifyHttp,
    classifyException,
    isRetryable,
    parseRetryAfter,
    runWithRetry,
    Budget,
    RetrievalError,
    validateEmbeddingPayload,
    validateRerankPayload,
    requestEmbedding,
    requestRerank,
    rerankQuota,
    decideRerankSkip,
    RERANK_MIN_BUDGET_MS,
    redactSecrets,
    shouldEnterCooldown,
} = require("../retrieval_guard");

const FAKE_KEY = "sk-test-0000000000000000";

function jsonResponse(status, body, headers = {}) {
    const text = typeof body === "string" ? body : JSON.stringify(body);
    return {
        ok: status >= 200 && status < 300,
        status,
        headers: { get: (k) => headers[String(k).toLowerCase()] ?? null },
        text: async () => text,
        json: async () => JSON.parse(text),
    };
}

function stubFetch(responder) {
    const calls = [];
    const impl = async (url, init) => {
        calls.push({ url, init, body: JSON.parse(init.body) });
        return responder(url, init, calls.length);
    };
    impl.calls = calls;
    return impl;
}

test("http status table maps to the eight categories", () => {
    const cases = [
        [401, '{"message":"Invalid token"}', "auth"],
        [403, '{"code":20015,"message":"permission denied"}', "auth"],
        [403, '{"code":30001,"message":"Sorry, your account balance is insufficient"}', "quota"],
        [403, '{"message":"Your account balance is insufficient"}', "quota"],
        [400, '{"code":30001,"message":"x"}', "quota"],
        [402, "Payment Required", "quota"],
        [429, '{"message":"TPM limit reached"}', "rate_limit"],
        [400, '{"message":"input too long"}', "bad_request"],
        [404, "not found", "bad_request"],
        [413, "too large", "bad_request"],
        [422, "{}", "bad_request"],
        [500, "boom", "server"],
        [503, "<html>Service Unavailable</html>", "server"],
        [504, "gateway timeout", "server"],
    ];
    for (const [status, body, expected] of cases) {
        assert.equal(classifyHttp(status, body).category, expected, `${status} ${body}`);
    }
    const info = classifyHttp(403, '{"code":30001,"message":"balance insufficient"}');
    assert.equal(info.status, 403);
    assert.equal(info.code, 30001);
});

test("insufficient permissions is not mistaken for a balance problem", () => {
    assert.equal(classifyHttp(403, '{"message":"insufficient permissions"}').category, "auth");
});

test("provider messages are stripped of secrets", () => {
    const info = classifyHttp(401, `{"message":"bad key ${FAKE_KEY} Bearer abc.def"}`);
    assert.ok(!info.message.includes(FAKE_KEY));
    assert.ok(!info.message.includes("abc.def"));
    assert.ok(!redactSecrets(`Authorization: Bearer ${FAKE_KEY}`).includes(FAKE_KEY));
});

test("exceptions are classified as timeout, aborted or network", () => {
    const abort = Object.assign(new Error("aborted"), { name: "AbortError" });
    assert.deepEqual(classifyException(abort), { category: "timeout", reason: "request" });
    assert.deepEqual(classifyException(abort, { budgetAbort: true }), {
        category: "timeout",
        reason: "budget",
    });
    assert.equal(classifyException(abort, { clientAbort: true }).category, "aborted");
    const timeoutErr = Object.assign(new Error("t"), { name: "TimeoutError" });
    assert.equal(classifyException(timeoutErr).category, "timeout");
    const fetchFailed = new TypeError("fetch failed");
    fetchFailed.cause = { code: "ECONNRESET" };
    assert.equal(classifyException(fetchFailed).category, "network");
    assert.equal(classifyException(new TypeError("fetch failed")).category, "network");
    const connTimeout = new TypeError("fetch failed");
    connTimeout.cause = { code: "UND_ERR_CONNECT_TIMEOUT" };
    assert.equal(classifyException(connTimeout).category, "timeout");
    assert.equal(classifyException(Object.assign(new Error("x"), { code: "ENOTFOUND" })).category, "network");
});

test("a malformed endpoint URL is a request error and is not retried", async () => {
    // Node 24 fetch 对缺协议头的地址抛 TypeError('Failed to parse URL ...'),cause.code = ERR_INVALID_URL
    const badUrl = new TypeError("Failed to parse URL from api.example.test/v1/rerank");
    badUrl.cause = Object.assign(new TypeError("Invalid URL"), { code: "ERR_INVALID_URL" });
    assert.deepEqual(classifyException(badUrl), { category: "bad_request", reason: "invalid_url" });
    let calls = 0;
    const fetchImpl = async () => {
        calls++;
        throw badUrl;
    };
    await assert.rejects(
        runWithRetry(
            () =>
                requestRerank("q", ["a", "b"], { url: "api.example.test/v1/rerank", key: FAKE_KEY, model: "m" }, { fetchImpl }),
            { sleep: async () => {} },
        ),
        (e) => e.category === "bad_request" && e.reason === "invalid_url",
    );
    assert.equal(calls, 1);
});

test("an embedding config without url fails as missing config instead of a retried network error", async () => {
    let calls = 0;
    const fetchImpl = async () => {
        calls++;
        throw new TypeError("fetch failed");
    };
    await assert.rejects(
        requestEmbedding("t", { key: FAKE_KEY, model: "m" }, { fetchImpl }),
        (e) => e.category === "auth" && e.reason === "missing_config",
    );
    assert.equal(calls, 0);
});

test("only rate_limit/server/timeout/network are retryable", () => {
    for (const c of ["rate_limit", "server", "timeout", "network"]) assert.equal(isRetryable(c), true, c);
    for (const c of ["auth", "quota", "bad_request", "contract", "cooldown", "aborted"])
        assert.equal(isRetryable(c), false, c);
});

test("Retry-After accepts seconds and HTTP dates and is capped at 5 seconds", () => {
    const now = Date.parse("2026-09-28T12:00:00Z");
    assert.equal(parseRetryAfter("2", now), 2000);
    assert.equal(parseRetryAfter("30", now), 5000);
    assert.equal(parseRetryAfter("Mon, 28 Sep 2026 12:00:03 GMT", now), 3000);
    assert.equal(parseRetryAfter("Mon, 28 Sep 2026 12:10:00 GMT", now), 5000);
    assert.equal(parseRetryAfter("Mon, 28 Sep 2026 11:00:00 GMT", now), 0);
    assert.equal(parseRetryAfter(null, now), null);
    assert.equal(parseRetryAfter("soon", now), null);
});

test("auth and quota errors are not retried", async () => {
    for (const category of ["auth", "quota", "bad_request", "contract"]) {
        let calls = 0;
        await assert.rejects(
            runWithRetry(
                async () => {
                    calls++;
                    throw new RetrievalError(category, "x");
                },
                { sleep: async () => {} },
            ),
            (e) => e.category === category && e.attempts === 1,
        );
        assert.equal(calls, 1, category);
    }
});

test("server errors are retried up to three attempts with backoff", async () => {
    const delays = [];
    let calls = 0;
    await assert.rejects(
        runWithRetry(
            async () => {
                calls++;
                throw new RetrievalError("server", "500");
            },
            { sleep: async (ms) => delays.push(ms) },
        ),
        (e) => e.attempts === 3,
    );
    assert.equal(calls, 3);
    assert.deepEqual(delays, [800, 1600]);
});

test("rate limit waits for Retry-After (capped) and retries only once", async () => {
    const delays = [];
    let calls = 0;
    await assert.rejects(
        runWithRetry(
            async () => {
                calls++;
                throw new RetrievalError("rate_limit", "429", { retryAfterMs: 9000 });
            },
            { sleep: async (ms) => delays.push(ms) },
        ),
    );
    assert.equal(calls, 2);
    assert.deepEqual(delays, [5000]);

    const delays2 = [];
    let calls2 = 0;
    const v = await runWithRetry(
        async () => {
            calls2++;
            if (calls2 === 1) throw new RetrievalError("rate_limit", "429");
            return "ok";
        },
        { sleep: async (ms) => delays2.push(ms) },
    );
    assert.equal(v, "ok");
    assert.deepEqual(delays2, [1000]);
});

test("retries stop when the remaining budget cannot afford another attempt", async () => {
    let now = 0;
    const budget = new Budget(3000, { now: () => now, t0: 0 });
    let calls = 0;
    await assert.rejects(
        runWithRetry(
            async () => {
                calls++;
                now += 2500;
                throw new RetrievalError("timeout", "slow");
            },
            { budget, minAttemptMs: 1000, sleep: async (ms) => (now += ms) },
        ),
        (e) => e.budgetStopped === true,
    );
    assert.equal(calls, 1);
});

test("budget-compressed timeouts are not retried", async () => {
    let calls = 0;
    await assert.rejects(
        runWithRetry(
            async () => {
                calls++;
                throw new RetrievalError("timeout", "budget", { reason: "budget" });
            },
            { sleep: async () => {} },
        ),
    );
    assert.equal(calls, 1);
});

test("embedding contract: missing vector, NaN and wrong count are contract errors", () => {
    const isContract = (e) => e.category === "contract";
    assert.throws(() => validateEmbeddingPayload({}), isContract);
    assert.throws(() => validateEmbeddingPayload({ data: [] }), isContract);
    assert.throws(() => validateEmbeddingPayload({ data: [{ embedding: [0.1] }, { embedding: [0.2] }] }), isContract);
    assert.throws(() => validateEmbeddingPayload({ data: [{}] }), isContract);
    assert.throws(() => validateEmbeddingPayload({ data: [{ embedding: [0.1, NaN] }] }), isContract);
    assert.throws(() => validateEmbeddingPayload({ data: [{ embedding: [0.1, "0.2"] }] }), isContract);
    assert.deepEqual(validateEmbeddingPayload({ data: [{ embedding: [0.1, 0.2] }] }), [[0.1, 0.2]]);
});

test("rerank results are sorted by relevance_score regardless of provider order", () => {
    const sorted = validateRerankPayload(
        {
            results: [
                { index: 0, relevance_score: 0.1 },
                { index: 2, relevance_score: 0.8 },
                { index: 1, relevance_score: 0.5 },
            ],
        },
        3,
    );
    assert.deepEqual(
        sorted.map((r) => r.index),
        [2, 1, 0],
    );
});

test("rerank contract: out-of-range, duplicate, non-integer index and NaN score are rejected", () => {
    const isContract = (e) => e.category === "contract";
    assert.throws(() => validateRerankPayload({ results: [{ index: 3, relevance_score: 0.1 }] }, 3), isContract);
    assert.throws(() => validateRerankPayload({ results: [{ index: -1, relevance_score: 0.1 }] }, 3), isContract);
    assert.throws(() => validateRerankPayload({ results: [{ index: 1.5, relevance_score: 0.1 }] }, 3), isContract);
    assert.throws(
        () =>
            validateRerankPayload(
                { results: [{ index: 1, relevance_score: 0.1 }, { index: 1, relevance_score: 0.2 }] },
                3,
            ),
        isContract,
    );
    assert.throws(() => validateRerankPayload({ results: [{ index: 0, relevance_score: NaN }] }, 3), isContract);
    assert.throws(() => validateRerankPayload({ results: [] }, 3), isContract);
    assert.throws(() => validateRerankPayload({}, 3), isContract);
});

test("requestRerank sends top_n equal to the number of documents and sorts the reply", async () => {
    const fetchImpl = stubFetch(() =>
        jsonResponse(200, {
            results: [
                { index: 1, relevance_score: 0.2 },
                { index: 0, relevance_score: 0.9 },
            ],
        }),
    );
    const out = await requestRerank(
        "q",
        ["a", "b"],
        { url: "https://api.example.test/v1/rerank", key: FAKE_KEY, model: "m", timeout: 5 },
        { fetchImpl },
    );
    assert.equal(fetchImpl.calls.length, 1);
    assert.equal(fetchImpl.calls[0].body.top_n, 2);
    assert.deepEqual(fetchImpl.calls[0].body.documents, ["a", "b"]);
    assert.deepEqual(
        out.results.map((r) => r.index),
        [0, 1],
    );
    assert.equal(out.sent, 2);
});

test("requestRerank keeps HTTP status and provider code on failure", async () => {
    const fetchImpl = stubFetch(() =>
        jsonResponse(403, { code: 30001, message: "Sorry, your account balance is insufficient" }),
    );
    await assert.rejects(
        requestRerank("q", ["a"], { url: "https://api.example.test/v1/rerank", key: FAKE_KEY, model: "m" }, { fetchImpl }),
        (e) => {
            assert.equal(e.category, "quota");
            assert.equal(e.status, 403);
            assert.equal(e.code, 30001);
            assert.ok(!String(e.message).includes(FAKE_KEY));
            return true;
        },
    );
    const f429 = stubFetch(() => jsonResponse(429, { message: "rpm" }, { "retry-after": "3" }));
    await assert.rejects(
        requestRerank("q", ["a"], { url: "https://api.example.test/v1/rerank", key: FAKE_KEY, model: "m" }, { fetchImpl: f429 }),
        (e) => e.category === "rate_limit" && e.retryAfterMs === 3000,
    );
});

test("requestEmbedding reports contract errors for 200 responses without a usable vector", async () => {
    const cfg = { url: "https://api.example.test/v1", key: FAKE_KEY, model: "m" };
    const missing = stubFetch(() => jsonResponse(200, { data: [{}] }));
    await assert.rejects(requestEmbedding("t", cfg, { fetchImpl: missing }), (e) => e.category === "contract");
    const notJson = stubFetch(() => jsonResponse(200, "<html>oops</html>"));
    await assert.rejects(requestEmbedding("t", cfg, { fetchImpl: notJson }), (e) => e.category === "contract");
    const ok = stubFetch(() => jsonResponse(200, { data: [{ embedding: [0.6, 0.8] }] }));
    const res = await requestEmbedding("t", cfg, { fetchImpl: ok });
    assert.deepEqual(res.vector, [0.6, 0.8]);
    assert.equal(ok.calls[0].url, "https://api.example.test/v1/embeddings");
});

test("requestEmbedding distinguishes timeout, budget timeout and client abort", async () => {
    const cfg = { url: "https://api.example.test/v1", key: FAKE_KEY, model: "m" };
    const hang = async (url, init) =>
        new Promise((resolve, reject) => {
            init.signal.addEventListener("abort", () => reject(init.signal.reason));
        });
    await assert.rejects(
        requestEmbedding("t", cfg, { fetchImpl: hang, timeoutMs: 20 }),
        (e) => e.category === "timeout" && e.reason === "request",
    );
    await assert.rejects(
        requestEmbedding("t", cfg, { fetchImpl: hang, timeoutMs: 20, budgetLimited: true }),
        (e) => e.category === "timeout" && e.reason === "budget",
    );
    const ac = new AbortController();
    setTimeout(() => ac.abort(), 10);
    await assert.rejects(
        requestEmbedding("t", cfg, { fetchImpl: hang, timeoutMs: 5000, signal: ac.signal }),
        (e) => e.category === "aborted",
    );
    const netFail = async () => {
        const err = new TypeError("fetch failed");
        err.cause = { code: "ECONNREFUSED" };
        throw err;
    };
    await assert.rejects(requestEmbedding("t", cfg, { fetchImpl: netFail }), (e) => e.category === "network");
});

test("rerank is skipped when candidates do not exceed the quota", () => {
    const quota = rerankQuota({ count: 6 }, { count: 1, labels: ["Important"] });
    assert.equal(quota, 7);
    assert.equal(rerankQuota(null, { count: 2, labels: ["a", "b"] }), 4);
    assert.equal(decideRerankSkip({ docCount: 7, quota }), "few_candidates");
    assert.equal(decideRerankSkip({ docCount: 8, quota }), null);
    assert.equal(decideRerankSkip({ docCount: 20, quota, cooldown: { until: 1 } }), "cooldown");
    assert.equal(decideRerankSkip({ docCount: 20, quota, aborted: true }), "aborted");
    assert.equal(decideRerankSkip({ docCount: 20, quota, budgetRemainingMs: 1500 }), "budget");
    assert.equal(decideRerankSkip({ docCount: 20, quota, budgetRemainingMs: 9000 }), null);
});

test("rerank is not sent when the budget cannot give it a 1 second timeout plus the 1.5 second reserve", () => {
    assert.equal(RERANK_MIN_BUDGET_MS, 2500);
    const quota = 7;
    assert.equal(decideRerankSkip({ docCount: 20, quota, budgetRemainingMs: 2499 }), "budget");
    assert.equal(decideRerankSkip({ docCount: 20, quota, budgetRemainingMs: 2500 }), null);
    // 放行时第一次尝试拿到的超时不低于 1 秒
    let now = 0;
    const budget = new Budget(24000, { now: () => now, t0: 0 });
    now = 24000 - 2500;
    assert.equal(decideRerankSkip({ docCount: 20, quota, budgetRemainingMs: budget.remaining() }), null);
    assert.ok(budget.timeoutFor(15000, 1500) >= 1000);
});

test("only provider-rejected credentials enter cooldown, missing local config does not", () => {
    assert.equal(shouldEnterCooldown(new RetrievalError("auth", "401")), true);
    assert.equal(shouldEnterCooldown(new RetrievalError("quota", "402")), true);
    assert.equal(shouldEnterCooldown(new RetrievalError("auth", "no key", { reason: "missing_config" })), false);
    assert.equal(shouldEnterCooldown({ category: "auth", reason: "missing_config" }), false);
    for (const c of ["rate_limit", "server", "timeout", "network", "contract", "bad_request", "cooldown", "aborted"])
        assert.equal(shouldEnterCooldown(new RetrievalError(c, "x")), false, c);
    assert.equal(shouldEnterCooldown(null), false);
});
