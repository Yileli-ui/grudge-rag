const test = require("node:test");
const assert = require("node:assert/strict");

const {
    fingerprint,
    hostOf,
    CooldownStore,
    Budget,
    clampBudgetMs,
    normalizeGuardPrefs,
    COOLDOWN_CATEGORIES,
} = require("../retrieval_guard");

const FAKE_KEY = "sk-test-cooldown-0000000000";

test("fingerprint is stable, 12 hex chars and never contains the key", () => {
    const a = fingerprint("https://api.siliconflow.com/v1", "Qwen/Qwen3-Embedding-8B", FAKE_KEY);
    const b = fingerprint("https://api.siliconflow.com/v1/", "Qwen/Qwen3-Embedding-8B", FAKE_KEY);
    assert.match(a, /^[0-9a-f]{12}$/);
    assert.equal(a, b);
    assert.ok(!a.includes(FAKE_KEY));
    assert.ok(!FAKE_KEY.includes(a));
});

test("fingerprint depends on host, model and key but not on the URL path", () => {
    const base = fingerprint("https://api.siliconflow.com/v1/rerank", "m", FAKE_KEY);
    assert.equal(base, fingerprint("https://api.siliconflow.com/other", "m", FAKE_KEY));
    assert.notEqual(base, fingerprint("https://api.siliconflow.cn/v1/rerank", "m", FAKE_KEY));
    assert.notEqual(base, fingerprint("https://api.siliconflow.com/v1/rerank", "m2", FAKE_KEY));
    assert.notEqual(base, fingerprint("https://api.siliconflow.com/v1/rerank", "m", FAKE_KEY + "x"));
    assert.equal(hostOf("https://API.Example.test:8443/v1"), "api.example.test:8443");
    assert.equal(hostOf("api.example.test/v1"), "api.example.test");
});

test("only auth and quota enter cooldown", () => {
    assert.deepEqual([...COOLDOWN_CATEGORIES].sort(), ["auth", "quota"]);
});

test("cooldown expires automatically with an injected clock", () => {
    let now = 1_000_000;
    const store = new CooldownStore({ now: () => now });
    const rec = store.set("abc123abc123", { channel: "embed", category: "quota", minutes: 30 });
    assert.equal(rec.until, 1_000_000 + 30 * 60000);
    assert.equal(store.get("abc123abc123").category, "quota");
    now += 30 * 60000 - 1;
    assert.ok(store.get("abc123abc123"));
    now += 1;
    assert.equal(store.get("abc123abc123"), null);
    assert.deepEqual(store.list(), []);
});

test("clear removes a single fingerprint or everything", () => {
    const store = new CooldownStore({ now: () => 0 });
    store.set("fp1", { channel: "embed", category: "auth", minutes: 10 });
    store.set("fp2", { channel: "rerank", category: "quota", minutes: 20 });
    assert.equal(store.list().length, 2);
    assert.equal(store.clear("fp1"), 1);
    assert.equal(store.clear("fp1"), 0);
    assert.deepEqual(
        store.list().map((c) => c.fp),
        ["fp2"],
    );
    store.set("fp3", { channel: "embed", category: "auth", minutes: 5 });
    assert.equal(store.clear(), 2);
    assert.deepEqual(store.list(), []);
});

test("cooldown records carry no credential fields", () => {
    const store = new CooldownStore({ now: () => 0 });
    store.set("fp1", { channel: "embed", category: "auth", minutes: 1, key: FAKE_KEY });
    const json = JSON.stringify(store.list());
    assert.ok(!json.includes(FAKE_KEY));
    assert.deepEqual(Object.keys(store.get("fp1")).sort(), [
        "category",
        "channel",
        "code",
        "fp",
        "since",
        "status",
        "until",
    ]);
});

test("budget timeoutFor respects the cap, the reserve and the remaining time", () => {
    let now = 0;
    const budget = new Budget(24000, { now: () => now, t0: 0 });
    assert.equal(budget.timeoutFor(15000, 8000), 15000);
    now = 5000;
    assert.equal(budget.remaining(), 19000);
    assert.equal(budget.timeoutFor(15000, 8000), 11000);
    now = 20000;
    assert.equal(budget.timeoutFor(15000, 1500), 2500);
    now = 30000;
    assert.equal(budget.remaining(), 0);
    assert.equal(budget.timeoutFor(15000, 0), 0);
    budget.markExhausted("rerank");
    budget.markExhausted("rerank");
    assert.deepEqual(budget.snapshot(), { budget_ms: 24000, used_ms: 30000, exhausted: ["rerank"] });
});

test("budget_ms is clamped to 5..28 seconds with a 24 second default", () => {
    assert.equal(clampBudgetMs(undefined), 24000);
    assert.equal(clampBudgetMs("abc"), 24000);
    assert.equal(clampBudgetMs(1000), 5000);
    assert.equal(clampBudgetMs(60000), 28000);
    assert.equal(clampBudgetMs(24000), 24000);
});

test("guard prefs default to enabled with a 30 minute cooldown", () => {
    assert.deepEqual(normalizeGuardPrefs(null), {
        cooldown_enabled: true,
        cooldown_minutes: 30,
        embed_guard_enabled: true,
    });
    assert.deepEqual(
        normalizeGuardPrefs({ cooldown_enabled: false, cooldown_minutes: 5, embed_guard_enabled: false }),
        { cooldown_enabled: false, cooldown_minutes: 5, embed_guard_enabled: false },
    );
    assert.equal(normalizeGuardPrefs({ cooldown_minutes: -3 }).cooldown_minutes, 30);
    assert.equal(normalizeGuardPrefs({ cooldown_minutes: 99999 }).cooldown_minutes, 1440);
});
