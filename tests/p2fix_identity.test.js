// 身份守卫修正:混维/混模型库告警不跳过、写入侧模型核对、库名与路径校验
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const {
    PROBE_TEXT_ID,
    backfillFromItems,
    buildMeta,
    judgeQuery,
    judgeWrite,
    judgeWriteModel,
    applyWriteModel,
    markMixedDims,
    mergeModelIdentity,
    needsProbe,
    sanitizeMeta,
    summarizeDims,
    toSafeLibName,
    resolveWithin,
} = require("../embed_identity");

const vecOf = (n, v = 0.1) => Array.from({ length: n }, () => v);
const probeA = [0.6, 0.8, 0];
const probeFar = [0, 0, 1];
const probeNear = [0.6001, 0.7999, 0.0001];

test("backfill records the majority dimension and every dimension present", () => {
    const meta = backfillFromItems([
        { vector: vecOf(4) },
        { vector: vecOf(8) },
        { vector: vecOf(8) },
        { vector: vecOf(8) },
    ]);
    assert.equal(meta.dim, 8);
    assert.deepEqual(meta.dims, [4, 8]);
    assert.equal(meta.mixed, true);
    assert.deepEqual(summarizeDims([{ vector: vecOf(3) }]).dims, [3]);
});

test("mixed-dimension libraries warn instead of being skipped, whatever the recorded dim", () => {
    const meta = backfillFromItems([{ vector: vecOf(4) }, { vector: vecOf(8) }, { vector: vecOf(8) }]);
    assert.deepEqual(judgeQuery(meta, { queryDim: 8, queryModel: "m" }), { action: "warn", reason: "mixed_dims" });
    assert.deepEqual(judgeQuery(meta, { queryDim: 4, queryModel: "m" }), { action: "warn", reason: "mixed_dims" });
    // 非混维库维度不符仍跳过
    const plain = buildMeta({ model: "m", dim: 4, host: "" });
    assert.equal(judgeQuery(plain, { queryDim: 8, queryModel: "m" }).action, "skip");
});

test("mixed libraries accept writes of any dimension already present, and only those", () => {
    const meta = markMixedDims(buildMeta({ model: "old", dim: 4, host: "" }), 8);
    assert.equal(meta.dim, 8);
    assert.deepEqual(meta.dims, [4, 8]);
    assert.equal(meta.mixed, true);
    assert.equal(judgeWrite(meta, 8, { itemCount: 5 }).action, "ok");
    assert.equal(judgeWrite(meta, 4, { itemCount: 5 }).action, "ok");
    assert.equal(judgeWrite(meta, 16, { itemCount: 5 }).action, "reject");
    assert.equal(judgeWrite(buildMeta({ model: "m", dim: 4, host: "" }), 8, { itemCount: 5 }).action, "reject");
});

test("writing with a different model of the same dimension marks the library mixed_model, not rejected", () => {
    const meta = buildMeta({ model: "alpha", dim: 3, host: "h", probeVector: probeA });
    assert.equal(judgeWrite(meta, 3, { itemCount: 3 }).action, "ok");
    const far = judgeWriteModel(meta, "beta", 0.2);
    assert.deepEqual(far, { action: "mixed_model", reason: "model_mismatch" });
    const next = applyWriteModel(meta, "beta", far);
    assert.equal(next.mixed_model, true);
    assert.deepEqual(next.models, ["alpha", "beta"]);
    // 查询侧:混模型库告警不跳过
    assert.deepEqual(judgeQuery(next, { queryDim: 3, queryModel: "beta", probeCos: 0.2 }), {
        action: "warn",
        reason: "mixed_model",
    });
    // 同一模型的别名:记别名,之后查询不需要探针
    const alias = applyWriteModel(meta, "Alpha-别名", judgeWriteModel(meta, "Alpha-别名", 0.999));
    assert.deepEqual(alias.aliases, ["Alpha-别名"]);
    assert.equal(needsProbe(alias, "Alpha-别名"), false);
    assert.equal(judgeQuery(alias, { queryDim: 3, queryModel: "Alpha-别名" }).action, "ok");
    // 探针不可用:照常写入并记下模型名;之后探针判为不同模型也不整库跳过
    const unverified = applyWriteModel(meta, "gamma", judgeWriteModel(meta, "gamma", null));
    assert.deepEqual(unverified.models, ["alpha", "gamma"]);
    assert.equal(judgeQuery(unverified, { queryDim: 3, queryModel: "gamma", probeCos: 0.1 }).action, "warn");
    // 从未写过该库的另一模型:仍按探针判跳过
    assert.equal(judgeQuery(meta, { queryDim: 3, queryModel: "delta", probeCos: 0.1 }).action, "skip");
    // 已知模型不需要核对
    assert.equal(judgeWriteModel(meta, "ALPHA", null).action, "ok");
});

test("merging libraries of different models is flagged mixed_model; same model with aliases is not", () => {
    const a = buildMeta({ model: "alpha", dim: 3, host: "h", probeVector: probeA });
    const b = buildMeta({ model: "beta", dim: 3, host: "h", probeVector: probeFar });
    const c = buildMeta({ model: "alpha-别名", dim: 3, host: "h", probeVector: probeNear });
    assert.equal(mergeModelIdentity([a, b]).mixedModel, true);
    const same = mergeModelIdentity([a, c]);
    assert.equal(same.mixedModel, false);
    assert.deepEqual(same.aliases, ["alpha-别名"]);
    assert.equal(mergeModelIdentity([a, { model: "unknown" }]).unknown, true);
});

test("sanitizeMeta keeps only whitelisted identity fields", () => {
    const clean = sanitizeMeta({
        model: "m",
        dim: 4,
        host: "h",
        key: "should-not-survive",
        apiConfig: { key: "x" },
        dims: [8, 4, 4, "x", -1],
        mixed: true,
        models: ["m", "M", "n", "unknown", ""],
        aliases: ["a"],
        mixed_model: true,
        probe: { text_id: PROBE_TEXT_ID, vector: [0.1, 0.2] },
    });
    assert.equal(clean.key, undefined);
    assert.equal(clean.apiConfig, undefined);
    assert.deepEqual(clean.dims, [4, 8]);
    assert.deepEqual(clean.models, ["m", "n"]);
    assert.equal(clean.mixed_model, true);
    assert.ok(!JSON.stringify(clean).includes("should-not-survive"));
});

test("library names that are empty or only dots are rejected; resolved paths must stay inside the root", () => {
    for (const bad of ["", ".", "..", "...", "...."]) {
        assert.throws(() => toSafeLibName(bad), (e) => e.status === 400 && e.category === "bad_name", bad);
    }
    // 分隔符会被清洗成下划线,不会穿越
    assert.equal(toSafeLibName("../x"), ".._x");
    assert.equal(toSafeLibName("a/../../b"), "a_.._.._b");
    assert.equal(toSafeLibName("chat.1"), "chat.1");
    const root = path.resolve("/tmp/grudge-root");
    assert.throws(() => resolveWithin(root, "."), (e) => e.category === "bad_name");
    assert.throws(() => resolveWithin(root, ".."), (e) => e.category === "bad_name");
    assert.throws(() => resolveWithin(root, ""), (e) => e.category === "bad_name");
    assert.equal(resolveWithin(root, "..abc"), path.join(root, "..abc"));
    assert.equal(resolveWithin(root, "chat_1"), path.join(root, "chat_1"));
});
