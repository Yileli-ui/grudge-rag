const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const {
    META_FILE,
    PROBE_TEXT_ID,
    cosine,
    readMeta,
    writeMetaAtomic,
    backfillFromItems,
    buildMeta,
    needsProbe,
    judgeQuery,
    judgeWrite,
    isLegacyLibName,
    peekVectorDimFromJsonText,
    peekIndexFile,
    sanitizeMeta,
} = require("../embed_identity");

function tmpDir() {
    return fs.mkdtempSync(path.join(os.tmpdir(), "grudge-embed-meta-"));
}

const vecOf = (n, v = 0.1) => Array.from({ length: n }, () => v);

test("backfill takes the first vector length and records the model as unknown", () => {
    const meta = backfillFromItems([
        { id: "a", vector: [] },
        { id: "b", vector: vecOf(3072) },
        { id: "c", vector: vecOf(3072) },
    ]);
    assert.equal(meta.dim, 3072);
    assert.equal(meta.model, "unknown");
    assert.equal(meta.backfilled, true);
    assert.equal(meta.mixed, undefined);
    assert.equal(backfillFromItems([]), null);
    const mixed = backfillFromItems([{ vector: vecOf(4) }, { vector: vecOf(3) }]);
    assert.equal(mixed.dim, 4);
    assert.equal(mixed.mixed, true);
});

test("query against a library of another dimension is skipped", () => {
    const meta = buildMeta({ model: "Qwen/Qwen3-Embedding-8B", dim: 3072, host: "api.x.test" });
    assert.deepEqual(judgeQuery(meta, { queryDim: 4096, queryModel: "Qwen/Qwen3-Embedding-8B" }), {
        action: "skip",
        reason: "dim_mismatch",
    });
    const unknown = backfillFromItems([{ vector: vecOf(3072) }]);
    assert.equal(judgeQuery(unknown, { queryDim: 4096, queryModel: "x" }).action, "skip");
    assert.equal(judgeQuery(unknown, { queryDim: 3072, queryModel: "x" }).action, "ok");
    assert.equal(judgeQuery(null, { queryDim: 4096, queryModel: "x" }).action, "ok");
});

test("different model name with near-identical probe only warns", () => {
    const probe = [0.6, 0.8, 0];
    const meta = buildMeta({ model: "Qwen/Qwen3-Embedding-8B", dim: 3, host: "a", probeVector: probe });
    assert.equal(needsProbe(meta, "qwen3-embedding-8b@other-host"), true);
    assert.equal(needsProbe(meta, "Qwen/Qwen3-Embedding-8B"), false);
    const cosNear = cosine(meta.probe.vector, [0.6, 0.8, 0.001]);
    assert.ok(cosNear > 0.99);
    assert.deepEqual(judgeQuery(meta, { queryDim: 3, queryModel: "other-name", probeCos: cosNear }), {
        action: "warn",
        reason: "model_alias",
    });
    const cosFar = cosine(meta.probe.vector, [0, 0, 1]);
    assert.deepEqual(judgeQuery(meta, { queryDim: 3, queryModel: "other-name", probeCos: cosFar }), {
        action: "skip",
        reason: "model_mismatch",
    });
    assert.deepEqual(judgeQuery(meta, { queryDim: 3, queryModel: "other-name", probeCos: null }), {
        action: "warn",
        reason: "model_differs_no_probe",
    });
    assert.equal(judgeQuery(meta, { queryDim: 3, queryModel: "QWEN/qwen3-embedding-8b" }).action, "ok");
});

test("mixed-dimension libraries are flagged but not skipped when the dimension matches", () => {
    const meta = buildMeta({ model: "m", dim: 4, host: "", mixed: true });
    assert.deepEqual(judgeQuery(meta, { queryDim: 4, queryModel: "m" }), { action: "warn", reason: "mixed_dims" });
});

test("writes with a mismatching dimension are rejected, empty libraries are accepted", () => {
    const meta = buildMeta({ model: "m", dim: 4096, host: "" });
    assert.equal(judgeWrite(meta, 3072, { itemCount: 12 }).action, "reject");
    assert.equal(judgeWrite(meta, 4096, { itemCount: 12 }).action, "ok");
    assert.equal(judgeWrite(meta, 3072, { itemCount: 0 }).action, "ok");
    assert.equal(judgeWrite(null, 3072, { itemCount: 5 }).action, "ok");
});

test("first write to an empty library creates embed_meta.json without any key field", () => {
    const dir = tmpDir();
    try {
        assert.equal(readMeta(dir), null);
        const meta = buildMeta({
            model: "Qwen/Qwen3-Embedding-8B",
            dim: 3,
            host: "api.siliconflow.com",
            probeVector: [0.1234567891, 0.2, 0.3],
        });
        const written = writeMetaAtomic(dir, { ...meta, key: "sk-should-not-persist", apiKey: "x" });
        assert.ok(written);
        const raw = fs.readFileSync(path.join(dir, META_FILE), "utf8");
        assert.ok(!raw.includes("sk-should-not-persist"));
        assert.ok(!/"key"|"apiKey"/.test(raw));
        const back = readMeta(dir);
        assert.equal(back.model, "Qwen/Qwen3-Embedding-8B");
        assert.equal(back.dim, 3);
        assert.equal(back.host, "api.siliconflow.com");
        assert.equal(back.probe.text_id, PROBE_TEXT_ID);
        assert.equal(back.probe.vector[0], 0.123457);
        assert.ok(back.created_at && back.updated_at);
        // 临时文件不残留
        assert.deepEqual(fs.readdirSync(dir), [META_FILE]);
    } finally {
        fs.rmSync(dir, { recursive: true, force: true });
    }
});

test("backfill write does not overwrite an existing identity file", () => {
    const dir = tmpDir();
    try {
        writeMetaAtomic(dir, buildMeta({ model: "real-model", dim: 8, host: "h" }));
        const kept = writeMetaAtomic(dir, backfillFromItems([{ vector: vecOf(8) }]), { overwrite: false });
        assert.equal(kept.model, "real-model");
        assert.equal(readMeta(dir).model, "real-model");
    } finally {
        fs.rmSync(dir, { recursive: true, force: true });
    }
});

test("sanitizeMeta keeps only whitelisted fields", () => {
    const clean = sanitizeMeta({ model: "", dim: "abc", host: "h", secret: 1, probe: { vector: [NaN] } });
    assert.equal(clean.model, "unknown");
    assert.equal(clean.dim, null);
    assert.equal(sanitizeMeta({ model: "m", dim: "4096" }).dim, 4096);
    assert.equal(clean.secret, undefined);
    assert.equal(clean.probe, undefined);
});

test("legacy library names are recognised", () => {
    assert.equal(isLegacyLibName("某角色_-_2026-05-18@03h04m15s713ms_legacy_3072d"), true);
    assert.equal(isLegacyLibName("某角色_-_2026-09-10@20h53m50s754ms"), false);
});

test("index.json peek finds the first vector dimension and empty libraries without full parse", () => {
    const full = JSON.stringify({
        version: 1,
        metadata_config: { indexed: ["tags", "index", "batch_id"] },
        items: [
            { id: "u1", metadata: { tags: ["vector"], index: "1_1" }, vector: [0.1, -0.2, 3e-5, 4], norm: 1 },
            { id: "u2", metadata: {}, vector: [1, 2], norm: 1 },
        ],
    });
    assert.deepEqual(peekVectorDimFromJsonText(full), { complete: true, empty: false, dim: 4 });
    assert.deepEqual(peekVectorDimFromJsonText('{"version":1,"items":[ ]}'), {
        complete: true,
        empty: true,
        dim: null,
    });
    assert.equal(peekVectorDimFromJsonText(full.slice(0, 60)).complete, false);

    const dir = tmpDir();
    try {
        const big = { version: 1, items: [{ id: "a", metadata: {}, vector: vecOf(4096, 0.123456789), norm: 1 }] };
        fs.writeFileSync(path.join(dir, "index.json"), JSON.stringify(big));
        const r = peekIndexFile(path.join(dir, "index.json"), { chunkBytes: 4096 });
        assert.deepEqual(r, { complete: true, empty: false, dim: 4096 });
    } finally {
        fs.rmSync(dir, { recursive: true, force: true });
    }
});
