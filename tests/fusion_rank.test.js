const test = require("node:test");
const assert = require("node:assert/strict");

const {
    FUSION_RANK_DEFAULT,
    normalizeFusionMode,
    rankVectorTrack,
    rankBm25Track,
    fuseChatResults,
    timelineCompare,
    buildKeySet,
    hasAnyKey,
} = require("../fusion_rank");

// 旧版 index.js mergeAndSortChat 原样复刻,用于验证 legacy 模式逐值一致
function legacyMergeAndSortChat(vecList, bm25List) {
    const RRF_K = 60;
    const rankMap = new Map();
    const addRanks = (list) => {
        (list || []).forEach((item, rank) => {
            const uniqueKey = item.index || item.id;
            if (uniqueKey == null) return;
            const contrib = 1 / (RRF_K + rank);
            if (rankMap.has(uniqueKey)) {
                const e = rankMap.get(uniqueKey);
                e.rrf += contrib;
                if (item.rerank_score != null && e.item.rerank_score == null) {
                    e.item = item;
                }
            } else {
                rankMap.set(uniqueKey, { item: { ...item }, rrf: contrib });
            }
        });
    };
    addRanks(vecList);
    addRanks(bm25List);
    const merged = Array.from(rankMap.values()).map(({ item, rrf }) => ({
        ...item,
        fused_score: rrf,
    }));
    merged.sort((a, b) => {
        const timeA = new Date(a.timestamp || 0).getTime();
        const timeB = new Date(b.timestamp || 0).getTime();
        if (timeA !== timeB) return timeA - timeB;
        const idxA = String(a.index || "0_0");
        const idxB = String(b.index || "0_0");
        const [batchA, sliceA] = idxA.split("_").map(Number);
        const [batchB, sliceB] = idxB.split("_").map(Number);
        if (isNaN(batchA) || isNaN(batchB)) {
            return idxA.localeCompare(idxB, undefined, { numeric: true });
        }
        if (batchA !== batchB) return batchA - batchB;
        return (sliceA || 0) - (sliceB || 0);
    });
    return merged;
}

const TS = 1700000000000;
const vec = (index, fields) => ({
    text: `slice ${index}`,
    timestamp: TS,
    index,
    type: "vector",
    ...fields,
});
const bm = (index, fields) => ({
    id: `id_${index}`,
    text: `slice ${index}`,
    timestamp: TS,
    index,
    type: "bm25",
    ...fields,
});

// 时间线序输入:最老切片重排分最低,最新切片重排分最高
function timelineVectorList() {
    return [
        vec("1_1", { rerank_score: 0.1, score: 0.9 }),
        vec("2_1", { rerank_score: 0.5, score: 0.5 }),
        vec("3_1", { rerank_score: 0.9, score: 0.3 }),
        vec("4_1", { score: 0.7 }),
        vec("5_1", { score: 0.2, is_echo: true }),
    ];
}

function scoreOf(list, index) {
    return list.find((x) => x.index === index).fused_score;
}

test("default mode is relevance and invalid modes fall back to it", () => {
    assert.equal(FUSION_RANK_DEFAULT, "relevance");
    assert.equal(normalizeFusionMode(undefined), "relevance");
    assert.equal(normalizeFusionMode("bogus"), "relevance");
    assert.equal(normalizeFusionMode("legacy"), "legacy");
});

test("relevance mode ranks reranked slices by rerank score, not by timeline position", () => {
    const merged = fuseChatResults(timelineVectorList(), [], { mode: "relevance" });
    // 重排组:3_1(0.9) > 2_1(0.5) > 1_1(0.1)
    assert.ok(scoreOf(merged, "3_1") > scoreOf(merged, "2_1"));
    assert.ok(scoreOf(merged, "2_1") > scoreOf(merged, "1_1"));
    assert.equal(scoreOf(merged, "3_1"), 1 / 60);
    assert.equal(scoreOf(merged, "1_1"), 1 / 62);
});

test("legacy mode reproduces the old position-as-rank values exactly", () => {
    const vecList = timelineVectorList();
    const bm25List = [
        bm("9_9", { _is_intent: true, score: 999 }),
        bm("2_1", { score: 3.2 }),
        bm("6_1", { score: 8.1 }),
    ];
    const expected = legacyMergeAndSortChat(vecList, bm25List);
    const actual = fuseChatResults(vecList, bm25List, { mode: "legacy" });
    assert.deepEqual(actual, expected);
    // 旧行为的缺陷:最老切片融合分最高
    assert.ok(scoreOf(actual, "1_1") > scoreOf(actual, "3_1"));
});

test("reranked and non-reranked groups are ranked independently", () => {
    const { reranked, plain } = rankVectorTrack(timelineVectorList());
    assert.deepEqual(
        reranked.map((x) => x.index),
        ["3_1", "2_1", "1_1"],
    );
    // 未重排组按衰减后向量分:4_1(0.7) > 5_1(0.2)
    assert.deepEqual(
        plain.map((x) => x.index),
        ["4_1", "5_1"],
    );
    const merged = fuseChatResults(timelineVectorList(), [], { mode: "relevance" });
    // 两组各自从名次 0 起算:两组头名贡献相同,且未重排组的向量分 0.7 不会与重排分比较
    assert.equal(scoreOf(merged, "4_1"), scoreOf(merged, "3_1"));
    assert.equal(scoreOf(merged, "5_1"), scoreOf(merged, "2_1"));
    // 1_1 的向量分 0.9 最高,但它在重排组里名次最低
    assert.equal(scoreOf(merged, "1_1"), 1 / 62);
});

test("slices hit by both tracks get their contributions summed", () => {
    const vecList = timelineVectorList();
    const bm25List = [bm("2_1", { score: 5 }), bm("6_1", { score: 1 })];
    const merged = fuseChatResults(vecList, bm25List, { mode: "relevance" });
    // 2_1:重排组名次 1 + BM25 名次 0
    assert.equal(scoreOf(merged, "2_1"), 1 / 61 + 1 / 60);
    assert.equal(scoreOf(merged, "6_1"), 1 / 61);
    // 两轨命中时保留带 rerank_score 的向量条
    assert.equal(merged.find((x) => x.index === "2_1").type, "vector");
});

test("bm25 track keeps intent items first and ranks the rest by score (single library)", () => {
    const list = [
        bm("1_1", { score: 2 }),
        bm("7_1", { _is_intent: true, score: 999 }),
        bm("3_1", { score: 9 }),
        bm("5_1", { _is_intent: true, score: 999 }),
        bm("4_1", { score: 5 }),
    ];
    assert.deepEqual(
        rankBm25Track(list).map((x) => x.index),
        ["7_1", "5_1", "3_1", "4_1", "1_1"],
    );
});

test("bm25 track prefers rrfScore over raw score when libraries were fused", () => {
    const list = [
        bm("1_1", { score: 50, rrfScore: 1 / 63 }),
        bm("2_1", { score: 1, rrfScore: 1 / 61 }),
        bm("3_1", { score: 20, rrfScore: 1 / 62 }),
    ];
    assert.deepEqual(
        rankBm25Track(list).map((x) => x.index),
        ["2_1", "3_1", "1_1"],
    );
});

test("output stays in timeline order in both modes", () => {
    const vecList = [
        vec("3_1", { rerank_score: 0.9, score: 0.3, timestamp: TS + 3 }),
        vec("1_1", { rerank_score: 0.1, score: 0.9, timestamp: TS + 1 }),
        vec("2_1", { score: 0.5, timestamp: TS + 2 }),
    ];
    const bm25List = [bm("10_2", { score: 4, timestamp: TS + 2 }), bm("10_1", { score: 6, timestamp: TS + 2 })];
    for (const mode of ["relevance", "legacy"]) {
        const merged = fuseChatResults(vecList, bm25List, { mode });
        const sorted = [...merged].sort(timelineCompare);
        assert.deepEqual(
            merged.map((x) => x.index),
            sorted.map((x) => x.index),
        );
        assert.deepEqual(
            merged.map((x) => x.index),
            ["1_1", "2_1", "10_1", "10_2", "3_1"],
        );
    }
});

test("switching the rank mode changes only fused_score, never which slices or texts are injected", () => {
    // 两个库的切片同编号 7_1/8_1、正文不同:是不同记忆,两种模式都保留且结果一致
    const vecList = [
        vec("7_1", { text: "A 库 7_1", source: "libA", score: 0.2, timestamp: TS + 1 }),
        vec("7_1", { text: "B 库 7_1", source: "libB", score: 0.9, timestamp: TS + 1 }),
        vec("8_1", { text: "A 库 8_1", source: "libA", rerank_score: 0.1, score: 0.4, timestamp: TS + 2 }),
        vec("8_1", { text: "B 库 8_1", source: "libB", rerank_score: 0.8, score: 0.3, timestamp: TS + 2 }),
        vec("9_1", { score: 0.5, timestamp: TS + 3 }),
    ];
    const bm25List = [
        bm("9_1", { score: 2, timestamp: TS + 3 }),
        bm("10_1", { score: 7, timestamp: TS + 4 }),
        { id: "no_index_1", text: "无编号", timestamp: TS + 4, type: "bm25", score: 3 },
    ];
    const strip = (list) => list.map(({ fused_score, ...rest }) => rest);
    const rel = fuseChatResults(vecList, bm25List, { mode: "relevance" });
    const leg = fuseChatResults(vecList, bm25List, { mode: "legacy" });
    assert.deepEqual(strip(rel), strip(leg));
    const textsOf = (list, index) => list.filter((x) => x.index === index).map((x) => x.text).sort();
    assert.deepEqual(textsOf(rel, "7_1"), ["A 库 7_1", "B 库 7_1"]);
    assert.deepEqual(textsOf(rel, "8_1"), ["A 库 8_1", "B 库 8_1"]);

    // 随机输入(两个库、跨轨同切片、跨库同编号同正文/异正文、空白差异)下同样成立;
    // 单库输入时 legacy 模式与旧实现逐值一致
    let seed = 7;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
    const libs = ["libA", "libB"];
    const textFor = (src, idx) => {
        const r = rnd();
        if (r < 0.25) return `共享 ${idx}`;
        if (r < 0.35) return ` 共享  ${idx} `;
        return `${src} ${idx}`;
    };
    for (let round = 0; round < 300; round++) {
        const v = [];
        const b = [];
        for (let i = 0; i < 12; i++) {
            const idx = `${1 + Math.floor(rnd() * 8)}_${1 + Math.floor(rnd() * 2)}`;
            const src = libs[Math.floor(rnd() * 2)];
            const it = vec(idx, { score: rnd(), timestamp: TS + Math.floor(rnd() * 3), text: textFor(src, idx), source: src });
            if (rnd() < 0.5) it.rerank_score = rnd();
            v.push(it);
        }
        for (let i = 0; i < 8; i++) {
            const idx = `${1 + Math.floor(rnd() * 10)}_${1 + Math.floor(rnd() * 2)}`;
            const src = libs[Math.floor(rnd() * 2)];
            const it = bm(idx, { score: rnd() * 10, timestamp: TS + Math.floor(rnd() * 3), text: textFor(src, idx), source: src });
            if (rnd() < 0.2) it._is_intent = true;
            if (rnd() < 0.3) it.rrfScore = rnd() / 30;
            b.push(it);
        }
        const r1 = fuseChatResults(v, b, { mode: "relevance" });
        const r2 = fuseChatResults(v, b, { mode: "legacy" });
        assert.deepEqual(strip(r1), strip(r2), `round ${round}`);
        const single = (xs) => xs.map((x) => ({ ...x, source: "libA" }));
        assert.deepEqual(
            fuseChatResults(single(v), single(b), { mode: "legacy" }),
            legacyMergeAndSortChat(single(v), single(b)),
            `single-library legacy round ${round}`,
        );
    }
});

test("cross-library slices with the same index but different text are both kept; branch copies are deduped", () => {
    const vecList = [
        vec("3_1", { text: "父库第三批的切片正文", source: "chatA", score: 0.8 }),
        vec("3_1", { text: "父库第三批的切片正文", source: "chatA_branch", score: 0.7 }),
        vec("3_1", { text: "另一个聊天里完全不同的记忆", source: "chatB", score: 0.6 }),
    ];
    const bm25List = [bm("3_1", { text: " 父库第三批的切片正文\n", source: "chatA_branch", score: 4 })];
    for (const mode of ["relevance", "legacy"]) {
        const merged = fuseChatResults(vecList, bm25List, { mode });
        assert.deepEqual(
            merged.map((x) => `${x.source}:${x.text.trim()}`).sort(),
            ["chatA:父库第三批的切片正文", "chatB:另一个聊天里完全不同的记忆"],
            mode,
        );
    }
});

test("the same slice hit by both tracks of one library still merges when the texts differ", () => {
    const vecList = [vec("5_2", { text: "向量轨入库时的正文", source: "chatA", rerank_score: 0.7, score: 0.5 })];
    const bm25List = [bm("5_2", { text: "BM25 轨入库时略有不同的正文", source: "chatA", score: 3 })];
    const merged = fuseChatResults(vecList, bm25List, { mode: "relevance" });
    assert.equal(merged.length, 1);
    assert.equal(merged[0].type, "vector");
    assert.equal(merged[0].fused_score, 1 / 60 + 1 / 60);
});

test("dense-gate backing set uses the same identity as fusion", () => {
    const set = buildKeySet([vec("1_1", { text: "甲", source: "chatA" })]);
    assert.equal(hasAnyKey(set, bm("1_1", { text: "甲 改", source: "chatA" })), true);
    assert.equal(hasAnyKey(set, bm("1_1", { text: "乙", source: "chatB" })), false);
    assert.equal(hasAnyKey(set, bm("1_1", { text: " 甲 ", source: "chatB" })), true);
    assert.equal(hasAnyKey(set, bm("2_1", { text: "甲", source: "chatA" })), false);
});

test("trimming by fused_score keeps the most relevant slices, not the oldest", () => {
    const vecList = timelineVectorList();
    const merged = fuseChatResults(vecList, [], { mode: "relevance" });
    const reranked = merged.filter((x) => x.rerank_score != null);
    const keepTop = [...reranked].sort((a, b) => b.fused_score - a.fused_score)[0];
    assert.equal(keepTop.index, "3_1");
    const legacy = fuseChatResults(vecList, [], { mode: "legacy" });
    const legacyTop = [...legacy]
        .filter((x) => x.rerank_score != null)
        .sort((a, b) => b.fused_score - a.fused_score)[0];
    assert.equal(legacyTop.index, "1_1");
});
