// 聊天记忆双轨(向量 + BM25)融合。
// 约束:RRF 名次必须来自相关度,不能来自列表位置 —— 进入融合的两轨都已按时间线
// 排好序,把位置当名次会让 fused_score 变成"越早越高",注入超预算裁剪时留下最老切片。
// 时间线排序只在最终输出做一次(注入时序可读),相关度由 fused_score 字段承载。
// 归并身份:同库同编号是同一条切片(两轨各命中一次,正文可能有细微差异);不同库同编号
// 只有正文相同(分支聊天拷贝了父库切片)才算同一条,正文不同是不同记忆,必须都保留。
const crypto = require("node:crypto");

const RRF_K = 60;
const FUSION_RANK_MODES = Object.freeze(["relevance", "legacy"]);
const FUSION_RANK_DEFAULT = "relevance";

function normalizeFusionMode(mode) {
    return FUSION_RANK_MODES.includes(mode) ? mode : FUSION_RANK_DEFAULT;
}

function finiteOr(value, fallback) {
    const n = Number(value);
    return value !== null && value !== undefined && Number.isFinite(n) ? n : fallback;
}

// 正文归一空白后取哈希,只用于判断两条切片正文是否相同
function textHash(text) {
    const norm = String(text ?? "").replace(/\s+/g, " ").trim();
    if (!norm) return null;
    return crypto.createHash("sha1").update(norm).digest("hex").slice(0, 16);
}

// 一条切片的两种归并键:lib = 来源库 + 编号;text = 编号 + 正文哈希。任一相同即为同一条
function fusionKeysOf(item) {
    if (!item) return [];
    const base = item.index || item.id;
    if (base == null) return [];
    const keys = [];
    const src = item.source ?? item._source_collection;
    if (src != null && src !== "") keys.push(`L:${src}::${base}`);
    const h = textHash(item.text);
    if (h) keys.push(`T:${base}#${h}`);
    if (!keys.length) keys.push(`B:${base}`);
    return keys;
}

function buildKeySet(list) {
    const set = new Set();
    for (const item of list || []) for (const k of fusionKeysOf(item)) set.add(k);
    return set;
}

function hasAnyKey(set, item) {
    return fusionKeysOf(item).some((k) => set.has(k));
}

// 最终输出比较器:时间戳 → 批次_切片号(非数字编号按自然序)
function timelineCompare(a, b) {
    const timeA = new Date(a.timestamp || 0).getTime();
    const timeB = new Date(b.timestamp || 0).getTime();
    if (timeA !== timeB) return timeA - timeB;

    const idxA = String(a.index || "0_0");
    const idxB = String(b.index || "0_0");

    const [batchA, sliceA] = idxA.split("_").map(Number);
    const [batchB, sliceB] = idxB.split("_").map(Number);

    if (isNaN(batchA) || isNaN(batchB)) {
        return idxA.localeCompare(idxB, undefined, {
            numeric: true,
        });
    }
    if (batchA !== batchB) return batchA - batchB;
    return (sliceA || 0) - (sliceB || 0);
}

// 向量轨拆成两个独立名次队列:重排分与衰减后的向量分量纲不同,不放进同一队列比。
// 两组各自从名次 0 起算(各为一个 RRF 列表),重排组头名与未重排组头名贡献相同。
// 未重排组包括 Status/Period/Special/Diversity/回响,以及重排失败或跳过时的全部条目。
function rankVectorTrack(vecList) {
    const reranked = [];
    const plain = [];
    for (const item of vecList || []) {
        if (item && item.rerank_score !== null && item.rerank_score !== undefined) {
            reranked.push(item);
        } else if (item) {
            plain.push(item);
        }
    }
    reranked.sort(
        (a, b) => finiteOr(b.rerank_score, -Infinity) - finiteOr(a.rerank_score, -Infinity),
    );
    plain.sort((a, b) => finiteOr(b.score, -Infinity) - finiteOr(a.score, -Infinity));
    return { reranked, plain };
}

// BM25 轨:时间意图条目保持原相对顺序排最前;其余按 BM25 分。
// 多库时原始 score 基于各库 IDF、跨库不可比,必须优先用引擎给出的 rrfScore。
function rankBm25Track(bm25List) {
    const intent = [];
    const standard = [];
    for (const item of bm25List || []) {
        if (!item) continue;
        if (item._is_intent) intent.push(item);
        else standard.push(item);
    }
    const useRrf = standard.some((it) => Number.isFinite(Number(it.rrfScore)) && it.rrfScore !== null);
    const keyOf = (it) =>
        useRrf ? finiteOr(it.rrfScore, -Infinity) : finiteOr(it.score, -Infinity);
    standard.sort((a, b) => keyOf(b) - keyOf(a));
    return [...intent, ...standard];
}

function fuseChatResults(vecList, bm25List, { mode } = {}) {
    const rankMode = normalizeFusionMode(mode);
    // 键 → 组;组按首次出现的顺序排列。两个键分属不同组时合并(并查集)
    const groups = [];
    const keyToGroup = new Map();
    const find = (g) => {
        while (g.parent) g = g.parent;
        return g;
    };

    // 同键归并(保留哪一条、输出顺序)一律按传入顺序决定,与名次模式无关:
    // 两种模式注入的条目集合、文本与时间线顺序完全一致,只有 fused_score 不同。
    const register = (list) => {
        for (const item of list || []) {
            const keys = fusionKeysOf(item);
            if (!keys.length) continue;
            let target = null;
            for (const k of keys) {
                const g = keyToGroup.has(k) ? find(keyToGroup.get(k)) : null;
                if (!g) continue;
                if (!target) target = g;
                else if (g !== target) {
                    // 两组合并到先出现的一组
                    const [keep, drop] = target.order <= g.order ? [target, g] : [g, target];
                    if (drop.item.rerank_score != null && keep.item.rerank_score == null)
                        keep.item = drop.item;
                    drop.parent = keep;
                    target = keep;
                }
            }
            if (target) {
                // 同切片两轨都命中:保留信息更全的(有 rerank_score 的向量条优先)
                if (item.rerank_score != null && target.item.rerank_score == null) {
                    target.item = item;
                }
            } else {
                target = { item: { ...item }, rrf: 0, order: groups.length, parent: null };
                groups.push(target);
            }
            for (const k of keys) keyToGroup.set(k, target);
        }
    };
    register(vecList);
    register(bm25List);

    const groupOf = (item) => {
        for (const k of fusionKeysOf(item)) {
            if (keyToGroup.has(k)) return find(keyToGroup.get(k));
        }
        return null;
    };
    const addRanks = (list) => {
        (list || []).forEach((item, rank) => {
            if (!item) return;
            const g = groupOf(item);
            if (g) g.rrf += 1 / (RRF_K + rank);
        });
    };

    if (rankMode === "legacy") {
        addRanks(vecList);
        addRanks(bm25List);
    } else {
        const { reranked, plain } = rankVectorTrack(vecList);
        addRanks(reranked);
        addRanks(plain);
        addRanks(rankBm25Track(bm25List));
    }

    const merged = groups
        .filter((g) => !g.parent)
        .map(({ item, rrf }) => ({
            ...item,
            fused_score: rrf,
        }));
    merged.sort(timelineCompare);
    return merged;
}

module.exports = {
    RRF_K,
    FUSION_RANK_MODES,
    FUSION_RANK_DEFAULT,
    normalizeFusionMode,
    textHash,
    fusionKeysOf,
    buildKeySet,
    hasAnyKey,
    timelineCompare,
    rankVectorTrack,
    rankBm25Track,
    fuseChatResults,
};
