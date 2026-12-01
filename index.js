const { ProxyAgent } = require("undici");
const path = require("path");
const fs = require("fs");
const yaml = require("js-yaml");
const { LocalIndex, ItemSelector } = require("vectra");
const AdmZip = require("adm-zip");
const bm25Engine = require("./bm25_engine");
const {
    buildScopedIgnoreFilter,
    normalizeIgnoreIds,
} = require("./ignore_filter");
const {
    getDictionaryAffectedTerms,
} = require("./dictionary_reindex");
const {
    FUSION_RANK_DEFAULT,
    normalizeFusionMode,
    fuseChatResults,
    buildKeySet,
    hasAnyKey,
} = require("./fusion_rank");
const {
    COOLDOWN_CATEGORIES,
    RetrievalError,
    redactAll,
    classifyException,
    shouldEnterCooldown,
    hostOf,
    fingerprint,
    normalizeGuardPrefs,
    CooldownStore,
    clampBudgetMs,
    Budget,
    runWithRetry,
    rerankQuota,
    simulateAllocation,
    decideRerankSkip,
    requestEmbedding,
    requestRerank,
} = require("./retrieval_guard");
const embedIdentity = require("./embed_identity");
const {
    rotateIncidentLog,
    readIncidentLines,
    queryIncidents,
    maskSecrets,
} = require("./incident_store");

// 🟢 v2.5 token 计数(用于超长文本自动分段 embed)
// gpt-tokenizer 默认导出 cl100k_base,正是 OpenAI text-embedding-3-* 用的
let _tokenEncoder = null;
function countTokens(text) {
    try {
        if (!_tokenEncoder) _tokenEncoder = require("gpt-tokenizer");
        return _tokenEncoder.encode(String(text || "")).length;
    } catch (e) {
        // 兜底:粗估(中文 1 char ≈ 1.6 token,英文 1 char ≈ 0.3 token)
        return Math.ceil(String(text || "").length * 1.0);
    }
}

let stProxyConfig = {
    enabled: false,
    url: "",
    bypass: ["localhost", "127.0.0.1"],
};

if (typeof global.File === "undefined") {
    console.log(
        "[记恶 RAG] ⚠️ 检测到旧版 Node.js (< v20)，正在注入 File Polyfill...",
    );
    global.File = class File {
        constructor(fileBits, fileName, options) {
            this.name = fileName;
            this.type = options?.type || "";
            this.lastModified = options?.lastModified || Date.now();
            this._bits = fileBits;
        }
    };
}

// 🛠️ 兼容性补丁：防止 fetch 缺失 (Node < 18)
if (typeof global.fetch === "undefined") {
    console.error(
        "[记恶 RAG] ❌ 致命错误: 当前 Node.js 版本过低，不支持 fetch。请升级至 Node 18+ (推荐 v20)",
    );
}

const VECTOR_ROOT = path.join(__dirname, "vectors");
// 🆕 记忆快照(2026-06):每聊天一个目录,带时间戳的记忆状态版本链,滚动保留
const SNAPSHOT_ROOT = path.join(__dirname, "data", "snapshots");
const SNAPSHOT_KEEP = 30;
function safeSnapName(s) {
  return String(s || "").replace(/[^a-zA-Z0-9_\-一-龥]/g, "_");
}
const SESSION_ROOT = path.join(__dirname, "data", "sessions");
// 🩺 诊断落盘日志(2026-08):前端错误逐行 JSONL 追加,供维护者直接读文件排查
const INCIDENT_LOG = path.join(__dirname, "data", "incidents.jsonl");

// 数字设置:没填(undefined / null / 空串 / 不是数)时用缺省;0 照样认(以前 `|| 缺省` 把 0 当成没填)
function numOr(v, d) {
    if (v === undefined || v === null || v === "") return d;
    const n = Number(v);
    return Number.isFinite(n) ? n : d;
}
const activeIndexes = new Map();
const writeQueues = new Map();
const loadingPromises = new Map();
// 导入包先解压到向量根目录之外,否则 /list 会把临时目录当成库列出
const IMPORT_TMP_ROOT = path.join(__dirname, "data", "_import_tmp");

// 凭据冷却只存内存:酒馆重启即清零,重启后第一次请求重新探测
const cooldownStore = new CooldownStore();
// 前端每次请求带 guardConfig;不带的旧入口(重建等)沿用最近一次收到的偏好
let guardPrefs = normalizeGuardPrefs(null);
function resolveGuardPrefs(raw) {
    if (raw && typeof raw === "object") guardPrefs = normalizeGuardPrefs(raw);
    return guardPrefs;
}

// 身份守卫:库名(safeName) → embed_meta;主机+模型 → 该模型实际产出的维度
const libMeta = new Map();
const knownDims = new Map();
const peekCache = new Map();
// 当前模型探针向量缓存(主机+模型),只在库记录的模型名与当前不同时才需要
const probeCache = new Map();

function toSafeName(id) {
    return String(id ?? "").replace(/[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g, "_");
}

// 库名拼路径前的统一校验:清洗后为空或全是点号(会指向根目录本身或其上级)一律 400;
// 拼出的路径解析后必须位于对应根目录之内且不等于根目录本身(实现见 embed_identity.js)
const BM25_DIR = path.join(__dirname, "data", "bm25_indexes");
const { badLibNameError, toSafeLibName, resolveWithin } = embedIdentity;
function libDirOf(rawName, root = VECTOR_ROOT) {
    const safeName = toSafeLibName(rawName);
    return { safeName, dir: resolveWithin(root, safeName) };
}
function bm25FileOf(rawName) {
    const safeName = toSafeLibName(rawName);
    return { safeName, file: resolveWithin(BM25_DIR, `${safeName}.json`) };
}
function isBadName(err) {
    return !!err && err.category === "bad_name";
}

function dimKey(url, model) {
    return `${hostOf(url)}|${String(model ?? "").trim().toLowerCase()}`;
}

function registerKnownDim(url, model, dim) {
    if (!model || embedIdentity.isUnknownModel(model)) return;
    if (!Number.isInteger(dim) || dim <= 0) return;
    knownDims.set(dimKey(url, model), dim);
}

function lookupKnownDim(url, model) {
    if (!model) return null;
    return knownDims.get(dimKey(url, model)) ?? null;
}

function forgetLib(safeName) {
    libMeta.delete(safeName);
    peekCache.delete(safeName);
}

function setLibMeta(safeName, meta) {
    if (!meta) return;
    libMeta.set(safeName, meta);
    peekCache.delete(safeName);
    if (meta.host && !meta.mixed) {
        registerKnownDim(`https://${meta.host}`, meta.model, meta.dim);
    }
}

// 老库首次加载时回填身份文件(已存在则不覆盖)
function loadLibIdentity(safeName, collectionPath, items) {
    let meta = embedIdentity.readMeta(collectionPath);
    if (!meta && Array.isArray(items) && items.length > 0) {
        const backfilled = embedIdentity.backfillFromItems(items);
        if (backfilled) {
            meta =
                embedIdentity.writeMetaAtomic(collectionPath, backfilled, {
                    overwrite: false,
                }) || backfilled;
            console.log(
                `[记恶 身份] 🪪 库 ${safeName} 无身份文件,按首条向量回填 维度=${meta.dim} 模型=unknown${meta.mixed ? "(库内混维)" : ""}`,
            );
        }
    }
    if (meta) setLibMeta(safeName, meta);
    else forgetLib(safeName);
    return meta;
}

// 探针是写入/导入/查询路径上的附加调用:单次短超时、不重试;成功按主机+模型永久缓存,
// 失败按主机+模型缓存一段时间,期间直接视为探针不可用,不能每轮都把原请求拖慢
const PROBE_TIMEOUT_MS = 5000;
const PROBE_FAIL_TTL_MS = 10 * 60 * 1000;
const probeFailCache = new Map();

function cachedProbeFailure(key) {
    const rec = probeFailCache.get(key);
    if (!rec) return null;
    if (rec.until <= Date.now()) {
        probeFailCache.delete(key);
        return null;
    }
    return rec;
}

// 当前嵌入模型对固定探针文本的向量
async function probeVectorFor(apiConfig, { budget = null, reserveMs = 0, signal = null, prefs = null } = {}) {
    const key = dimKey(apiConfig?.url, apiConfig?.model);
    if (probeCache.has(key)) return probeCache.get(key);
    const failed = cachedProbeFailure(key);
    if (failed) {
        const err = new RetrievalError(
            failed.category || "unknown",
            `探针近期失败(${failed.category || "unknown"}),${formatClock(failed.until)} 前不重试`,
            { reason: "probe_failed_cached", until: failed.until },
        );
        err.cached = true;
        throw err;
    }
    try {
        const v = await getEmbedding(embedIdentity.PROBE_TEXT, apiConfig, {
            budget: budget || new Budget(PROBE_TIMEOUT_MS + 1000),
            reserveMs,
            signal,
            prefs: prefs || guardPrefs,
            maxAttempts: 1,
            singleTimeoutMs: PROBE_TIMEOUT_MS,
        });
        probeCache.set(key, v);
        probeFailCache.delete(key);
        return v;
    } catch (e) {
        // 客户端断开、本轮预算不足、凭据冷却都不是探针本身的问题,不记失败
        const transient =
            e?.category === "aborted" ||
            e?.category === "cooldown" ||
            e?.reason === "budget" ||
            (signal && signal.aborted);
        if (!transient) {
            probeFailCache.set(key, {
                until: Date.now() + PROBE_FAIL_TTL_MS,
                category: e?.category || "unknown",
            });
        }
        throw e;
    }
}

// 新库或空库首写时建立身份;探针需要额外一次嵌入,失败不阻塞写入,只回传警告
async function createLibIdentity(
    safeName,
    dim,
    apiConfig,
    { createdAt = null, mixed = false, dims = null } = {},
) {
    const collectionPath = resolveWithin(VECTOR_ROOT, safeName);
    let probeVector = null;
    let warning = null;
    try {
        probeVector = await probeVectorFor(apiConfig);
        if (!Array.isArray(probeVector) || probeVector.length !== dim) {
            warning = "探针向量维度与库维度不一致,未记录探针";
            probeVector = null;
        }
    } catch (e) {
        warning = `探针嵌入失败(${e.category || "unknown"}),身份文件未记录探针`;
    }
    const meta = embedIdentity.buildMeta({
        model: apiConfig?.model || "unknown",
        dim,
        host: hostOf(apiConfig?.url || ""),
        probeVector,
        createdAt,
        mixed,
        dims,
    });
    const written = embedIdentity.writeMetaAtomic(collectionPath, meta, { overwrite: true });
    if (written) setLibMeta(safeName, written);
    return { meta: written, warning };
}

// 身份文件写入失败不应让已完成的写入/重建/合并整单报错:记警告返回
function writeLibMetaSafe(safeName, meta, { overwrite = true } = {}) {
    try {
        const written = embedIdentity.writeMetaAtomic(resolveWithin(VECTOR_ROOT, safeName), meta, {
            overwrite,
        });
        if (written) setLibMeta(safeName, written);
        return { meta: written, error: null };
    } catch (e) {
        console.warn(`[记恶 身份] ${safeName} 身份文件写入失败: ${e.message}`);
        return { meta: null, error: e.message };
    }
}

// 写入侧模型核对:库记录的模型已知、本次模型名陌生时用探针余弦判断;照常写入,
// 结论只影响身份记录(别名 / 混模型 / 未核实)与回传的警告
async function checkWriteModel(safeName, apiConfig) {
    const meta = libMeta.get(safeName) || null;
    const model = apiConfig?.model || "";
    if (!embedIdentity.writeModelCheckNeeded(meta, model)) return null;
    let probeCos = null;
    let probeError = null;
    if (meta.probe) {
        try {
            const pv = await probeVectorFor(apiConfig);
            probeCos = embedIdentity.cosine(meta.probe.vector, pv);
        } catch (e) {
            probeError = e?.category || "unknown";
        }
    }
    const verdict = embedIdentity.judgeWriteModel(meta, model, probeCos);
    if (verdict.action === "ok") return null;
    const next = embedIdentity.applyWriteModel(meta, model, verdict);
    const { error } = writeLibMetaSafe(safeName, next);
    const cosText = probeCos !== null ? Number(probeCos.toFixed(4)) : null;
    let warning = null;
    if (verdict.action === "mixed_model")
        warning = `当前嵌入模型 ${model} 与库记录的 ${meta.model} 不同(探针余弦 ${cosText}),已照常写入并将库标为混模型,需用当前模型重建该库`;
    else if (verdict.action === "unverified")
        warning = `未能核对当前嵌入模型 ${model} 与库记录的 ${meta.model} 是否相同(${verdict.reason === "no_lib_probe" ? "库无探针" : `探针不可用: ${probeError || "unknown"}`}),已照常写入`;
    if (error) warning = `${warning ? `${warning};` : ""}身份文件写入失败: ${error}`;
    return {
        identity: {
            reason: verdict.action === "mixed_model" ? "mixed_model" : verdict.reason,
            lib_model: meta.model,
            model,
            probe_cos: cosText,
        },
        warning,
    };
}

async function currentLibDim(safeName, indexInstance) {
    const meta = libMeta.get(safeName);
    if (meta && meta.dim) return meta.dim;
    if (!indexInstance) return null;
    const items = await indexInstance.listItems();
    const first = items.find((it) => Array.isArray(it.vector) && it.vector.length > 0);
    return first ? first.vector.length : null;
}

function makeDimMismatchError(safeName, libDim, vecDim) {
    const err = new Error(
        `库 ${safeName} 的向量维度为 ${libDim},本次向量维度为 ${vecDim},已拒绝写入(换了嵌入模型请先重建该库)`,
    );
    err.category = "dim_mismatch";
    err.lib_dim = libDim;
    err.vec_dim = vecDim;
    return err;
}

function formatClock(ts) {
    const d = new Date(ts);
    const p = (n) => String(n).padStart(2, "0");
    return `${p(d.getHours())}:${p(d.getMinutes())}`;
}

const SPECIAL_TAGS = [
    "Halloween",
    "Christmas",
    "Birthday",
    "Anniversary",
    "New Year",
    "Valentine",
    "Travel",
    "Period",
    "Sick",
];

let index;

// 🛠️ 配置：请填入你的 4096 维模型 API (DeepSeek/OpenAI等)
const EMBEDDING_CONFIG = {
    apiKey: "sk-xxxxxx",
    baseUrl: "https://api.openai.com/v1",
    model: "text-embedding-3-large",
};

// 🟢 [新增] 智能文本切片工具
function chunkText(text, strategy) {
    const { delimiter, chunkSize } = strategy;

    // 模式 A: 自定义分隔符 (优先)
    if (delimiter && delimiter.trim() !== "") {
        // 使用 split 分割，并过滤掉空行
        return text
            .split(delimiter)
            .map((t) => t.trim())
            .filter((t) => t.length > 0);
    }

    // 模式 B: 字符数 + 智能截断
    // 逻辑：每隔 chunkSize 切一刀，然后向后找最近的 \n 或 。
    const chunks = [];
    let startIndex = 0;
    const limit = parseInt(chunkSize) || 500;
    const totalLen = text.length;

    while (startIndex < totalLen) {
        let endIndex = startIndex + limit;

        if (endIndex >= totalLen) {
            endIndex = totalLen;
        } else {
            // 智能寻找断点：优先找换行，其次找句号/问号/感叹号
            // 在 limit 之后的 100 个字符内寻找，避免无限延长
            const searchWindow = text.substring(endIndex, endIndex + 100);

            // 1. 尝试找换行符
            let offset = searchWindow.indexOf("\n");

            // 2. 如果没换行，找句子结束符
            if (offset === -1) {
                const punctuationMatch = searchWindow.match(/[。.?!？！]/);
                if (punctuationMatch) {
                    offset = punctuationMatch.index;
                }
            }

            // 3. 如果找到了合适的断点，就延伸过去；否则硬切
            if (offset !== -1) {
                endIndex += offset + 1; // 包含标点
            }
        }

        const chunk = text.substring(startIndex, endIndex).trim();
        if (chunk) chunks.push(chunk);

        // 下一段从当前结束点开始
        startIndex = endIndex;
    }

    return chunks;
}

async function loadSession(sessionId) {
    if (!sessionId) return { memories: [] };
    try {
        const safeId = sessionId.replace(
            /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
            "_",
        );
        const filePath = path.join(SESSION_ROOT, `${safeId}.json`);

        if (!fs.existsSync(filePath)) return { memories: [] };

        // 🟢 使用异步 fs.promises
        const data = await fs.promises.readFile(filePath, "utf-8");
        return JSON.parse(data) || { memories: [] };
    } catch (e) {
        console.warn(
            `[记恶 Session] Load failed for ${sessionId}: ${e.message}`,
        );
        return { memories: [] };
    }
}

// ✅ [新增] 保存会话记忆
async function saveSession(sessionId, data) {
    if (!sessionId) return;
    try {
        const safeId = sessionId.replace(
            /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
            "_",
        );

        if (!fs.existsSync(SESSION_ROOT)) {
            fs.mkdirSync(SESSION_ROOT, { recursive: true });
        }

        const filePath = path.join(SESSION_ROOT, `${safeId}.json`);
        // 🟢 使用异步 fs.promises
        await fs.promises.writeFile(
            filePath,
            JSON.stringify(data, null, 2),
            "utf-8",
        );
    } catch (e) {
        console.error(
            `[记恶 Session] Save failed for ${sessionId}: ${e.message}`,
        );
    }
}

// ✅ [修改版] 核心回响逻辑 (含日志增强 + 存储瘦身 + 前端日志返回)
function processEchoLogic(
    currentResults,
    globalTop50,
    lastMemories,
    config = {},
) {
    const echoLogs = [];

    const maxTotalLimit = config.max_count ?? 10;
    const baseLife = config.base_life || 1;
    const impLife = config.imp_life || 2;
    const impTags = config.important_tags || ["important"];

    // 🔥 修改点 1：log 函数增加 meta 参数
    /**
     * @param {string} msg
     * @param {any} [meta] - 允许传入对象
     */
    const log = (msg, meta = null) => {
        console.log(msg);
        echoLogs.push({
            step: "Echo System",
            info: msg,
            meta: meta,
        });
    };

    // 头部日志没有 meta，保持原样
    log(
        `[记恶 Echo] 🔍 开始回响判定 | 上轮记忆: ${Object.keys(lastMemories).length} | 本轮命中: ${currentResults.length} | 全局校验池: ${globalTop50.length}`,
    );

    const echoItems = [];
    const nextMemories = {};
    let remainingSlots = Math.max(0, maxTotalLimit - currentResults.length);
    const currentIds = new Set(currentResults.map((r) => r.item.id));
    const globalIds = new Set(globalTop50.map((r) => r.item.id));

    const freshScoreMap = new Map();
    currentResults.forEach((r) => freshScoreMap.set(r.item.id, r.score));
    globalTop50.forEach((r) => {
        if (!freshScoreMap.has(r.item.id))
            freshScoreMap.set(r.item.id, r.score);
    });

    // --- 1. 处理旧记忆 ---
    Object.values(lastMemories).forEach((memory) => {
        const memId = memory.item.id;
        const indexStr = memory.item.metadata?.index || "unknown";

        // 🟢 [核心修改]：优先从地图里拿最新分数，没有才用上一轮的旧分数
        const currentScore = freshScoreMap.has(memId)
            ? freshScoreMap.get(memId)
            : memory.score || 0;

        const metaData = {
            score: currentScore, // ✅ 使用最新分数展示
            tags: memory.item.metadata?.tags || [],
            index: indexStr,
        };

        // A. 自然命中 (Refreshed) - 满血复活
        if (currentIds.has(memId)) {
            const leanItem = { ...memory.item };
            delete leanItem.vector;
            nextMemories[memId] = {
                ...memory,
                life: memory.maxLife,
                item: leanItem,
                score: currentScore, // ✅ 同步更新保存的最新分数，防止存入旧数据
            };
            log(
                `[记恶 Echo] ♻️ [刷新] [📦 ${memory.source}] Index ${indexStr} (自然命中) | Life: ${memory.maxLife}`,
                metaData,
            );
            return;
        }

        // B & C & D. 尝试回响
        if (globalIds.has(memId)) {
            // 只要 Life > 0 或者是刚刚被复活的 (Life 1)，就有资格尝试回响
            if (memory.life > 0) {
                if (remainingSlots > 0) {
                    // [C. 回响成功]
                    const leanItem = { ...memory.item };
                    delete leanItem.vector;
                    echoItems.push({
                        item: leanItem,
                        score: currentScore, // 🟢 [修改 1] 这里原本是 memory.score || 0，改为最新分数
                        _source_collection: memory.source || "memory",
                        _is_echo: true,
                    });
                    remainingSlots--;
                    const newLife = memory.life - 1;
                    nextMemories[memId] = {
                        ...memory,
                        life: newLife,
                        item: leanItem,
                        score: currentScore, // 🟢 [修改 2] 顺手确保下一次存入本地的也是最新分数
                    };
                    log(
                        `[记恶 Echo] 🔗 [回响成功] [📦 ${memory.source}] Index ${indexStr} | 剩余Life: ${newLife}`,
                        metaData,
                    );
                } else {
                    // [D. 惜败 (排队)]
                    const newLife = memory.life - 1;
                    nextMemories[memId] = {
                        ...memory,
                        life: newLife,
                        item: { ...memory.item },
                        score: currentScore, // 🟢 [修改 3] 排队的记忆也要更新成最新分数
                    };

                    log(
                        `[记恶 Echo] ⏳ [排队等待] [📦 ${memory.source}] Index ${indexStr} (无卡槽) | 剩余Life: ${newLife}`,
                        metaData,
                    );
                }
            } else {
                // Life 本来就是 0 (且没被复活)，那就真的死了
                log(
                    `[记恶 Echo] 💀 [记忆枯竭] [📦 ${memory.source}] Index ${indexStr} (Life耗尽 -> 删除)`,
                    metaData,
                );
            }
        } else {
            // [B. 离题] - 直接移除，不进入 nextMemories
            log(
                `[记恶 Echo] 💨 [遗忘] [📦 ${memory.source}] Index ${indexStr} (脱离相关性范围)`,
                metaData,
            );
        }
    });

    // --- 2. 注册新记忆 ---
    currentResults.forEach((res) => {
        const resId = res.item.id;
        const indexStr = res.item.metadata?.index || "unknown";

        if (!nextMemories[resId]) {
            const tags = res.item.metadata.tags || [];
            const isImportant = tags.some((t) =>
                impTags.includes(t.toLowerCase()),
            );
            const initialLife = isImportant ? impLife : baseLife;
            const leanItem = { ...res.item };
            delete leanItem.vector;

            nextMemories[resId] = {
                life: initialLife,
                maxLife: initialLife,
                item: leanItem,
                score: res.score,
                source: res._source_collection,
            };

            // 🔥 修改点 3：新记忆也要 meta
            log(
                `[记恶 Echo] 🆕 [新增记忆] Index ${indexStr} | 初始Life: ${initialLife}`,
                {
                    score: res.score,
                    tags: tags,
                    index: indexStr,
                },
            );
        }
    });

    return { echoItems, nextMemories, echoLogs };
}

// 🟢 v2.5 把长文本按 token 上限切成多段(尽量按段落/句号切,保语义连贯)
// safeTokens 是单段允许的最大 token 数,留 buffer 防止边界误差
function splitByTokenLimit(text, safeTokens = 7800) {
    if (countTokens(text) <= safeTokens) return [text];
    // 按段落 → 句号 → 逗号 三级递归切
    const splitters = [/\n{2,}/, /[。！？!?]/, /[，,；;]/];
    const segments = [];
    const recurse = (chunk, splitterIdx) => {
        if (countTokens(chunk) <= safeTokens) {
            if (chunk.trim()) segments.push(chunk);
            return;
        }
        if (splitterIdx >= splitters.length) {
            // 已经用完所有 splitter 还超限,强切到字符数
            const charCap = Math.floor(safeTokens / 1.6); // 中文保守估算
            for (let i = 0; i < chunk.length; i += charCap) {
                segments.push(chunk.slice(i, i + charCap));
            }
            return;
        }
        const parts = chunk.split(splitters[splitterIdx]);
        let buffer = "";
        for (const p of parts) {
            const test = buffer + p;
            if (countTokens(test) > safeTokens) {
                if (buffer) recurse(buffer, splitterIdx + 1);
                buffer = p;
            } else {
                buffer = test;
            }
        }
        if (buffer) recurse(buffer, splitterIdx + 1);
    };
    recurse(text, 0);
    return segments;
}

// 🟢 v2.5 多个向量取均值并 L2 归一化(代表整段语义)
function averageAndNormalize(vectors) {
    if (!vectors.length) return null;
    const dim = vectors[0].length;
    const avg = new Array(dim).fill(0);
    for (const v of vectors) {
        for (let i = 0; i < dim; i++) avg[i] += v[i];
    }
    for (let i = 0; i < dim; i++) avg[i] /= vectors.length;
    // L2 归一化(让平均后的向量保持单位长度,跟单段 embed 同一尺度)
    let norm = 0;
    for (let i = 0; i < dim; i++) norm += avg[i] * avg[i];
    norm = Math.sqrt(norm) || 1;
    for (let i = 0; i < dim; i++) avg[i] /= norm;
    return avg;
}

// 辅助：获取向量(v2.5 超长自动分段 + 均值化,不丢内容)
// 重试规则(retrieval_guard.runWithRetry):只有限流/服务端/超时/网络重试;
// 限流按 Retry-After(封顶 5 秒)只重试一次;鉴权与余额不重试,进入冷却。
// 带 budget 时每次尝试的超时从总预算里扣,并给后续步骤留出 reserveMs。
const EMBED_SINGLE_TIMEOUT_MS = 15000;

async function _getEmbeddingWithRetry(text, config, opts = {}) {
    const budget = opts.budget || null;
    const reserveMs = Number(opts.reserveMs) || 0;
    // 探针等附加调用传更短的单次超时与更少的尝试次数
    const singleMs = Number(opts.singleTimeoutMs) > 0 ? Number(opts.singleTimeoutMs) : EMBED_SINGLE_TIMEOUT_MS;
    const maxAttempts = Number(opts.maxAttempts) > 0 ? Number(opts.maxAttempts) : 3;
    return runWithRetry(
        async (attempt) => {
            let timeoutMs = singleMs;
            if (budget) {
                timeoutMs = budget.timeoutFor(singleMs, reserveMs);
                if (timeoutMs < 1000) {
                    budget.markExhausted("embed");
                    throw new RetrievalError(
                        "timeout",
                        "检索总预算不足,跳过嵌入请求",
                        { reason: "budget" },
                    );
                }
            }
            return _getEmbeddingSingle(text, config, {
                ...opts,
                timeoutMs,
                budgetLimited: timeoutMs < singleMs,
            });
        },
        {
            maxAttempts,
            budget,
            minAttemptMs: reserveMs + 1000,
            signal: opts.signal || null,
            onRetry: (attempt, e, delay) =>
                console.warn(
                    `[记恶 RAG] embed 第 ${attempt + 1} 次失败(${e.category || "unknown"}: ${e.message}),${delay}ms 后重试...`,
                ),
        },
    );
}

// opts: { budget, reserveMs, signal, prefs, ignoreCooldown }
async function getEmbedding(text, config, opts = {}) {
    if (!config || !config.key)
        throw new RetrievalError("auth", "API Key missing", {
            reason: "missing_config",
        });
    const prefs = opts.prefs || guardPrefs;
    const fp = fingerprint(config.url, config.model, config.key);
    if (prefs.cooldown_enabled && !opts.ignoreCooldown) {
        const cd = cooldownStore.get(fp);
        if (cd) {
            throw new RetrievalError(
                "cooldown",
                `嵌入凭据因${cd.category === "quota" ? "余额" : "鉴权"}问题冷却中,${formatClock(cd.until)} 前不发请求`,
                { until: cd.until, fp, reason: cd.category },
            );
        }
    }
    try {
        // 🟢 v2.5 长度检测 + 自动分段
        const tokens = countTokens(text);
        if (tokens > 7800) {
            const segments = splitByTokenLimit(text, 7800);
            console.log(
                `[记恶 RAG] 📏 文本 ${tokens} tokens 超 8192 上限,自动分 ${segments.length} 段 embed 后取均值向量`,
            );
            const vecs = [];
            for (const seg of segments) {
                const v = await _getEmbeddingWithRetry(seg, config, opts);
                vecs.push(v);
            }
            const merged = averageAndNormalize(vecs);
            if (!merged) throw new Error("分段 embed 全部失败");
            return merged;
        }
        return await _getEmbeddingWithRetry(text, config, opts);
    } catch (e) {
        if (prefs.cooldown_enabled && shouldEnterCooldown(e)) {
            const rec = cooldownStore.set(fp, {
                channel: "embed",
                category: e.category,
                minutes: prefs.cooldown_minutes,
                status: e.status,
                code: e.code,
            });
            e.until = rec.until;
            e.fp = fp;
            console.warn(
                `[记恶 冷却] 嵌入凭据 ${fp} 因 ${e.category} 进入冷却,至 ${formatClock(rec.until)}`,
            );
        }
        throw e;
    }
}

async function _getEmbeddingSingle(text, config, opts = {}) {
    try {
        // url 缺失要交给 requestEmbedding 按配置缺失报错;这里先取值会抛 TypeError 被当成网络错误重试
        const fetchUrl = `${String(config?.url ?? "").replace(/\/+$/, "")}/embeddings`;

        console.log(
            `[记恶 Debug] Embedding Request -> URL: ${fetchUrl}, Model: ${config.model}`,
        );

        const { vector } = await requestEmbedding(text, config, {
            signal: opts.signal,
            timeoutMs: opts.timeoutMs ?? EMBED_SINGLE_TIMEOUT_MS,
            budgetLimited: opts.budgetLimited,
        });
        registerKnownDim(config.url, config.model, vector.length);
        return vector;
    } catch (error) {
        console.error(
            `[记恶 RAG] ❌ Embedding Failed [${error.category || "unknown"}${error.status ? ` ${error.status}` : ""}${error.code != null ? ` code=${error.code}` : ""}]: ${error.message}`,
        );
        throw error;
    }
}

// 🟢 [新增] 辅助：请求重排模型 (带超时控制)
// 返回 { results, ms },results 已由代码按 relevance_score 降序排好;
// opts: { signal, timeoutMs, budgetLimited }
async function fetchRerank(query, documents, config, opts = {}) {
    if (!config || !config.key || !config.url)
        throw new RetrievalError("auth", "Rerank API 配置缺失", {
            reason: "missing_config",
        });
    if (!documents || documents.length === 0) return { results: [], ms: 0 };

    console.log(
        `[记恶 Rerank] 📡 发起重排请求 | 文档数: ${documents.length} | 模型: ${config.model}`,
    );
    const { results, ms } = await requestRerank(
        query,
        documents.map((d) => d.text),
        config,
        opts,
    );
    return { results, ms };
}

async function runInQueue(collectionId, task) {
    if (!writeQueues.has(collectionId)) {
        writeQueues.set(collectionId, Promise.resolve());
    }
    // 将任务追加到该 ID 的 Promise 链末尾
    const taskPromise = writeQueues.get(collectionId).then(() => task());
    writeQueues.set(
        collectionId,
        taskPromise.catch(() => {}),
    ); // 忽略错误防止阻塞队列
    return taskPromise;
}

// 🆕 新增：动态获取/创建 Index 实例的辅助函数
// ✨ [修改] 增加 allowCreate 参数，控制是否允许创建新库
async function getIndex(collectionId, allowCreate = true) {
    if (!collectionId) throw new Error("Collection ID is required");

    // 空名/纯点号名会让库目录落在向量根目录本身或其上级,一律拒绝
    const { safeName, dir: collectionPath } = libDirOf(collectionId);

    if (activeIndexes.has(safeName)) return activeIndexes.get(safeName);
    if (loadingPromises.has(safeName)) return loadingPromises.get(safeName);

    const loadTask = (async () => {
        console.log(
            `[记恶 Debug] 📂 Loading Index: ${safeName} (Create: ${allowCreate})`,
        );

        // ✨ [新增] 核心拦截逻辑：如果不允许创建，且文件夹不存在，直接返回 null
        if (!allowCreate && !fs.existsSync(collectionPath)) {
            console.log(`[记恶 RAG] 🛑 查询跳过不存在的库: ${safeName}`);
            return null;
        }

        // 下面是原有的创建/加载逻辑
        if (!fs.existsSync(collectionPath))
            fs.mkdirSync(collectionPath, { recursive: true });

        const indexInstance = new LocalIndex(collectionPath);

        // 注意：isIndexCreated 会检查 index.json
        // 如果不允许创建，但在上面的 existsSync通过了（说明有文件夹但可能没json），
        // 这里 LocalIndex 可能会尝试创建 json。
        // 为了最严格的控制，可以在这里再加一层判断，但通常 vectra 的行为是安全的。
        if (!(await indexInstance.isIndexCreated())) {
            await indexInstance.createIndex({
                version: 1,
                metadata_config: { indexed: ["tags", "index", "batch_id"] },
            });
        }

        try {
            const stats = await indexInstance.listItems();
            console.log(
                `[记恶 Debug] ✅ Index ${safeName} loaded with ${stats.length} items.`,
            );
            try {
                loadLibIdentity(safeName, collectionPath, stats);
            } catch (metaErr) {
                console.warn(
                    `[记恶 身份] 读取/回填 ${safeName} 身份文件失败: ${metaErr.message}`,
                );
            }
        } catch (e) {}

        return indexInstance;
    })();

    loadingPromises.set(safeName, loadTask);
    try {
        const instance = await loadTask;

        // ✨ [新增] 如果 loadTask 返回 null (因为不允许创建)，这里也返回 null
        if (!instance) {
            return null;
        }

        instance["_debug_id"] = collectionId;
        instance["_safe_name"] = safeName;
        activeIndexes.set(safeName, instance);
        return instance;
    } finally {
        // ✨ [新增] 只有在非 null 时才清理 promise，防止缓存了 null 状态
        // 不过为了简单，统一清理也没问题
        loadingPromises.delete(safeName);
    }
}

// 混维库查询:只对与查询同维度的条目计算相似度、排序取前 k。vectra 自带的 queryItems
// 对全部条目算分,维度不同的条目会得 NaN 或截断分并打乱排序,只能在这里自己算
async function queryMatchingDim(indexInstance, vector, k, filter) {
    const items = await indexInstance.listItems();
    const norm = ItemSelector.normalize(vector);
    const scored = [];
    for (const it of items) {
        if (!Array.isArray(it.vector) || it.vector.length !== vector.length) continue;
        if (filter && !ItemSelector.select(it.metadata, filter)) continue;
        const itemNorm = Number.isFinite(it.norm) && it.norm > 0 ? it.norm : ItemSelector.normalize(it.vector);
        const s = ItemSelector.normalizedCosineSimilarity(vector, norm, it.vector, itemNorm);
        if (Number.isFinite(s)) scored.push({ it, s });
    }
    scored.sort((a, b) => b.s - a.s);
    const out = [];
    for (const { it, s } of scored) {
        if (out.length >= k) break;
        const item = { ...it };
        if (item.metadataFile) {
            try {
                const p = path.join(indexInstance.folderPath, item.metadataFile);
                item.metadata = JSON.parse(await fs.promises.readFile(p, "utf8"));
            } catch (e) {
                // 元数据文件缺失的孤儿条目跳过,不让整库查询失败
                continue;
            }
        }
        out.push({ item, score: s });
    }
    return out;
}

function hasQueryDim(res, vector) {
    const v = res && res.item && res.item.vector;
    return !Array.isArray(v) || v.length === vector.length;
}

// 🕵️‍♂️ 调试增强版：安全查询
async function queryIndexSafe(indexInstance, vector, k, filter) {
    try {
        const safeFilter = filter || undefined;
        const libSafe = indexInstance && indexInstance._safe_name;
        const meta = libSafe ? libMeta.get(libSafe) : null;
        if (meta && meta.mixed && Array.isArray(vector)) {
            return await queryMatchingDim(indexInstance, vector, k, safeFilter);
        }
        const arity = indexInstance.queryItems.length;

        // console.log(`[记恶 Debug] 🔎 执行检索 | Arity: ${arity} | K: ${k} | Filter: ${safeFilter ? "有" : "无"}`);

        let results;

        // ⚡ 核心修复：只要参数个数 >= 4，都视为新版逻辑
        // 新版签名：queryItems(vector, queryString, topK, filter, minScore?)
        if (arity >= 4) {
            // 必须传第二个参数为 "" (空字符串) 来跳过文本匹配
            results = await indexInstance.queryItems(vector, "", k, safeFilter);
        }
        // 旧版逻辑 (v0.x)
        else {
            if (safeFilter) {
                results = await indexInstance.queryItems(vector, k, safeFilter);
            } else {
                results = await indexInstance.queryItems(vector, k);
            }
        }

        // console.log(`[记恶 Debug] ✅ 检索返回 ${results ? results.length : 0} 条`);
        // 安全网:未标混维的库若混进了别的维度,丢掉维度不符或分数非有限的条目
        return (results || []).filter(
            (r) => hasQueryDim(r, vector) && Number.isFinite(r.score),
        );
    } catch (e) {
        console.error(`[记恶 CRITICAL] ❌ 检索函数崩溃:`, e);
        return [];
    }
}

// 🆕 P2(2026-06)/ 2026-07 audit 重修:库内时间衰减。
// 【重要事实】metadata.timestamp 实为 narrative_time = 聊天文件物理创建时间,
// 对同一 chat 是常量(实测 26/26 库 distinct=1)—— 旧版按"墙钟-timestamp"算
// 年龄,库内所有切片衰减因子完全相同,"新切片优先"从未发生过。
// 【修法】当前会话库改用叙事距离(批距):age = 当前最大批次号 − 切片 batch_id。
// RP 的"时间"是故事进度不是物理日历(Generative Agents 的时钟本就是沙盒叙事
// 时间;Zep 双时间轴同理)。跨库(extraChatFiles)回退墙钟轴做库间区分。
// floor 0.85 → 再老最多降 15%,相似度差距明显时老切片照样赢。rerank_score 不受影响。
const TIME_DECAY = {
    enabled: true,
    half_life_batches: 8, // 批距半衰期(trigger_interval=10 时 ≈ 80 楼)
    half_life_days: 30, // 跨库墙钟轴的半衰期(库间区分用)
    floor: 0.85, // 衰减下限(最多打 85 折)
};

function applyTimeDecay(res, taskTag, sessCtx = null) {
    if (!TIME_DECAY.enabled) return;
    // 🛡️ 只衰减对话记忆(episodic)。KB 知识库是设定集(semantic),其 timestamp
    // 是导入时间,与内容时效无关 —— 按导入时间衰减会误杀老设定文档(KB 路径
    // 还有 minScore>=0.5 过滤,衰减后必被错误过滤)。
    if (taskTag && String(taskTag).toUpperCase().includes("KB")) return;

    // 轴一(叙事批距):当前会话库 + 前端带了批次水位 + 切片有 batch_id
    const maxBatch =
        sessCtx && Number.isFinite(Number(sessCtx.maxBatchId))
            ? Number(sessCtx.maxBatchId)
            : -1;
    const batchId = Number(res.item?.metadata?.batch_id);
    if (
        maxBatch >= 0 &&
        sessCtx.id &&
        res._source_collection === sessCtx.id &&
        Number.isFinite(batchId) &&
        batchId >= 0
    ) {
        const ageBatches = Math.max(0, maxBatch - batchId);
        const decay =
            TIME_DECAY.floor +
            (1 - TIME_DECAY.floor) *
                Math.pow(0.5, ageBatches / TIME_DECAY.half_life_batches);
        res._pre_decay_score = res.score;
        res.score *= decay;
        res._time_decay = Number(decay.toFixed(4));
        res._decay_axis = "batch";
        return;
    }

    // 轴二(墙钟,跨库回退):batch_id 缺失(-1 兜底老切片/卷摘要)或历史库。
    // 已知局限:库内 timestamp 同值时此轴无库内区分,只做库间整体区分。
    const ts = Number(res.item?.metadata?.timestamp);
    if (!(ts > 0)) return;
    const ageDays = Math.max(0, (Date.now() - ts) / 86400000);
    const decay =
        TIME_DECAY.floor +
        (1 - TIME_DECAY.floor) *
            Math.pow(0.5, ageDays / TIME_DECAY.half_life_days);
    res._pre_decay_score = res.score;
    res.score *= decay;
    res._time_decay = Number(decay.toFixed(4));
    res._decay_axis = "wall";
}

// 🆕 T6(2026-06,借鉴小白X metrics.js detectIssues):检索质量自评。
// 复杂管线(5桶+BM25+稠密门+RRF+rerank+衰减)零观测=调参全靠玄学。
// 每次召回基于全链路观测对象跑一遍规则诊断,问题随响应返回并打印——
// 阈值漂移、某轨退化、性能回归即时暴露。规则式,不耗 LLM。
function detectRetrievalIssues(m) {
    const issues = [];
    const q = m.query || {};
    const vc = m.vector_chat || {};
    const bc = m.bm25_chat || {};
    const f = m.fusion || {};

    if (q.vector_text_len > 0 && !q.has_query_vector) {
        issues.push("❗ 有检索文本但查询向量为空 — embedding 调用疑似失败");
    }
    if (vc.count === 0 && bc.after_gate > 0) {
        issues.push(
            "⚠️ 向量轨零命中但 BM25 有结果 — 检查 embed 配置/库是否为空/min_score 是否过高",
        );
    }
    if (bc.raw > 0 && bc.gated_out / bc.raw > 0.6) {
        issues.push(
            `⚠️ 稠密门剔除率 ${Math.round((bc.gated_out / bc.raw) * 100)}% — BM25 词典字面碰撞严重,或 minCosine 过严`,
        );
    }
    if (vc.count > 0 && bc.after_gate > 0 && f.overlap === 0) {
        issues.push(
            "ℹ️ 双轨零重叠 — 向量与 BM25 检索词构建可能分歧过大(各说各话)",
        );
    }
    if (vc.reranked > 0 && vc.max_rerank != null && vc.max_rerank < 0.3) {
        issues.push(
            `⚠️ rerank 最高分仅 ${vc.max_rerank} — 本轮召回与查询整体相关性差`,
        );
    }
    // 重排整轮失败时 fallback 会照常装盘,只看 max_rerank 永远发现不了
    if (
        vc.rerank_enabled &&
        !vc.rerank_skipped &&
        vc.count > 0 &&
        vc.reranked === 0
    ) {
        issues.push(
            `❗ 开着重排但本轮一条都没重排上(类别 ${vc.rerank_category || "未知"})`,
        );
    }
    if (
        vc.rerank_enabled &&
        vc.rerank_sent > 0 &&
        vc.rerank_returned > 0 &&
        vc.rerank_returned < vc.rerank_sent
    ) {
        issues.push(
            `⚠️ 重排只返回了 ${vc.rerank_returned}/${vc.rerank_sent} 条 — 服务商截断了结果,其余候选未参与分配`,
        );
    }
    if (vc.rerank_enabled && vc.rerank_skipped === "no_config") {
        issues.push("⚠️ 开着重排但重排 API 的地址或 key 为空,本轮按向量分装盘");
    }
    if (vc.rerank_enabled && vc.rerank_skipped === "few_candidates") {
        issues.push("ℹ️ 按装盘规则试装后候选全部能装入,已跳过重排");
    } else if (
        vc.rerank_enabled &&
        (vc.rerank_skipped === "cooldown" || vc.rerank_skipped === "budget")
    ) {
        issues.push(
            `⚠️ 本轮跳过重排(${vc.rerank_skipped === "cooldown" ? "重排凭据冷却中" : "检索总预算不足"})`,
        );
    }
    if (q.embed_category === "cooldown") {
        issues.push("⚠️ 嵌入凭据冷却中 — 本轮只用 BM25");
    }
    if (q.guard_skipped > 0) {
        issues.push(
            `⚠️ ${q.guard_skipped} 个向量库与当前嵌入模型维度或身份不符,已跳过`,
        );
    }
    if (q.guard_mixed > 0) {
        issues.push(
            `⚠️ ${q.guard_mixed} 个向量库库内混维或混模型 — 只用与查询同维度的条目检索,建议完整重建`,
        );
    }
    if (f.merged === 0 && (q.vector_text_len > 0 || q.bm25_text_len > 0)) {
        issues.push("❗ 融合结果为空 — 本轮无任何记忆注入");
    }
    if (m.timing_ms > 5000) {
        issues.push(`⚠️ 检索总耗时 ${m.timing_ms}ms — 性能回归预警`);
    }
    if (vc.count > 0 && vc.decayed === 0) {
        issues.push(
            "ℹ️ 无切片带时间衰减标记 — timestamp 可能缺失(衰减未生效)",
        );
    }
    return issues;
}

// 🆕 T2+T3(2026-06,借鉴小白X Dense-Gated Lexical + must-keep):
// BM25 字面碰撞的经典毒点 —— 常见词命中一堆语义无关切片,直接 RRF 会把噪声融进结果。
// 稠密门:仅 BM25 命中(向量轨没同时命中)的切片,其存储向量须与查询向量 cosine ≥ 阈值
// 才准进融合("词法提名、向量政审")。
// 豁免(must-keep):_is_intent 意图保送(时间极值特种检索)与 BM25 排名最高的 N 条
// —— 防冷门专名(只在某楼出现的人名物名)词法命中了却被向量分低联手淘汰。
// 设计原则:只能减噪不能误杀 —— 查不到向量/任何异常一律放行。
const DENSE_GATE = {
    enabled: true,
    minCosine: 0.35, // 对话切片语义分布广,阈值保守
    mustKeepTop: 1, // BM25 最自信的头部命中豁免数
};

function cosineSim(a, b) {
    if (!a || !b || a.length !== b.length) return null;
    let dot = 0,
        na = 0,
        nb = 0;
    for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    const denom = Math.sqrt(na) * Math.sqrt(nb);
    return denom > 0 ? dot / denom : null;
}

async function denseGateBm25(bm25List, vecKeySet, queryVector) {
    if (
        !DENSE_GATE.enabled ||
        !queryVector ||
        !Array.isArray(bm25List) ||
        bm25List.length === 0
    ) {
        return bm25List;
    }
    const kept = [];
    let rank = 0;
    for (const item of bm25List) {
        rank++;
        // 双轨同时命中 → 向量已背书(身份口径与融合归并一致:同库同编号,或同编号同正文)
        if (hasAnyKey(vecKeySet, item)) {
            kept.push(item);
            continue;
        }
        // must-keep 豁免:意图保送 / BM25 头部命中
        if (item._is_intent || rank <= DENSE_GATE.mustKeepTop) {
            item._gate = "exempt";
            kept.push(item);
            continue;
        }
        try {
            const dbId = item._source_collection || item.dbId;
            if (!dbId || dbId === "Unknown" || item.id == null) {
                kept.push(item); // 无从查证,放行
                continue;
            }
            // allowCreate=false:库名异常时绝不能创建垃圾向量库目录
            const idx = await getIndex(dbId, false);
            if (!idx) {
                kept.push(item); // 库不存在,放行
                continue;
            }
            const stored = await idx.getItem(item.id);
            const cos =
                stored && stored.vector
                    ? cosineSim(queryVector, stored.vector)
                    : null;
            if (cos === null || cos >= DENSE_GATE.minCosine) {
                if (cos !== null) item._gate_cos = Number(cos.toFixed(4));
                kept.push(item);
            } else {
                item._gate_cos = Number(cos.toFixed(4));
                console.log(
                    `[记恶 稠密门] 🚫 BM25-only 命中被剔除 (cos=${cos.toFixed(4)} < ${DENSE_GATE.minCosine}) | ${String(item.text || "").slice(0, 40)}…`,
                );
            }
        } catch (e) {
            kept.push(item); // 异常放行
        }
    }
    return kept;
}

async function queryMultiIndices(
    indices,
    vector,
    k,
    filter = null,
    taskTag = "RAG",
    recentWeight = 0,
    currentSessionId = null,
    ignoreIds = [],
) {
    console.log(
        `[记恶 Debug] [${taskTag}] 🚀 并行检索 ${indices.length} 个库...`,
    );

    // 🆕 audit 修:currentSessionId 兼容两种形态 —— 字符串(旧)或
    // {id, maxBatchId} 对象(带叙事批次水位,供批距衰减轴用)
    const sessCtx =
        currentSessionId && typeof currentSessionId === "object"
            ? currentSessionId
            : { id: currentSessionId, maxBatchId: -1 };

    const promises = indices.map(async (idx) => {
        const sourceCollection = idx._debug_id || null;
        // 上游 0.2 排除集作用域化:ignoreIds 只套在当前会话库上。
        // ⚠️ 融合红线:第三参必须传 sessCtx.id(字符串),不能传 sessCtx 对象,
        // 否则 normalizeCollectionId(String(object)) 永不匹配,排除集静默失效。
        const scopedFilter = buildScopedIgnoreFilter(
            filter,
            sourceCollection,
            sessCtx.id,
            ignoreIds,
        );
        const results = await queryIndexSafe(idx, vector, k, scopedFilter);

        // 🔥 [修改这里] 为每个结果附带来源库的 ID
        return results.map((res) => {
            res._source_collection = sourceCollection || "unknown_lib";

            // 🆕 P2:库内时间衰减(先衰减原始相似度,再加库级近因权重;KB 任务跳过)
            applyTimeDecay(res, taskTag, sessCtx);

            // 🟢 [新增核心逻辑] 近因加权：只对当前数据库的分数进行提升
            if (
                recentWeight > 0 &&
                sessCtx.id &&
                res._source_collection === sessCtx.id
            ) {
                const oldScore = res.score; // 记录原始分数
                res.score += Number(recentWeight);
                res._is_weighted = true; // 打上标记，供前端日志读取

                // 🟢 [优化] 打印后端加权日志，带上步骤和来源数据库
                const indexStr = res.item.metadata?.index || "unknown";
                console.log(
                    `[记恶 加权] [${taskTag}] 📦 ${res._source_collection} | ⬆️ Index ${indexStr} | 分数: ${oldScore.toFixed(4)} -> ${res.score.toFixed(4)} (+${recentWeight})`,
                );
            }

            return res;
        });
    });

    const resultsArrays = await Promise.all(promises);

    // 拍平结果
    let allResults = resultsArrays.flat();
    console.log(
        `[记恶 Debug] [${taskTag}] 📊 聚合所有库结果，共 ${allResults.length} 条 (排序前)`,
    );

    // 排序
    allResults.sort((a, b) => b.score - a.score);

    // 截取
    return allResults.slice(0, 50);
}

// 🔥 修复版：动态策略执行器 (100% 保留原生后续步骤逻辑，采用拦截器模式重排)
// runtime: { budget, signal, prefs } —— 本轮 /query 的总预算、客户端断开信号与守卫偏好
async function performDynamicStrategy(
    indices,
    vector,
    config,
    ignoreIds = [],
    runtime = {},
) {
    let finalResults = [];
    let usedIds = new Set();
    let debugLogs = [];
    let echoCandidatePool = [];
    const steps = config.steps || [];
    const multiplier = config.global_multiplier || 2;
    const globalMinScore = config.min_score || 0;
    const recentWeight = config.recent_weight || 0;
    // audit 修:打包成 {id, maxBatchId} 供批距衰减轴使用(queryMultiIndices 兼容两形态)
    const currentSessionId = {
        id: config.current_session_id || null,
        maxBatchId: Number.isFinite(Number(config.current_max_batch_id))
            ? Number(config.current_max_batch_id)
            : -1,
    };

    // 🟢 提取我们附加在 config 上的重排参数
    const searchText = config.searchText;
    const rerankConfig = config.rerankConfig || {};
    const budget = runtime.budget || null;
    const abortSignal = runtime.signal || null;
    const prefs = runtime.prefs || guardPrefs;
    // 诊断放在闭包外:executeRerankFlush 一轮可能被调两次,第二次直接 return,不能重置
    const rerankDiag = {
        enabled: !!rerankConfig.enabled,
        ok: false,
        category: null,
        skipped: rerankConfig.enabled
            ? rerankConfig.api && searchText
                ? "not_run"
                : "no_config"
            : "disabled",
        ms: 0,
        sent: 0,
        returned: 0,
        status: null,
        code: null,
        fp: null,
        until: null,
    };

    console.log(
        `[记恶 RAG] 🚀 执行策略 | 步骤数: ${steps.length} | 排除ID: ${ignoreIds.length} 个 [${ignoreIds.join(", ")}]`,
    );

    // =========================================================
    // 原生：动态构建“功能性标签池”
    // =========================================================
    let functionalTagsSet = new Set();
    steps.forEach((s) => {
        if (["important", "status", "period", "special"].includes(s.type)) {
            if (s.labels && Array.isArray(s.labels)) {
                s.labels.forEach((l) => functionalTagsSet.add(l.toLowerCase()));
            }
            if (s.target_tag) {
                functionalTagsSet.add(s.target_tag.toLowerCase());
            }
        }
    });

    const buildFilter = (stepFilter = {}) => {
        return stepFilter;
    };

    let detectedVibeTag = null;
    let detectedImportantLabels = [];

    // =========================================================
    // 🧠 新增：重排专用缓存池
    // =========================================================
    let basePool = [];
    let importantPool = [];
    let baseStepConfig = null;
    let importantStepConfig = null;

    // 🧠 新增：重排结算函数 (在进入 Status/Diversity 前执行，确保 usedIds 同步)
    const executeRerankFlush = async () => {
        if (!baseStepConfig && !importantStepConfig) return; // 没有需要重排的数据

        // 降级与兜底逻辑 (如果没开重排或重排失败，按原生分数录入)
        const fallback = () => {
            if (baseStepConfig) {
                let added = 0;
                for (const res of basePool) {
                    if (added >= baseStepConfig.count) break;
                    if (usedIds.has(res.item.id)) continue;
                    if (res.score < globalMinScore) continue;
                    finalResults.push(res);
                    usedIds.add(res.item.id);
                    added++;
                    debugLogs.push({
                        step: "Step 1: BASE",
                        library: res._source_collection,
                        uniqueID: res.item.metadata.index,
                        tags: (res.item.metadata.tags || []).join(", "),
                        score: res._is_weighted
                            ? `${res.score.toFixed(4)} (⬆️+${recentWeight})`
                            : res.score.toFixed(4),
                    });
                }
            }
            if (importantStepConfig && importantStepConfig.labels) {
                const stepThreshold = Math.max(0, globalMinScore - 0.2);
                importantStepConfig.labels.forEach((label) => {
                    let countForThisLabel = 0;
                    for (const res of importantPool) {
                        if (countForThisLabel >= importantStepConfig.count)
                            break;
                        if (usedIds.has(res.item.id)) continue;

                        // 🔒 仅在未重排时，Important 遵守降分门槛
                        if (res.score < stepThreshold) continue;

                        const tags = (res.item.metadata.tags || []).map((t) =>
                            t.toLowerCase(),
                        );
                        if (tags.includes(label.toLowerCase())) {
                            finalResults.push(res);
                            usedIds.add(res.item.id);
                            countForThisLabel++;
                            debugLogs.push({
                                step: "Step 2: IMPORTANT",
                                library: res._source_collection,
                                uniqueID: res.item.metadata.index,
                                tags: (res.item.metadata.tags || []).join(", "),
                                score: res._is_weighted
                                    ? `${res.score.toFixed(4)} (⬆️+${recentWeight})`
                                    : res.score.toFixed(4),
                            });
                        }
                    }
                });
            }
        };

        // 按给定顺序装盘(不设分数门):重排成功时按重排分,候选少于名额时按向量分
        const allocateRanked = (rankedItems, viaRerank) => {
            const scoreText = (res, withBase) => {
                const base = res._is_weighted
                    ? `${res.score.toFixed(4)} (⬆️+${recentWeight})`
                    : res.score.toFixed(4);
                if (!viaRerank) return base;
                return withBase
                    ? `${base} ➡️ 精排: ${res._rerank_score.toFixed(4)}`
                    : `精排: ${res._rerank_score.toFixed(4)}`;
            };
            // 1. 分配给 Base
            if (baseStepConfig) {
                let added = 0;
                for (const res of rankedItems) {
                    if (added >= baseStepConfig.count) break;
                    if (usedIds.has(res.item.id)) continue;
                    finalResults.push(res);
                    usedIds.add(res.item.id);
                    added++;
                    debugLogs.push({
                        step: viaRerank ? "Rerank: BASE" : "Step 1: BASE",
                        library: res._source_collection,
                        uniqueID: res.item.metadata.index,
                        tags: (res.item.metadata.tags || []).join(", "),
                        score: scoreText(res, true),
                    });
                }
            }

            // 2. 分配给 Important (按标签)
            if (importantStepConfig && importantStepConfig.labels) {
                importantStepConfig.labels.forEach((label) => {
                    let countForThisLabel = 0;
                    for (const res of rankedItems) {
                        if (countForThisLabel >= importantStepConfig.count)
                            break;
                        if (usedIds.has(res.item.id)) continue;

                        const tags = (res.item.metadata.tags || []).map((t) =>
                            t.toLowerCase(),
                        );
                        if (tags.includes(label.toLowerCase())) {
                            finalResults.push(res);
                            usedIds.add(res.item.id);
                            countForThisLabel++;
                            debugLogs.push({
                                step: viaRerank
                                    ? "Rerank: IMPORTANT"
                                    : "Step 2: IMPORTANT",
                                library: res._source_collection,
                                uniqueID: res.item.metadata.index,
                                tags: (res.item.metadata.tags || []).join(", "),
                                score: scoreText(res, false),
                            });
                        }
                    }
                });
            }
        };

        if (rerankConfig.enabled && rerankConfig.api && searchText) {
            const rCount = parseInt(rerankConfig.count) || 30;
            const halfCount = Math.floor(rCount / 2);

            const toRerankBase = basePool.slice(0, halfCount);
            const toRerankImp = importantPool.slice(
                0,
                rCount - toRerankBase.length,
            );

            const rerankMap = new Map();
            [...toRerankBase, ...toRerankImp].forEach((item) => {
                if (!rerankMap.has(item.item.id)) {
                    rerankMap.set(item.item.id, {
                        id: item.item.id,
                        text: item.item.metadata.text,
                        originalData: item,
                    });
                }
            });

            const documentsToSend = Array.from(rerankMap.values());
            const quota = rerankQuota(baseStepConfig, importantStepConfig);
            const api = rerankConfig.api;
            const rfp = fingerprint(api.url, api.model, api.key);
            rerankDiag.fp = rfp;
            const cd = prefs.cooldown_enabled ? cooldownStore.get(rfp) : null;
            const capMs = (Number(api.timeout) || 30) * 1000;
            // 按向量分排好的候选,跳过重排时就按这个顺序装盘
            const byScore = documentsToSend
                .map((d) => d.originalData)
                .sort((a, b) => b.score - a.score);
            // 名额数不等于能装进的条数(Important 只收带标签的):按装盘规则试装,全部装进才跳过
            const allFit =
                simulateAllocation(byScore, baseStepConfig, importantStepConfig, usedIds) ===
                documentsToSend.length;
            // 开关开着但地址或 key 没填:是配置状态,不是服务商拒绝,按跳过处理
            const skip =
                !api.url || !api.key
                    ? "no_config"
                    : decideRerankSkip({
                          aborted: !!(abortSignal && abortSignal.aborted),
                          cooldown: cd,
                          docCount: documentsToSend.length,
                          quota,
                          allFit,
                          budgetRemainingMs: budget ? budget.remaining() : null,
                      });
            rerankDiag.skipped = skip;

            if (skip === "aborted" || skip === "no_config") {
                fallback();
            } else if (skip === "cooldown") {
                rerankDiag.until = cd.until;
                console.warn(
                    `[记恶 Rerank] ⏸️ 重排凭据 ${rfp} 冷却中(${cd.category}),至 ${formatClock(cd.until)},本轮按向量分装盘`,
                );
                fallback();
            } else if (skip === "few_candidates") {
                // 沿用原重排路径的不设分数门,只把排序依据换成向量分(试装已确认全部装得进)
                allocateRanked(byScore, false);
            } else if (skip === "budget") {
                budget.markExhausted("rerank");
                fallback();
            } else {
                const t0 = Date.now();
                rerankDiag.sent = documentsToSend.length;
                try {
                    const { results } = await runWithRetry(
                        async () => {
                            const timeoutMs = budget
                                ? budget.timeoutFor(capMs, 1500)
                                : capMs;
                            if (timeoutMs < 1000) {
                                if (budget) budget.markExhausted("rerank");
                                throw new RetrievalError(
                                    "timeout",
                                    "检索总预算不足,跳过重排请求",
                                    { reason: "budget" },
                                );
                            }
                            return fetchRerank(searchText, documentsToSend, api, {
                                signal: abortSignal,
                                timeoutMs,
                                budgetLimited: timeoutMs < capMs,
                            });
                        },
                        {
                            maxAttempts: 2,
                            budget,
                            minAttemptMs: 2500,
                            signal: abortSignal,
                            onRetry: (attempt, e, delay) =>
                                console.warn(
                                    `[记恶 Rerank] 第 ${attempt + 1} 次失败(${e.category}: ${e.message}),${delay}ms 后重试`,
                                ),
                        },
                    );
                    rerankDiag.ms = Date.now() - t0;
                    rerankDiag.ok = true;
                    rerankDiag.returned = results.length;
                    console.log(
                        `[记恶 Rerank] 🎯 重排成功！送审 ${documentsToSend.length} 返回 ${results.length} | ${rerankDiag.ms}ms`,
                    );
                    const rankedItems = results.map((r) => {
                        const originalObj = documentsToSend[r.index].originalData;
                        originalObj._rerank_score = r.relevance_score;
                        return originalObj;
                    });
                    allocateRanked(rankedItems, true);
                } catch (e) {
                    rerankDiag.ms = Date.now() - t0;
                    const cls =
                        e && e.isRetrievalError
                            ? { category: e.category, reason: e.reason }
                            : classifyException(e);
                    rerankDiag.category = cls.category;
                    rerankDiag.status = e?.status ?? null;
                    rerankDiag.code = e?.code ?? null;
                    if (cls.category === "aborted") rerankDiag.skipped = "aborted";
                    if (prefs.cooldown_enabled && shouldEnterCooldown(cls)) {
                        const rec = cooldownStore.set(rfp, {
                            channel: "rerank",
                            category: cls.category,
                            minutes: prefs.cooldown_minutes,
                            status: e?.status,
                            code: e?.code,
                        });
                        rerankDiag.until = rec.until;
                        console.warn(
                            `[记恶 冷却] 重排凭据 ${rfp} 因 ${cls.category} 进入冷却,至 ${formatClock(rec.until)}`,
                        );
                    }
                    console.error(
                        `[记恶 Rerank] ❌ 重排失败 [${cls.category}${e?.status ? ` ${e.status}` : ""}${e?.code != null ? ` code=${e.code}` : ""}],回退粗排逻辑:`,
                        e?.message,
                    );
                    fallback();
                }
            }
        } else {
            fallback();
        }

        // 结算完毕，清空拦截缓存
        baseStepConfig = null;
        importantStepConfig = null;
    };

    // =========================================================
    // 循环执行步骤
    // =========================================================
    for (let i = 0; i < steps.length; i++) {
        const step = steps[i];
        if (step.count <= 0) continue;

        // 预算只能在步骤之间检查:已开始的 vectra 读盘无法中途打断
        if (abortSignal && abortSignal.aborted) {
            console.warn(`[记恶 RAG] ⏹️ 客户端已断开,停止剩余检索步骤`);
            break;
        }
        if (budget && budget.remaining() < 500) {
            budget.markExhausted("vector_steps");
            console.warn(
                `[记恶 RAG] ⏱️ 检索总预算耗尽,跳过剩余向量步骤(从 ${step.type} 起)`,
            );
            break;
        }

        // 🟢 核心：当遇到非 Base 和 Important 时，说明粗筛完毕，立即结算重排，
        // 这样后续的 Status/Diversity 才能正确识别 usedIds，避免重复并正确截取 Top N
        if (step.type !== "base" && step.type !== "important") {
            await executeRerankFlush();
        }

        let stepCoeff = 1.0;
        let useGlobalMultiplier = true;

        switch (step.type) {
            case "base":
                stepCoeff = 5;
                break;
            case "important":
                stepCoeff = 2;
                break;
            case "diversity":
                stepCoeff = 1.5;
                break;
            default:
                stepCoeff = 1.5;
                break;
        }

        const finalMultiplier = useGlobalMultiplier
            ? multiplier * stepCoeff
            : stepCoeff;
        let candidateK = Math.max(Math.ceil(step.count * finalMultiplier), 2);
        if (
            rerankConfig.enabled &&
            (step.type === "base" || step.type === "important")
        ) {
            const rCount = parseInt(rerankConfig.count) || 30;
            const halfQuota = Math.ceil(rCount / 2);
            candidateK = Math.max(candidateK, halfQuota);
        }
        console.log(
            `[Step ${i + 1} - ${step.type}] Count: ${step.count} | Multiplier: ${finalMultiplier.toFixed(1)}x | Candidates Per DB: ${candidateK}`,
        );

        let candidates = [];

        switch (step.type) {
            case "base":
                baseStepConfig = step; // 拦截交给重排
                candidates = await queryMultiIndices(
                    indices,
                    vector,
                    candidateK,
                    buildFilter({}),
                    "Step: BASE",
                    recentWeight,
                    currentSessionId,
                    ignoreIds,
                );

                // 🌟 原生 Vibe Tag 捕获逻辑 (完全没改)
                if (!detectedVibeTag && candidates.length > 0) {
                    const topItem = candidates[0].item.metadata;
                    const topTags = topItem.tags || [];
                    detectedVibeTag = topTags.find(
                        (t) => !functionalTagsSet.has(t.toLowerCase()),
                    );
                    if (detectedVibeTag) {
                        console.log(
                            `   [Base] 捕获 Vibe: ${detectedVibeTag} (已排除功能词)`,
                        );
                    }
                }
                candidates.sort((a, b) => b.score - a.score);

                if (echoCandidatePool.length === 0) {
                    echoCandidatePool = candidates.slice(0, 50);
                    console.log(
                        `[记恶 Strategy] 🌊 已捕获 Base 全局池用于回响 (Top ${echoCandidatePool.length})`,
                    );
                }
                basePool = candidates.slice(0, 50); // 存入重排池
                continue; // 🚨 跳过原生聚合循环

            case "important":
                importantStepConfig = step; // 拦截交给重排
                if (step.labels && step.labels.length > 0) {
                    detectedImportantLabels = step.labels; // 记录用于后续排除
                    const impPromises = step.labels.map((label) =>
                        queryMultiIndices(
                            indices,
                            vector,
                            candidateK,
                            buildFilter({ tags: { $in: [label] } }),
                            "Step: IMPORTANT",
                            recentWeight,
                            currentSessionId,
                            ignoreIds,
                        ),
                    );
                    const impResults = await Promise.all(impPromises);

                    // 👇 完全恢复你的分路均衡逻辑，确保每个标签都能公平地进入重排池
                    let tempCandidates = [];
                    const tempUsedIds = new Set(usedIds);
                    const isRerankActive =
                        rerankConfig.enabled && rerankConfig.api && searchText;
                    const stepThreshold = isRerankActive
                        ? -999
                        : Math.max(0, globalMinScore - 0.2);

                    impResults.forEach((list) => {
                        list.sort((a, b) => b.score - a.score);
                        let countForThisLabel = 0;

                        const poolLimitForLabel = Math.max(step.count * 3, 5);

                        for (const res of list) {
                            if (countForThisLabel >= poolLimitForLabel) break;
                            if (tempUsedIds.has(res.item.id)) continue;

                            // 这里会自动根据 isRerankActive 决定是否卡分数
                            if (res.score < stepThreshold) continue;

                            tempCandidates.push(res);
                            tempUsedIds.add(res.item.id);
                            countForThisLabel++;
                        }
                    });

                    importantPool = tempCandidates; // 将均衡提取的候选人放入重排池
                    console.log(
                        `   [Important] 分路检索放入重排池: 触发 ${step.labels.join(", ")}`,
                    );
                }
                continue; // 🚨 跳过原生聚合循环，去下一步

            case "status":
                if (step.labels && step.labels.length > 0) {
                    const statusPromises = step.labels.map((label) =>
                        queryMultiIndices(
                            indices,
                            vector,
                            candidateK,
                            buildFilter({ tags: { $in: [label] } }),
                            "Step: STATUS",
                            recentWeight,
                            currentSessionId,
                            ignoreIds,
                        ),
                    );
                    const statusResults = await Promise.all(statusPromises);

                    candidates = [];
                    const tempUsedIds = new Set(usedIds);
                    const stepThreshold = Math.max(0, globalMinScore - 0.2);

                    statusResults.forEach((list) => {
                        list.sort((a, b) => b.score - a.score);
                        let countForThisLabel = 0;
                        for (const res of list) {
                            if (countForThisLabel >= step.count) break;
                            if (tempUsedIds.has(res.item.id)) continue;
                            candidates.push(res);
                            tempUsedIds.add(res.item.id);
                            countForThisLabel++;
                        }
                    });
                }
                break;

            case "period":
                if (step.labels && step.labels.length > 0) {
                    const periodPromises = step.labels.map((label) =>
                        queryMultiIndices(
                            indices,
                            vector,
                            candidateK,
                            buildFilter({ tags: { $in: [label] } }),
                            "Step: PERIOD",
                            recentWeight,
                            currentSessionId,
                            ignoreIds,
                        ),
                    );
                    const periodResults = await Promise.all(periodPromises);

                    candidates = [];
                    const tempUsedIds = new Set(usedIds);
                    const stepThreshold = Math.max(0, globalMinScore - 0.2);

                    periodResults.forEach((list) => {
                        list.sort((a, b) => b.score - a.score);
                        let countForThisLabel = 0;
                        for (const res of list) {
                            if (countForThisLabel >= step.count) break;
                            if (tempUsedIds.has(res.item.id)) continue;
                            candidates.push(res);
                            tempUsedIds.add(res.item.id);
                            countForThisLabel++;
                        }
                    });
                    console.log(
                        `   [Period] 生理分支检索: 触发 ${step.labels.join(", ")}`,
                    );
                }
                break;

            case "special":
                if (step.labels && step.labels.length > 0) {
                    const specialPromises = step.labels.map((label) =>
                        queryMultiIndices(
                            indices,
                            vector,
                            candidateK,
                            buildFilter({ tags: { $in: [label] } }),
                            "Step: SPECIAL",
                            recentWeight,
                            currentSessionId,
                            ignoreIds,
                        ),
                    );
                    const specialResults = await Promise.all(specialPromises);

                    candidates = [];
                    const tempUsedIds = new Set(usedIds);
                    const stepThreshold = Math.max(0, globalMinScore - 0.2);

                    specialResults.forEach((list) => {
                        list.sort((a, b) => b.score - a.score);
                        let countForThisLabel = 0;
                        for (const res of list) {
                            if (countForThisLabel >= step.count) break;
                            if (tempUsedIds.has(res.item.id)) continue;
                            candidates.push(res);
                            tempUsedIds.add(res.item.id);
                            countForThisLabel++;
                        }
                    });
                } else if (step.target_tag) {
                    candidates = await queryMultiIndices(
                        indices,
                        vector,
                        candidateK,
                        buildFilter({ tags: { $in: [step.target_tag] } }),
                        "Chat",
                        recentWeight,
                        currentSessionId,
                        ignoreIds,
                    );
                }
                break;

            case "diversity":
                // 🌟 原生丰富度逻辑 (完全没改)
                const excludeTags = [...detectedImportantLabels];
                if (detectedVibeTag && !excludeTags.includes(detectedVibeTag)) {
                    excludeTags.push(detectedVibeTag);
                }

                if (excludeTags.length > 0) {
                    candidates = await queryMultiIndices(
                        indices,
                        vector,
                        candidateK,
                        buildFilter({ tags: { $nin: excludeTags } }),
                        "Step: DIVERSITY",
                        recentWeight,
                        currentSessionId,
                        ignoreIds,
                    );
                } else {
                    candidates = await queryMultiIndices(
                        indices,
                        vector,
                        candidateK,
                        buildFilter({}),
                        "Step: DIVERSITY",
                        recentWeight,
                        currentSessionId,
                        ignoreIds,
                    );
                }
                break;
        }

        // === 原生聚合结果 (仅限 Status/Period/Special/Diversity) ===
        let addedInStep = 0;
        candidates.sort((a, b) => b.score - a.score);
        const limit =
            ["status", "important", "special", "period"].includes(step.type) &&
            step.labels
                ? step.count * step.labels.length
                : step.count;

        for (const res of candidates) {
            if (addedInStep >= limit) break;
            if (usedIds.has(res.item.id)) continue;
            finalResults.push(res);
            usedIds.add(res.item.id);
            addedInStep++;
            debugLogs.push({
                step: `Step ${i + 1}: ${step.type.toUpperCase()}`,
                library: res._source_collection,
                uniqueID: res.item.metadata.index,
                tags: (res.item.metadata.tags || []).join(", "),
                score: res._is_weighted
                    ? `${res.score.toFixed(4)} (⬆️+${recentWeight})`
                    : res.score.toFixed(4),
            });
        }
    }

    // 防御性调用：万一 base/important 是最后一步
    await executeRerankFlush();

    // =========================================================
    // 原生：时间序列最终排序
    // =========================================================
    finalResults.sort((a, b) => {
        const itemA = a.item.metadata;
        const itemB = b.item.metadata;

        const timeA = new Date(itemA.timestamp || 0).getTime();
        const timeB = new Date(itemB.timestamp || 0).getTime();
        if (timeA > 0 && timeB > 0 && timeA !== timeB) {
            return timeA - timeB;
        }

        const parseId = (str) => {
            const parts = (str || "0_0").split("_");
            return {
                batch: parseInt(parts[0] || 0),
                slice: parseInt(parts[1] || 0),
            };
        };

        const idA = parseId(itemA.index);
        const idB = parseId(itemB.index);

        if (idA.batch !== idB.batch) {
            return idA.batch - idB.batch;
        }
        return idA.slice - idB.slice;
    });

    finalResults["_debug_logs"] = debugLogs;
    finalResults["_echo_pool"] = echoCandidatePool;
    finalResults["_rerank_diag"] = rerankDiag;

    return finalResults;
}

async function init(router) {
    if (!fs.existsSync(VECTOR_ROOT)) {
        fs.mkdirSync(VECTOR_ROOT, { recursive: true });
    }
    console.log("[记恶 RAG] 向量存储根目录就绪:", VECTOR_ROOT);

    // 🩺 诊断落盘(2026-08):前端任何失败(守门拦截/API异常/思考引擎/图谱抽取)
    // 都 POST 到这里,逐行追加 JSONL 到磁盘 —— 维护者直接读文件排查,
    // 不再依赖用户转述控制台。超 4MB 轮转,保留 .1 .2 .3 三代(incident_store.js)。
    router.post("/incident", (req, res) => {
        try {
            const dir = path.dirname(INCIDENT_LOG);
            if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
            try {
                const rot = rotateIncidentLog(INCIDENT_LOG, fs);
                if (rot.reason === "error") console.warn("[记恶 诊断] 日志轮转失败:", rot.error);
            } catch (e) {
                /* 轮转失败不影响写入 */
            }
            const b = req.body || {};
            const rec = {
                ts: new Date().toISOString(),
                module: String(b.module || "unknown").slice(0, 40),
                reason: String(b.reason || "").slice(0, 500),
                chat: String(b.chat || "").slice(0, 120),
                msg_id: b.msg_id ?? null,
                channel: String(b.channel || "").slice(0, 20),
                model: String(b.model || "").slice(0, 60),
                raw: String(b.raw ?? "").slice(0, 12000),
                extra: b.extra ?? null,
            };
            fs.appendFileSync(INCIDENT_LOG, JSON.stringify(rec) + "\n", "utf8");
            res.json({ success: true });
        } catch (e) {
            console.error("[记恶 诊断] 写入失败:", e.message);
            res.status(500).json({ success: false, message: e.message });
        }
    });

    // 🩺 只读事故查询(2026-09):面板失败卡片的"查看原文"按聊天与楼号取最近几条原文。
    // 只读不写,不建目录;读当前日志与 .1 .2 .3,出口逐字段脱敏,条数上限 20(incident_store.js)。
    // 请求体 {chat, msgId(或 msg_id), modules, since, limit},各项都可省略
    router.post("/incident/query", (req, res) => {
        try {
            const b = req.body || {};
            const items = queryIncidents(readIncidentLines(INCIDENT_LOG, fs), {
                chat: b.chat,
                msgId: b.msgId ?? b.msg_id,
                modules: b.modules,
                since: b.since,
                limit: b.limit,
            });
            res.json({ success: true, items });
        } catch (e) {
            const message = maskSecrets(String(e?.message || e));
            console.error("[记恶 诊断] 查询失败:", message);
            res.status(500).json({ success: false, message });
        }
    });

    // 凭据冷却状态:只回传指纹/通道/类别/到期时间,不含 key 与主机
    const listCooldowns = () =>
        cooldownStore.list().map((c) => ({
            fp: c.fp,
            channel: c.channel,
            category: c.category,
            until: c.until,
        }));
    // 与本轮凭据相关的冷却记录(/query 与横幅刷新共用):只列当前嵌入凭据与已启用的重排凭据;
    // 冷却关闭时请求照常发出,残留记录不再列出
    const relevantCooldowns = (apiConfig, rerankConfig, prefs) => {
        if (!prefs.cooldown_enabled) return [];
        const fps = new Set();
        if (apiConfig?.key) fps.add(fingerprint(apiConfig.url, apiConfig.model, apiConfig.key));
        if (rerankConfig?.enabled && rerankConfig?.api?.key)
            fps.add(fingerprint(rerankConfig.api.url, rerankConfig.api.model, rerankConfig.api.key));
        return listCooldowns().filter((c) => fps.has(c.fp));
    };
    router.get("/cooldown", (req, res) => {
        res.json({ success: true, active: listCooldowns() });
    });
    router.post("/cooldown", (req, res) => {
        const prefs = resolveGuardPrefs(req.body?.guardConfig);
        // 旧前端不带凭据配置:沿用全部列出
        const hasCfg = !!(req.body && (req.body.apiConfig || req.body.rerankConfig));
        res.json({
            success: true,
            active: hasCfg
                ? relevantCooldowns(req.body.apiConfig, req.body.rerankConfig, prefs)
                : listCooldowns(),
            prefs: guardPrefs,
        });
    });
    router.post("/cooldown/clear", (req, res) => {
        const fp = req.body?.fp ? String(req.body.fp).slice(0, 32) : null;
        const cleared = cooldownStore.clear(fp);
        console.log(
            `[记恶 冷却] 🔓 手动解除冷却 ${fp ? `指纹 ${fp}` : "全部"} | 清除 ${cleared} 条`,
        );
        res.json({ success: true, cleared, active: listCooldowns() });
    });

    // 库身份标记(面板"模型·维度"徽章):已有身份文件直接读;没有的只读 index.json
    // 开头判断维度与空库,不加载整库,结果按文件 mtime 缓存
    router.post("/embed_meta", async (req, res) => {
        try {
            const ids = Array.isArray(req.body?.ids) ? req.body.ids.slice(0, 500) : [];
            const apiConfig = req.body?.apiConfig || {};
            const out = {};
            for (const rawId of ids) {
                const id = String(rawId ?? "");
                if (!id) continue;
                let safeName;
                let dir;
                try {
                    ({ safeName, dir } = libDirOf(id));
                } catch (nameErr) {
                    // 空名/纯点号名会指向向量根目录本身或其上级
                    out[id] = { exists: false };
                    continue;
                }
                if (!fs.existsSync(dir)) {
                    out[id] = { exists: false };
                    continue;
                }
                const loaded = activeIndexes.get(safeName) || null;
                let items = null;
                if (loaded) {
                    try {
                        items = (await loaded.listItems()).length;
                    } catch (e) {}
                }
                let meta = libMeta.get(safeName) || embedIdentity.readMeta(dir);
                let empty = items === 0;
                if (!meta) {
                    const indexFile = path.join(dir, "index.json");
                    let stat = null;
                    try {
                        stat = fs.statSync(indexFile);
                    } catch (e) {}
                    if (!stat) {
                        empty = true;
                    } else {
                        const sig = `${stat.mtimeMs}:${stat.size}`;
                        let peek = peekCache.get(safeName);
                        if (!peek || peek.sig !== sig) {
                            peek = { sig, ...embedIdentity.peekIndexFile(indexFile) };
                            peekCache.set(safeName, peek);
                        }
                        if (peek.complete && peek.empty) empty = true;
                        if (peek.complete && peek.dim) {
                            meta = { model: "unknown", dim: peek.dim, host: "", backfilled: true };
                        }
                    }
                }
                out[id] = {
                    exists: true,
                    model: meta?.model || null,
                    dim: meta?.dim || null,
                    dims: Array.isArray(meta?.dims) ? meta.dims : null,
                    host: meta?.host || "",
                    items,
                    backfilled: !!meta?.backfilled,
                    mixed: !!meta?.mixed,
                    mixed_model: !!meta?.mixed_model,
                    models: Array.isArray(meta?.models) ? meta.models : null,
                    has_probe: !!meta?.probe,
                    legacy: embedIdentity.isLegacyLibName(safeName),
                    empty: !!empty,
                };
            }
            res.json({
                success: true,
                libs: out,
                current: {
                    model: apiConfig.model || null,
                    dim: lookupKnownDim(apiConfig.url, apiConfig.model),
                },
            });
        } catch (e) {
            console.error(`[记恶 身份] embed_meta 读取失败: ${e.message}`);
            res.status(500).json({ success: false, message: e.message });
        }
    });

    // ✨ 新增：自动读取 SillyTavern 全局的 config.yaml 代理配置
    try {
        const configPath = path.join(__dirname, "../../config.yaml");
        if (fs.existsSync(configPath)) {
            const configData = yaml.load(fs.readFileSync(configPath, "utf8"));
            if (
                configData &&
                configData.requestProxy &&
                configData.requestProxy.enabled
            ) {
                stProxyConfig.enabled = true;
                stProxyConfig.url = configData.requestProxy.url;
                if (Array.isArray(configData.requestProxy.bypass)) {
                    stProxyConfig.bypass = configData.requestProxy.bypass;
                }
                console.log(
                    `[记恶 Proxy] 🛡️ 已继承 ST 全局代理配置: ${stProxyConfig.url}`,
                );
            } else {
                console.log(
                    `[记恶 Proxy] ⚡ ST 未开启代理，API 请求将使用本机直连网络`,
                );
            }
        }
    } catch (e) {
        console.warn(
            "[记恶 Proxy] ⚠️ 读取 ST config.yaml 失败，将默认使用直连:",
            e.message,
        );
    }

    // API: 存入
    router.post("/insert", async (req, res) => {
        // 1. 解构请求数据
        const {
            collectionId,
            text,
            tags,
            timestamp,
            apiConfig,
            index,
            batch_id,
            bm25Config,
        } = req.body;

        if (
            !text ||
            typeof text !== "string" ||
            text.trim().length === 0 ||
            text === "(条目已丢失)" // 🟢 拦截特定错误文本
        ) {
            console.warn(
                `[记恶 RAG] ⚠️ 拒绝写入无效文本 (Index: ${index}) Content: ${text}`,
            );
            return res.status(400).json({
                success: false,
                message: "Text content is invalid or missing.",
            });
        }

        // 🛡️ 安全处理 batch_id (这是修复的核心)
        // 如果前端传来的 batch_id 是 undefined 或 null，parseInt 会变成 NaN
        // 我们这里做一个判断：如果是 NaN，就强制设为 -1 或 0
        let safeBatchId = parseInt(batch_id);
        if (isNaN(safeBatchId)) {
            safeBatchId = -1;
        }

        let safeTimestamp = Number(timestamp);
        // 二次审查修(时间混轴):显式 0 = 前端"叙事时间未知,按最老处理"的
        // 有意约定(卷摘要/旧数据兜底),不许换成墙钟(Date.now 恒大于文件
        // 创建时间,会被时间线排序/衰减判成"最新")。
        if (timestamp === 0 || timestamp === "0") {
            safeTimestamp = 0;
        } else if (isNaN(safeTimestamp) || safeTimestamp <= 0) {
            // 如果传来的是 ISO 字符串，转为数字
            if (typeof timestamp === "string") {
                safeTimestamp = new Date(timestamp).getTime();
            }
            // 如果还是无效（比如 null/undefined），使用当前时间兜底
            if (isNaN(safeTimestamp) || safeTimestamp <= 0) {
                safeTimestamp = Date.now();
            }
        }

        const insertPrefs = resolveGuardPrefs(req.body?.guardConfig);
        let insertLib;
        try {
            insertLib = libDirOf(collectionId);
        } catch (nameErr) {
            return res.status(400).json({
                success: false,
                message: nameErr.message,
                category: "bad_name",
            });
        }
        try {
            await runInQueue(collectionId, async () => {
                const vector = await getEmbedding(text, apiConfig);
                const targetIndex = await getIndex(collectionId);

                // 身份守卫必须在步骤 0 之前:拒绝写入时不能先删掉旧切片
                const insertSafeName = insertLib.safeName;
                const itemCountBefore = (await targetIndex.listItems()).length;
                const writeVerdict = embedIdentity.judgeWrite(
                    libMeta.get(insertSafeName) || null,
                    vector.length,
                    { itemCount: itemCountBefore },
                );
                if (insertPrefs.embed_guard_enabled && writeVerdict.action === "reject") {
                    throw makeDimMismatchError(
                        insertSafeName,
                        libMeta.get(insertSafeName)?.dim,
                        vector.length,
                    );
                }
                // 只在空库首写时建身份:非空库的旧条目可能出自别的模型,不能冒用当前模型名
                const needIdentity = itemCountBefore === 0;

                // =========================================================
                // 🧹 步骤 0: 写入前自检，清理旧的同名 Index (防重复核心)
                // =========================================================
                if (index !== undefined && index !== null) {
                    const allItems = await targetIndex.listItems();

                    // 1. 找出旧的同名切片
                    const duplicates = allItems.filter(
                        (item) =>
                            item.metadata &&
                            String(item.metadata.index) === String(index),
                    );

                    if (duplicates.length > 0) {
                        console.log(
                            `[记恶 RAG] 🔄 更新检测: 发现 Index ${index} 的旧版本 ${duplicates.length} 个，正在覆盖...`,
                        );

                        // 2. 构建删除计划
                        const safeName = String(collectionId).replace(
                            /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
                            "_",
                        );
                        const collectionPath = insertLib.dir || path.join(VECTOR_ROOT, safeName);

                        const deletionPlan = duplicates.map((item) => ({
                            id: item.id,
                            filePath: item.metadataFile
                                ? path.join(collectionPath, item.metadataFile)
                                : null,
                        }));

                        // 3. 执行物理 + 逻辑删除
                        const idsToDeleteFromBm25 = [];
                        for (const plan of deletionPlan) {
                            try {
                                await targetIndex.deleteItem(plan.id); // 删向量索引
                                idsToDeleteFromBm25.push(plan.id); // 🟢 记录旧 ID

                                if (
                                    plan.filePath &&
                                    fs.existsSync(plan.filePath)
                                ) {
                                    fs.unlinkSync(plan.filePath); // 删文件
                                }
                            } catch (e) {
                                console.warn(
                                    `[记恶] 覆盖清理旧文件失败: ${e.message}`,
                                );
                            }
                        }

                        // 🟢 新增：把旧数据的幽灵从 BM25 引擎中彻底抹除
                        if (
                            idsToDeleteFromBm25.length > 0 &&
                            bm25Config &&
                            bm25Config.enabled
                        ) {
                            try {
                                await bm25Engine.deleteDocuments(
                                    collectionId,
                                    idsToDeleteFromBm25,
                                );
                            } catch (bm25DelErr) {
                                console.error(
                                    `[记恶 BM25] 清理旧幽灵数据失败:`,
                                    bm25DelErr,
                                );
                            }
                        }
                    }

                }

                // =========================================================
                // 📝 步骤 1: 插入新版本
                // =========================================================
                const newItem = await targetIndex.insertItem({
                    vector: vector,
                    metadata: {
                        text,
                        tags,
                        timestamp: safeTimestamp,
                        index,
                        batch_id: safeBatchId,
                    },
                });

                console.log(
                    `[记恶 RAG] ✅ 写入成功 | Batch: ${safeBatchId} | Index: ${index}`,
                );

                // audit 修(#10)/二次审查修(m11):抹掉可能残留的 slice_ 兜底幽灵
                // (上次向量化失败时 BM25 落的)。放在新向量写入【成功之后】——
                // 若放步骤 0,insertItem 抛错时幽灵已删而新文档未写,该切片在
                // BM25 里静默消失。不 gate bm25Config.enabled:幽灵是历史残留,
                // 与本次写入配置无关,删不存在的 id 是 no-op。
                if (index !== undefined && index !== null) {
                    try {
                        await bm25Engine.deleteDocuments(collectionId, [
                            `slice_${index}`,
                        ]);
                    } catch (ghostErr) {
                        console.warn(
                            `[记恶 BM25] slice_ 幽灵清理失败(不阻塞): ${ghostErr.message}`,
                        );
                    }
                }

                if (bm25Config && bm25Config.enabled) {
                    try {
                        const dict = bm25Config.dictionary || [];

                        await bm25Engine.upsertDocument(
                            collectionId,
                            {
                                id: newItem.id, // 使用和向量库相同的 ID，方便以后对照
                                text,
                                tags,
                                timestamp: safeTimestamp,
                                index,
                                batch_id: safeBatchId,
                            },
                            dict,
                            "chat",
                        );
                    } catch (bm25Err) {
                        console.error(`[记恶 BM25] ❌ 同步写入失败:`, bm25Err);
                        // 注意：BM25 写入失败不应该阻塞响应，仅打印日志
                    }
                }

                let identityWarning = null;
                if (needIdentity) {
                    try {
                        const created = await createLibIdentity(
                            insertSafeName,
                            vector.length,
                            apiConfig,
                        );
                        identityWarning = created.warning;
                    } catch (idErr) {
                        identityWarning = `身份文件写入失败: ${idErr.message}`;
                    }
                    if (identityWarning)
                        console.warn(`[记恶 身份] ${insertSafeName}: ${identityWarning}`);
                } else if (writeVerdict.action === "reject") {
                    // 守卫关闭时放行了维度不符的写入:身份如实标出混维并记下库内全部维度;
                    // 重新开启守卫后该库告警不跳过,查询只用同维度条目,写入接受库内已有的维度
                    const oldMeta = libMeta.get(insertSafeName);
                    const { error } = writeLibMetaSafe(
                        insertSafeName,
                        embedIdentity.markMixedDims(oldMeta, vector.length),
                    );
                    identityWarning = `库维度 ${oldMeta?.dim ?? "?"} 与本次向量 ${vector.length} 不符,身份守卫已关闭故照常写入,库内已混维,建议完整重建${error ? `(身份文件写入失败: ${error})` : ""}`;
                    console.warn(`[记恶 身份] ${insertSafeName}: ${identityWarning}`);
                }
                // 同维度但模型名陌生:用探针核对,照常写入,只更新身份记录
                let identityInfo = null;
                if (!needIdentity && writeVerdict.action !== "reject") {
                    try {
                        const checked = await checkWriteModel(insertSafeName, apiConfig);
                        if (checked) {
                            identityInfo = checked.identity;
                            if (checked.warning) {
                                identityWarning = identityWarning
                                    ? `${identityWarning};${checked.warning}`
                                    : checked.warning;
                                console.warn(`[记恶 身份] ${insertSafeName}: ${checked.warning}`);
                            }
                        }
                    } catch (modelErr) {
                        console.warn(
                            `[记恶 身份] ${insertSafeName} 模型核对失败(不影响写入): ${modelErr.message}`,
                        );
                    }
                }

                res.json({
                    success: true,
                    vectorId: newItem.id,
                    ...(identityWarning ? { warning: identityWarning } : {}),
                    ...(identityInfo ? { identity: identityInfo } : {}),
                });
            });
        } catch (err) {
            console.error(
                `[记恶 RAG Insert Error] [${err.category || "unknown"}] ${err.message}`,
            );
            // 防止 headers 已经发送的情况
            if (!res.headersSent) {
                // 修改：改为返回 JSON 对象，不要直接传 err.message
                res.status(
                    err.category === "dim_mismatch" ? 409 : isBadName(err) ? 400 : 500,
                ).json({
                    success: false,
                    message: err.message || "未知后端错误",
                    category: err.category || null,
                    until: err.until || null,
                    // 服务商侧的 HTTP 状态码与错误码(嵌入请求失败时才有)
                    status: err.isRetrievalError ? err.status ?? null : null,
                    code: err.isRetrievalError ? err.code ?? null : null,
                    ...(err.category === "dim_mismatch"
                        ? { lib_dim: err.lib_dim ?? null, vec_dim: err.vec_dim ?? null }
                        : {}),
                });
            }
        }
    });

    router.post("/test_connection", async (req, res) => {
        const { apiConfig } = req.body;

        if (!apiConfig || !apiConfig.key) {
            return res.status(400).send("缺少 API 配置或 Key");
        }

        try {
            console.log(
                `[记恶 RAG] 🧪 正在测试连接: ${apiConfig.model} @ ${apiConfig.url}`,
            );

            // 测试连接绕过冷却;成功即解除该凭据的冷却(换 key 或充值后不用干等)
            const vector = await getEmbedding("Test Connection", apiConfig, {
                ignoreCooldown: true,
            });

            if (vector && vector.length > 0) {
                const cleared =
                    cooldownStore.clear(
                        fingerprint(apiConfig.url, apiConfig.model, apiConfig.key),
                    ) > 0;
                if (cleared) console.log(`[记恶 冷却] 🔓 测试连接成功,已解除嵌入冷却`);
                res.json({
                    success: true,
                    message: `连接成功！向量维度: ${vector.length}${cleared ? "(已解除检索冷却)" : ""}`,
                    dimension: vector.length,
                    cleared,
                });
            } else {
                throw new Error("API 返回了空向量");
            }
        } catch (err) {
            console.error(`[记恶 RAG] 测试失败: ${err.message}`);
            // 将错误信息返回给前端
            res.status(500).send(err.message);
        }
    });

    router.post("/import_knowledge", async (req, res) => {
        // 🌟 1. 接收 vectorConfig
        const {
            fileName,
            fileContent,
            settings,
            apiConfig,
            bm25Config,
            vectorConfig,
        } = req.body;

        if (!fileName || !fileContent)
            return res.status(400).send("Missing file data");

        // 🌟 2. 判断是否写入向量库
        const writeVector = vectorConfig ? vectorConfig.enabled : true;

        const safeName = String(fileName)
            .replace(/\.[^/.]+$/, "")
            .replace(/[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g, "_");
        const collectionId = `kb_${safeName}`;

        console.log(
            `[记恶 KB] 📚 处理知识库: ${collectionId} | Vector: ${writeVector} | BM25: ${bm25Config?.enabled}`,
        );

        resolveGuardPrefs(req.body?.guardConfig);
        const kbStats = {
            chunks: 0,
            success: 0,
            failed: 0,
            category: null,
            until: null,
            warning: null,
        };
        try {
            await runInQueue(collectionId, async () => {
                let cleanIndex = null;
                let identityWritten = false;
                // 鉴权/余额/冷却类失败后续每块都会同样失败,停止向量化,BM25 照常构建
                let vectorHalted = false;

                // 🌟 3. 如果开启了向量，才去清空旧库并准备实例
                if (writeVector) {
                    const targetIndex = await getIndex(collectionId, true);
                    const stats = await targetIndex.listItems();
                    if (stats.length > 0) {
                        console.log(`[记恶 KB] 发现旧向量数据，正在重建库...`);
                        // 删除前确认目标在向量根目录之内且不是根目录本身
                        const folderPath = resolveWithin(VECTOR_ROOT, toSafeLibName(collectionId));
                        if (fs.existsSync(folderPath)) {
                            fs.rmSync(folderPath, {
                                recursive: true,
                                force: true,
                            });
                            activeIndexes.delete(collectionId);
                            forgetLib(toSafeName(collectionId));
                        }
                    }
                    cleanIndex = await getIndex(collectionId, true);
                }

                // 4. 切片
                const chunks = chunkText(fileContent, {
                    delimiter: settings.delimiter,
                    chunkSize: settings.chunk_size,
                });

                console.log(
                    `[记恶 KB] 切片完成，共 ${chunks.length} 个片段。开始处理...`,
                );
                kbStats.chunks = chunks.length;
                const bm25Chunks = [];

                // 5. 循环处理切片
                for (let i = 0; i < chunks.length; i++) {
                    const chunkText = chunks[i];

                    // 🌟 默认生成一个随机 ID (如果不开向量库，BM25 依然需要 ID 才能运作)
                    let documentId = `chunk_${i}_${Date.now()}`;

                    // 🌟 如果开启了向量化，调用模型 API
                    if (writeVector && vectorHalted) {
                        kbStats.failed++;
                    } else if (writeVector) {
                        try {
                            const vector = await getEmbedding(
                                chunkText,
                                apiConfig,
                            );
                            const insertedItem = await cleanIndex.insertItem({
                                vector: vector,
                                metadata: {
                                    text: chunkText,
                                    doc_name: fileName,
                                    source_type: "knowledge",
                                    chunk_index: i,
                                    timestamp: Date.now(),
                                },
                            });
                            // 替换为真实的向量库 UUID
                            documentId = insertedItem.id;
                            kbStats.success++;

                            // 库刚清空重建,首条成功即写新身份
                            if (!identityWritten) {
                                identityWritten = true;
                                try {
                                    const created = await createLibIdentity(
                                        toSafeName(collectionId),
                                        vector.length,
                                        apiConfig,
                                    );
                                    kbStats.warning = created.warning;
                                } catch (idErr) {
                                    kbStats.warning = `身份文件写入失败: ${idErr.message}`;
                                }
                            }

                            if ((i + 1) % 10 === 0)
                                console.log(
                                    `[记恶 KB] 向量化进度: ${i + 1}/${chunks.length}`,
                                );
                        } catch (err) {
                            kbStats.failed++;
                            kbStats.category = err.category || kbStats.category;
                            if (err.until) kbStats.until = err.until;
                            console.error(
                                `[记恶 KB] 片段 ${i} 向量化失败 [${err.category || "unknown"}]:`,
                                err.message,
                            );
                            if (
                                err.category === "cooldown" ||
                                COOLDOWN_CATEGORIES.has(err.category)
                            ) {
                                vectorHalted = true;
                                console.warn(
                                    `[记恶 KB] ⏸️ 嵌入凭据不可用(${err.category}),剩余片段停止向量化,BM25 照常构建`,
                                );
                            }
                        }
                    }

                    // 无论是否生成了向量，都把文本和确定的 ID 存起来给 BM25 备用
                    bm25Chunks.push({
                        id: documentId,
                        text: chunkText,
                        chunk_index: i,
                        doc_name: fileName,
                        timestamp: Date.now(),
                    });
                }

                // 6. 如果开启了 BM25，执行 BM25 构建
                if (bm25Config && bm25Config.enabled && bm25Chunks.length > 0) {
                    try {
                        const dict = bm25Config.dictionary || [];
                        // 覆盖原有的 BM25 库
                        await bm25Engine.deleteIndex(collectionId);
                        await bm25Engine.buildIndex(
                            collectionId,
                            bm25Chunks,
                            dict,
                            "kb",
                        );
                        console.log(`[记恶 KB] BM25 索引构建完成！`);
                    } catch (bm25Err) {
                        console.error(
                            `[记恶 KB BM25] ❌ 构建索引失败:`,
                            bm25Err,
                        );
                    }
                }
            });

            res.json({
                success: true,
                collectionId: collectionId,
                count: writeVector ? kbStats.success : kbStats.chunks,
                chunks: kbStats.chunks,
                failed: kbStats.failed,
                category: kbStats.category,
                until: kbStats.until,
                ...(kbStats.warning ? { warning: kbStats.warning } : {}),
            });
        } catch (err) {
            console.error("[记恶 KB Error]", err);
            res.status(500).send(err.message);
        }
    });

    router.get("/list", async (req, res) => {
        try {
            if (!fs.existsSync(VECTOR_ROOT)) {
                return res.json([]);
            }
            // 读取 vectors 文件夹下的所有文件夹名称
            const files = fs.readdirSync(VECTOR_ROOT, { withFileTypes: true });
            const dirs = files
                .filter((dirent) => dirent.isDirectory())
                .map((dirent) => dirent.name);
            res.json(dirs);
        } catch (err) {
            res.status(500).send(err.message);
        }
    });

    // ============================================================
    // 🆕 记忆快照端点(2026-06):自动版本链,出问题可回滚到任意时点
    // ============================================================
    router.post("/snapshot", async (req, res) => {
        try {
            const { chatId, payload, label } = req.body;
            if (!chatId || !payload)
                return res.status(400).json({ error: "chatId + payload required" });
            const dir = path.join(SNAPSHOT_ROOT, safeSnapName(chatId));
            fs.mkdirSync(dir, { recursive: true });
            const ts = new Date().toISOString().replace(/[:.]/g, "-");
            const lab = label ? "_" + safeSnapName(label) : "";
            const fname = `${ts}${lab}.json`;
            fs.writeFileSync(
                path.join(dir, fname),
                JSON.stringify({ chatId, ts, label: label || "", payload }),
                "utf-8",
            );
            // 滚动删旧(按文件名时间序,文件名前缀是 ISO 时间戳天然有序)
            const files = fs
                .readdirSync(dir)
                .filter((f) => f.endsWith(".json"))
                .sort();
            while (files.length > SNAPSHOT_KEEP) {
                const old = files.shift();
                try { fs.unlinkSync(path.join(dir, old)); } catch {}
            }
            res.json({ ok: true, file: fname, total: files.length });
        } catch (e) {
            res.status(500).json({ error: e.message });
        }
    });

    router.get("/snapshot/list", async (req, res) => {
        try {
            const dir = path.join(SNAPSHOT_ROOT, safeSnapName(req.query.chatId));
            if (!fs.existsSync(dir)) return res.json([]);
            const files = fs
                .readdirSync(dir)
                .filter((f) => f.endsWith(".json"))
                .sort()
                .reverse();
            res.json(
                files.map((f) => ({
                    file: f,
                    size: fs.statSync(path.join(dir, f)).size,
                    mtime: fs.statSync(path.join(dir, f)).mtimeMs,
                })),
            );
        } catch (e) {
            res.status(500).json({ error: e.message });
        }
    });

    router.get("/snapshot/get", async (req, res) => {
        try {
            const dir = path.join(SNAPSHOT_ROOT, safeSnapName(req.query.chatId));
            // 防路径穿越:只取文件名,剥任何分隔符/点序列
            const file = String(req.query.file || "")
                .replace(/\.\.+/g, "")
                .replace(/[\/\\]/g, "");
            const p = path.join(dir, file);
            if (!file || !fs.existsSync(p))
                return res.status(404).json({ error: "not found" });
            res.json(JSON.parse(fs.readFileSync(p, "utf-8")));
        } catch (e) {
            res.status(500).json({ error: e.message });
        }
    });

    router.get("/bm25/list", async (req, res) => {
        try {
            const bm25Root = path.join(__dirname, "data", "bm25_indexes");
            if (!fs.existsSync(bm25Root)) {
                return res.json([]); // 如果目录不存在，返回空列表
            }
            // 读取目录下的所有文件
            const files = fs.readdirSync(bm25Root, { withFileTypes: true });
            const libs = files
                .filter(
                    (dirent) =>
                        dirent.isFile() && dirent.name.endsWith(".json"),
                )
                .map((dirent) => dirent.name.replace(".json", "")); // 去掉后缀，只留库名

            res.json(libs);
        } catch (err) {
            console.error(`[记恶 BM25] 读取库列表失败: ${err.message}`);
            res.status(500).send(err.message);
        }
    });

    // ==========================================
    // 🟢 新增：导出单个 BM25 库文件
    // ==========================================
    router.post("/bm25/export_single", async (req, res) => {
        const { libName } = req.body;
        try {
            let filePath;
            try {
                ({ file: filePath } = bm25FileOf(libName));
            } catch (nameErr) {
                return res.status(400).json({ success: false, message: nameErr.message });
            }

            if (!fs.existsSync(filePath)) {
                return res
                    .status(404)
                    .json({ success: false, message: "未找到该库的实体文件" });
            }

            const data = await fs.promises.readFile(filePath, "utf-8");
            res.json({ success: true, data: JSON.parse(data) });
        } catch (e) {
            console.error(`[记恶 BM25] 导出库失败: ${e.message}`);
            res.status(500).json({ success: false, message: e.message });
        }
    });

    // ==========================================
    // 🟢 新增：导入单个 BM25 库文件
    // ==========================================
    router.post("/bm25/import_single", async (req, res) => {
        const { libName, data } = req.body;
        try {
            let safeName;
            let filePath;
            try {
                ({ safeName, file: filePath } = bm25FileOf(libName));
            } catch (nameErr) {
                return res.status(400).json({ success: false, message: nameErr.message });
            }
            const bm25Root = BM25_DIR;

            if (!fs.existsSync(bm25Root)) {
                fs.mkdirSync(bm25Root, { recursive: true });
            }

            fs.writeFileSync(filePath, JSON.stringify(data));

            console.log(`[记恶 BM25] 📥 成功导入库: ${safeName}`);
            res.json({ success: true });
        } catch (e) {
            console.error(`[记恶 BM25] 导入库失败: ${e.message}`);
            res.status(500).json({ success: false, message: e.message });
        }
    });

    // ==========================================
    // 🟢 新增：物理删除单个 BM25 库
    // ==========================================
    router.post("/bm25/delete_single", async (req, res) => {
        const { libName } = req.body;
        try {
            const safeName = String(libName ?? "").replace(
                /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
                "_",
            );
            // 空名/纯点号名一律拒绝
            if (!safeName || /^\.+$/.test(safeName))
                return res
                    .status(400)
                    .json({ success: false, message: badLibNameError(libName).message });
            // 直接调用你写好的 bm25Engine 物理删除引擎
            await bm25Engine.deleteIndex(safeName);
            res.json({ success: true });
        } catch (e) {
            console.error(`[记恶 BM25] 删除库失败: ${e.message}`);
            res.status(500).json({ success: false, message: e.message });
        }
    });

    // ==========================================
    // 🟢 新增：从 BM25 逆向重构向量库
    // ==========================================
    router.post("/rebuild_vector_from_bm25", async (req, res) => {
        const { collectionId, apiConfig } = req.body;
        if (!collectionId) return res.status(400).send("Missing collectionId");
        if (!apiConfig || !apiConfig.key)
            return res.status(400).send("Missing API Config");

        const safeName = String(collectionId).replace(
            /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
            "_",
        );
        console.log(`[记恶 RAG] 🚀 尝试从 BM25 逆向重构向量库: ${safeName}`);
        // 本路由会删除并重建向量库目录:库名与两个路径都要先过校验
        let rebuildDir;
        let bm25Path;
        try {
            ({ dir: rebuildDir } = libDirOf(collectionId));
            ({ file: bm25Path } = bm25FileOf(collectionId));
        } catch (nameErr) {
            return res
                .status(400)
                .json({ success: false, message: nameErr.message, category: "bad_name" });
        }

        resolveGuardPrefs(req.body?.guardConfig);
        try {
            await runInQueue(safeName, async () => {
                // 1. 读取底层的 BM25 库文件
                if (!fs.existsSync(bm25Path)) {
                    throw new Error("BM25 库文件不存在，无法提取原文");
                }

                // MiniSearch 导出的 JSON 中，storedFields 保存了完整的原始信息
                const indexData = JSON.parse(
                    await fs.promises.readFile(bm25Path, "utf-8"),
                );
                const allDocs = Object.values(indexData.storedFields || {});

                if (allDocs.length === 0) {
                    throw new Error("BM25 库中未检测到存储的文本内容");
                }

                // 2. 初始化目标向量库 (如果旧库有残留碎片，先安全清空)
                const targetIndex = await getIndex(safeName, true);
                const existingStats = await targetIndex.listItems();
                if (existingStats.length > 0) {
                    const folderPath = rebuildDir;
                    if (fs.existsSync(folderPath)) {
                        fs.rmSync(folderPath, { recursive: true, force: true });
                        activeIndexes.delete(safeName);
                        forgetLib(safeName);
                    }
                }

                // 获取彻底纯净的向量库实例
                const cleanIndex = await getIndex(safeName, true);

                let successCount = 0;
                let failCount = 0;
                let identityWritten = false;
                let identityWarning = null;
                let lastCategory = null;

                // 3. 循环遍历提取的文本，请求 API 生成向量
                for (const doc of allDocs) {
                    if (!doc.text) continue;
                    try {
                        const vector = await getEmbedding(doc.text, apiConfig);
                        if (!identityWritten) {
                            identityWritten = true;
                            try {
                                identityWarning = (
                                    await createLibIdentity(safeName, vector.length, apiConfig)
                                ).warning;
                            } catch (idErr) {
                                identityWarning = `身份文件写入失败: ${idErr.message}`;
                            }
                        }

                        // 插入向量库，完美继承当初在 BM25 记录的所有切片特征
                        await cleanIndex.insertItem({
                            vector: vector,
                            metadata: {
                                text: doc.text,
                                doc_name: doc.doc_name || "recovered_from_bm25",
                                source_type: "knowledge",
                                chunk_index: doc.chunk_index || 0,
                                timestamp: doc.timestamp || Date.now(),
                                tags: doc.tags || [],
                                index: doc.index,
                                batch_id: doc.batch_id,
                            },
                        });

                        successCount++;
                        // 终端每10条打印一次进度
                        if (successCount % 10 === 0) {
                            console.log(
                                `[记恶 RAG] 逆向向量化进度: ${successCount}/${allDocs.length}`,
                            );
                        }
                    } catch (err) {
                        console.error(
                            `[记恶 RAG] 逆向向量化失败 (${doc.id}) [${err.category || "unknown"}]: ${err.message}`,
                        );
                        failCount++;
                        lastCategory = err.category || lastCategory;
                        if (
                            err.category === "cooldown" ||
                            COOLDOWN_CATEGORIES.has(err.category)
                        ) {
                            const err2 = new Error(
                                `嵌入凭据不可用(${err.category}),已停止逆向重构: ${err.message}`,
                            );
                            err2.category = err.category;
                            err2.until = err.until || null;
                            throw err2;
                        }
                    }
                }

                console.log(
                    `[记恶 RAG] ✅ 逆向重构向量库完成. 成功: ${successCount}, 失败: ${failCount}`,
                );
                res.json({
                    success: true,
                    count: successCount,
                    failed: failCount,
                    category: lastCategory,
                    ...(identityWarning ? { warning: identityWarning } : {}),
                });
            });
        } catch (err) {
            console.error(`[记恶 RAG] 逆向重构失败: ${err.message}`);
            if (!res.headersSent)
                res.status(500).json({
                    success: false,
                    message: err.message,
                    category: err.category || null,
                    until: err.until || null,
                });
        }
    });

    // ==========================================
    // 🟢 新增/修改：全量重建单个 BM25 库 (支持无向量库兜底)
    // ==========================================
    router.post("/bm25/rebuild_collection", async (req, res) => {
        const { collectionId, bm25Config } = req.body;
        if (!collectionId)
            return res
                .status(400)
                .json({ success: false, message: "Missing collectionId" });

        const safeName = String(collectionId).replace(
            /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
            "_",
        );
        console.log(`[记恶 BM25] 🚀 开始全量重建库: ${safeName}`);
        if (!safeName || /^\.+$/.test(safeName))
            return res
                .status(400)
                .json({ success: false, message: badLibNameError(collectionId).message });

        try {
            await runInQueue(safeName, async () => {
                const bm25Chunks = [];
                let hasVectorSource = false;

                // 1. 优先尝试获取向量库的数据作为原文来源
                try {
                    const targetIndex = await getIndex(safeName, false);
                    if (targetIndex) {
                        hasVectorSource = true;
                        const items = await targetIndex.listItems();
                        const folderPath = path.join(VECTOR_ROOT, safeName);

                        for (const item of items) {
                            try {
                                const fileName =
                                    item.metadataFile || `${item.id}.json`;
                                const filePath = path.join(
                                    folderPath,
                                    fileName,
                                );
                                if (!fs.existsSync(filePath)) continue;

                                const fileContent = await fs.promises.readFile(
                                    filePath,
                                    "utf-8",
                                );
                                const fullData = JSON.parse(fileContent);
                                const meta = fullData.metadata || fullData;

                                if (!meta.text) continue;

                                bm25Chunks.push({
                                    id: item.id,
                                    text: meta.text,
                                    tags: meta.tags || [],
                                    timestamp: meta.timestamp || Date.now(),
                                    index: meta.index,
                                    batch_id: meta.batch_id,
                                    chunk_index: meta.chunk_index,
                                    doc_name: meta.doc_name,
                                });
                            } catch (readErr) {
                                console.warn(
                                    `[记恶 BM25] 读取向量库条目 ${item.id} 失败，跳过`,
                                );
                            }
                        }
                    }
                } catch (e) {
                    // 忽略报错，交给下方的兜底逻辑处理
                }

                // 2. 旧关键词库里、向量库没有的条目也带上(没向量化成功的条目不能在重建时丢掉,2026-11-28)。
                //    同一段按 id、楼段编号 index、文档名#块号 任一相同认作已有
                const bm25Path = path.join(
                    __dirname,
                    "data",
                    "bm25_indexes",
                    `${safeName}.json`,
                );
                const oldExists = fs.existsSync(bm25Path);
                if (!hasVectorSource && !oldExists) {
                    throw new Error(
                        "找不到对应的向量库提供原文，旧的关键词库也不存在。",
                    );
                }
                let keptFromOld = 0;
                if (oldExists) {
                    const seenIds = new Set(bm25Chunks.map((c) => String(c.id)));
                    const seenIdx = new Set(
                        bm25Chunks
                            .filter((c) => c.index !== undefined && c.index !== null)
                            .map((c) => String(c.index)),
                    );
                    const seenChunk = new Set(
                        bm25Chunks
                            .filter((c) => c.doc_name && c.chunk_index !== undefined)
                            .map((c) => `${c.doc_name}#${c.chunk_index}`),
                    );
                    const indexData = JSON.parse(
                        await fs.promises.readFile(bm25Path, "utf-8"),
                    );
                    for (const doc of Object.values(indexData.storedFields || {})) {
                        if (!doc || !doc.text) continue;
                        if (seenIds.has(String(doc.id))) continue;
                        if (doc.index !== undefined && doc.index !== null && seenIdx.has(String(doc.index))) continue;
                        if (doc.doc_name && doc.chunk_index !== undefined && seenChunk.has(`${doc.doc_name}#${doc.chunk_index}`)) continue;
                        bm25Chunks.push({
                            id: doc.id,
                            text: doc.text,
                            tags: doc.tags || [],
                            timestamp: doc.timestamp || Date.now(),
                            index: doc.index,
                            batch_id: doc.batch_id,
                            chunk_index: doc.chunk_index,
                            doc_name: doc.doc_name,
                        });
                        keptFromOld++;
                    }
                    if (keptFromOld > 0) {
                        console.log(
                            `[记恶 BM25] 旧关键词库里有 ${keptFromOld} 条不在向量库,重建时保留`,
                        );
                    }
                }

                // 3. 直接覆盖写新库(buildIndex 整份重写文件,不会重复);不先删——建库失败时旧库还在。
                //    一条都没有时才删库
                if (bm25Chunks.length > 0) {
                    const dict = bm25Config?.dictionary || [];
                    await bm25Engine.buildIndex(
                        safeName,
                        bm25Chunks,
                        dict,
                        "chat",
                    );
                } else {
                    await bm25Engine.deleteIndex(safeName);
                }

                console.log(
                    `[记恶 BM25] ✅ 库 ${safeName} 重建完毕，共写入 ${bm25Chunks.length} 条数据`,
                );
                res.json({ success: true, count: bm25Chunks.length, keptFromOld });
            });
        } catch (err) {
            console.error(`[记恶 BM25] 重建失败: ${err.message}`);
            res.status(500).json({ success: false, message: err.message });
        }
    });

    // ==========================================
    // 🟢 新增：单切片 BM25 增量重构接口
    // ==========================================
    router.post("/bm25/rebuild_slice", async (req, res) => {
        const {
            collectionId,
            index,
            text,
            tags,
            timestamp,
            batch_id,
            bm25Config,
        } = req.body;

        if (!collectionId || index === undefined || !text) {
            return res
                .status(400)
                .json({ success: false, message: "Missing required fields" });
        }

        try {
            const safeName = String(collectionId).replace(
                /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
                "_",
            );

            if (!safeName || /^\.+$/.test(safeName))
                return res
                    .status(400)
                    .json({ success: false, message: badLibNameError(collectionId).message });
            // 尝试去向量库中找原有的 document ID (防止和向量库ID脱节)，如果没有向量库，就兜底使用 index 作为 ID
            let documentId = `slice_${index}`;
            try {
                const targetIndex = await getIndex(safeName, false);
                if (targetIndex) {
                    const allItems = await targetIndex.listItems();
                    const target = allItems.find(
                        (item) =>
                            item.metadata &&
                            String(item.metadata.index) === String(index),
                    );
                    if (target) documentId = target.id;
                }
            } catch (e) {
                // 忽略：向量库可能还没创建，BM25 允许独立运行
            }

            const dict = bm25Config.dictionary || [];

            // 呼叫底层的 BM25 引擎进行写入
            await bm25Engine.upsertDocument(
                safeName,
                { id: documentId, text, tags, timestamp, index, batch_id },
                dict,
                "chat",
            );

            res.json({ success: true });
        } catch (err) {
            console.error(`[记恶 BM25] 切片重构失败: ${err.message}`);
            res.status(500).json({ success: false, message: err.message });
        }
    });

    // 🚀 新增：BM25 批量增量重构接口
    router.post("/bm25/rebuild_slice_batch", async (req, res) => {
        try {
            const { collectionId, slices, bm25Config } = req.body;

            if (!slices || !Array.isArray(slices) || slices.length === 0) {
                return res.json({ success: false, message: "切片数组为空" });
            }
            try {
                toSafeLibName(collectionId);
            } catch (nameErr) {
                return res.status(400).json({ success: false, message: nameErr.message });
            }

            const addedCount = await bm25Engine.buildIndexBatch(
                collectionId,
                slices,
                bm25Config,
            );

            res.json({ success: true, count: addedCount });
        } catch (e) {
            console.error("[记恶 BM25] 批量重构路由异常:", e);
            res.json({ success: false, message: e.message });
        }
    });

    // 按词典差异扫描所有关联库，只重构命中本次变化的切片。
    router.post("/bm25/rebuild_dictionary_affected", async (req, res) => {
        const {
            collectionIds,
            oldDictionary = [],
            newDictionary = [],
        } = req.body;

        if (!Array.isArray(collectionIds) || collectionIds.length === 0) {
            return res.status(400).json({
                success: false,
                message: "collectionIds must be a non-empty array",
            });
        }

        const affectedTerms = getDictionaryAffectedTerms(
            oldDictionary,
            newDictionary,
        );
        const uniqueCollectionIds = [
            ...new Set(
                collectionIds
                    .filter((id) => id !== undefined && id !== null)
                    .map((id) => String(id).trim())
                    .filter(Boolean),
            ),
        ];

        if (affectedTerms.length === 0) {
            return res.json({
                success: true,
                affectedTerms: [],
                scanned: 0,
                matched: 0,
                rebuilt: 0,
                results: [],
            });
        }

        const results = [];
        for (const collectionId of uniqueCollectionIds) {
            const safeName = String(collectionId).replace(
                /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
                "_",
            );
            try {
                if (!safeName || /^\.+$/.test(safeName)) throw badLibNameError(collectionId);
                const result = await runInQueue(safeName, () =>
                    bm25Engine.rebuildAffectedDocuments(
                        safeName,
                        affectedTerms,
                        newDictionary,
                    ),
                );
                results.push({
                    success: true,
                    requestedCollectionId: collectionId,
                    ...result,
                });
            } catch (error) {
                results.push({
                    success: false,
                    requestedCollectionId: collectionId,
                    collectionId: safeName,
                    error: error.message,
                });
            }
        }

        const successfulResults = results.filter(
            (result) => result.success === true,
        );
        res.json({
            success: results.every((result) => result.success === true),
            affectedTerms,
            scanned: successfulResults.reduce(
                (sum, result) => sum + (result.scanned || 0),
                0,
            ),
            matched: successfulResults.reduce(
                (sum, result) => sum + (result.matched || 0),
                0,
            ),
            rebuilt: successfulResults.reduce(
                (sum, result) => sum + (result.rebuilt || 0),
                0,
            ),
            results,
        });
    });

    router.post("/view_collection", async (req, res) => {
        const { collectionId } = req.body;
        if (!collectionId) return res.status(400).send("Missing collectionId");

        try {
            // 准备路径工具
            const safeName = String(collectionId).replace(
                /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
                "_",
            );
            if (!safeName || /^\.+$/.test(safeName))
                return res.status(400).send(badLibNameError(collectionId).message);
            const collectionPath = resolveWithin(VECTOR_ROOT, safeName);

            let validItems = [];

            // 1. 尝试获取向量索引实例
            const targetIndex = await getIndex(collectionId, false);

            if (targetIndex) {
                const indexItems = await targetIndex.listItems();
                const formattedItems = await Promise.all(
                    indexItems.map(async (entry) => {
                        try {
                            const fileName =
                                entry.metadataFile || `${entry.id}.json`;
                            const filePath = path.join(
                                collectionPath,
                                fileName,
                            );

                            if (!fs.existsSync(filePath)) return null;

                            const fileContent = await fs.promises.readFile(
                                filePath,
                                "utf-8",
                            );
                            const fullData = JSON.parse(fileContent);
                            const meta = fullData.metadata || fullData;

                            return {
                                id: entry.id,
                                text: meta.text || "",
                                metadata: {
                                    chunk_index: meta.chunk_index,
                                    doc_name: meta.doc_name,
                                    timestamp: meta.timestamp,
                                },
                            };
                        } catch (e) {
                            return null;
                        }
                    }),
                );
                validItems = formattedItems.filter((i) => i !== null);
            }

            // 2. 🟢 核心修复：如果向量库不存在（或被清空），尝试兜底读取同名的 BM25 本地文件
            if (validItems.length === 0) {
                const bm25Path = path.join(
                    __dirname,
                    "data",
                    "bm25_indexes",
                    `${safeName}.json`,
                );
                if (fs.existsSync(bm25Path)) {
                    const indexData = JSON.parse(
                        await fs.promises.readFile(bm25Path, "utf-8"),
                    );
                    const allDocs = Object.values(indexData.storedFields || {});

                    validItems = allDocs.map((doc) => ({
                        id: doc.id,
                        text: doc.text || "",
                        metadata: {
                            chunk_index: doc.chunk_index,
                            doc_name: doc.doc_name,
                            timestamp: doc.timestamp,
                        },
                    }));
                }
            }

            // 3. 如果两边都找不到，才抛出 404
            if (validItems.length === 0) {
                return res
                    .status(404)
                    .json({ error: "Database not found or is empty" });
            }

            res.json({ items: validItems });
        } catch (err) {
            console.error(`[记恶 RAG] View Collection Error: ${err.message}`);
            res.status(500).send(err.message);
        }
    });

    // ==========================================
    // 🔍 改造后的查询接口 (支持并行双轨检索)
    // ==========================================
    router.post("/query", async (req, res) => {
        const _t0 = Date.now(); // 🆕 T6:检索自评计时起点
        // 总预算从请求到达起算,嵌入/重排/读盘都从中扣,保证赶在前端超时前回降级结果
        const budget = new Budget(clampBudgetMs(req.body?.budget_ms), { t0: _t0 });
        const prefs = resolveGuardPrefs(req.body?.guardConfig);
        // 判据必须是"响应连接已关闭且响应尚未发完":Node 24 下 req 的 close
        // 在读完请求体时就会触发,不能用来判断客户端放弃
        const queryAbort = new AbortController();
        res.on("close", () => {
            if (!res.writableEnded) {
                queryAbort.abort();
                console.warn(
                    `[记恶 RAG] ⏹️ 客户端已断开(${Date.now() - _t0}ms),中止本轮剩余外部调用与回响写回`,
                );
            }
        });
        const diag = {
            embed: { ok: null, skipped: "no_text" },
            rerank: null,
            cooldown: { active: [] },
            budget: null,
            embed_guard: { enabled: prefs.embed_guard_enabled, skipped: [], warned: [] },
        };
        try {
            const {
                searchText,
                bm25SearchText,
                apiConfig,
                ignore_ids,
                echoConfig,
                sessionId,
                is_swipe,
                skip_echo, // 🆕 audit 修(#7):recall 离轴补读只读不写回响状态
                rerankConfig,
                bm25Configs = {},
            } = req.body;

            // --- 兼容旧版参数 ---
            const legacyCollectionIds = req.body.collectionIds;
            const legacyStrategy = req.body.strategy;

            // --- 新版参数 ---
            const chatContext = req.body.chatContext || {
                ids: legacyCollectionIds,
                strategy: legacyStrategy,
            };
            const kbContext = req.body.kbContext || { ids: [], strategy: null };
            const safeIgnoreIds = normalizeIgnoreIds(ignore_ids);
            const ignoreCollectionId =
                chatContext.strategy?.current_session_id || null;

            // 2. 向量化
            if (!searchText && !bm25SearchText)
                return res.json({ chat_results: [], kb_results: [] });

            // 兜底：如果向量检索词为空，则 vector 为 null，防止 getEmbedding 报错
            // 🆕 韧性降级(2026-06,实测硅基 8B 整模型 500 故障):embed 失败不再
            // 拖垮整个检索 —— vector 置 null,向量轨优雅返回空,BM25 轨照常工作,
            // 前端不弹"检索彻底失败"。检索自评会报"向量轨零命中"提示降级中。
            let vector = null;
            if (searchText) {
                try {
                    // 🆕 audit 修(SOTA):Qwen3-Embedding 是 instruction-aware 非对称
                    // 模型,官方口径查询侧带英文任务指令平均 +1~5% 检索质量;文档入库
                    // 侧保持裸文本 —— 只改查询路径,与既有向量库完全兼容,无需重嵌。
                    // 二次审查修(m13):只对 instruction-aware 的 Qwen3-Embedding 加
                    // 前缀 —— 换 BGE/GTE 等模型时英文指令是纯噪声。
                    const isInstructAware = /qwen3-embedding/i.test(
                        String(apiConfig?.model || ""),
                    );
                    const instructedQuery = isInstructAware
                        ? `Instruct: Given a query about events, characters and facts in a role-play chat history, retrieve relevant memory passages\nQuery:${searchText}`
                        : searchText;
                    diag.embed = { ok: false, category: null, ms: 0 };
                    const _te = Date.now();
                    try {
                        // 给重排与读盘预留约 8 秒(预算被压小时按三分之一比例预留)
                        vector = await getEmbedding(instructedQuery, apiConfig, {
                            budget,
                            reserveMs: Math.min(8000, Math.round(budget.budgetMs / 3)),
                            signal: queryAbort.signal,
                            prefs,
                        });
                        diag.embed.ok = true;
                    } finally {
                        diag.embed.ms = Date.now() - _te;
                    }
                } catch (e) {
                    const cls =
                        e && e.isRetrievalError
                            ? { category: e.category, reason: e.reason }
                            : classifyException(e);
                    diag.embed = {
                        ...(diag.embed || {}),
                        ok: false,
                        category: cls.category,
                        reason: cls.reason ?? null,
                        status: e?.status ?? null,
                        code: e?.code ?? null,
                        attempts: e?.attempts ?? null,
                        until: e?.until ?? null,
                        message: String(e?.message || "").slice(0, 200),
                    };
                    if (cls.category === "cooldown") diag.embed.skipped = "cooldown";
                    console.warn(
                        `[记恶 RAG] ⚠️ 查询向量化失败(${cls.category}: ${e.message}),本轮降级为纯 BM25 检索`,
                    );
                }
            }

            // 身份守卫:非混维库维度不符跳过;混维/混模型库告警不跳过(查询只用同维度条目);
            // 模型名不同时用探针向量余弦判断是否同一模型。探针失败按主机+模型缓存,不每轮重试
            let probePromise = null;
            const currentProbeVector = () => {
                if (probePromise) return probePromise;
                const key = dimKey(apiConfig?.url, apiConfig?.model);
                if (probeCache.has(key)) return (probePromise = Promise.resolve(probeCache.get(key)));
                if (budget.remaining() < 9000 || queryAbort.signal.aborted) {
                    diag.embed_guard.probe_skipped = "budget";
                    return (probePromise = Promise.resolve(null));
                }
                probePromise = probeVectorFor(apiConfig, {
                    budget,
                    reserveMs: 6000,
                    signal: queryAbort.signal,
                    prefs,
                }).catch((e) => {
                    diag.embed_guard.probe_error = e?.category || "unknown";
                    if (e?.cached) diag.embed_guard.probe_skipped = "recent_failure";
                    return null;
                });
                return probePromise;
            };
            const guardIndices = async (indices, track) => {
                if (!prefs.embed_guard_enabled || !vector) return indices;
                const kept = [];
                for (const idx of indices) {
                    const safe = idx._safe_name || toSafeName(idx._debug_id);
                    const meta = libMeta.get(safe) || null;
                    let probeCos = null;
                    if (
                        meta &&
                        !meta.mixed &&
                        !meta.mixed_model &&
                        meta.dim === vector.length &&
                        embedIdentity.needsProbe(meta, apiConfig?.model)
                    ) {
                        const pv = await currentProbeVector();
                        probeCos = pv ? embedIdentity.cosine(meta.probe.vector, pv) : null;
                    }
                    const verdict = embedIdentity.judgeQuery(meta, {
                        queryDim: vector.length,
                        queryModel: apiConfig?.model,
                        probeCos,
                    });
                    const info = {
                        lib: idx._debug_id || safe,
                        track,
                        lib_dim: meta?.dim ?? null,
                        query_dim: vector.length,
                        lib_model: meta?.model ?? null,
                        reason: verdict.reason,
                        ...(Array.isArray(meta?.dims) ? { lib_dims: meta.dims } : {}),
                        ...(probeCos !== null ? { probe_cos: Number(probeCos.toFixed(4)) } : {}),
                    };
                    if (verdict.action === "skip") {
                        diag.embed_guard.skipped.push(info);
                        console.warn(
                            `[记恶 身份] 🚫 跳过库 ${info.lib}(${verdict.reason}: 库维度 ${info.lib_dim} / 查询维度 ${info.query_dim})`,
                        );
                        continue;
                    }
                    if (verdict.action === "warn") {
                        diag.embed_guard.warned.push(info);
                        console.warn(
                            `[记恶 身份] ⚠️ 库 ${info.lib} ${verdict.reason}(库模型 ${info.lib_model} / 当前 ${apiConfig?.model})`,
                        );
                    }
                    kept.push(idx);
                }
                return kept;
            };

            // ============================================================
            // 🧠 [新增] 会话状态预处理 (GC vs Resurrection)
            // ============================================================
            // 🛠️ 修复点：初始化为对象 {} 而不是数组 []，避免类型冲突
            let sessionData = { memories: {} };
            let lastMemories = {};

            if (sessionId) {
                // 读取 Session
                const loaded = await loadSession(sessionId);
                // 确保 memories 存在，且如果是数组(旧数据)要转为对象，如果是对象则直接用
                if (Array.isArray(loaded.memories)) {
                    // 兼容旧数据的兜底逻辑：把数组转为 ID Map
                    loaded.memories.forEach((m) => {
                        if (m && m.item && m.item.id)
                            lastMemories[m.item.id] = m;
                    });
                } else {
                    lastMemories = loaded.memories || {};
                }

                // --- 核心逻辑开始 ---
                if (is_swipe) {
                    // 🅰️ 【Swipe 模式】：亡者复苏
                    let resurrectionCount = 0;
                    for (const [key, mem] of Object.entries(lastMemories)) {
                        if (mem.life <= 0) {
                            mem.life = 1; // 临时复活
                            resurrectionCount++;
                        }
                    }
                    if (resurrectionCount > 0) {
                        console.log(
                            `[记恶 Echo] 🔄 检测到 Swipe: 临时复活了 ${resurrectionCount} 条僵尸记忆`,
                        );
                    }
                } else {
                    // 🅱️ 【Normal 模式】：垃圾回收 (GC)
                    const livingMemories = {};
                    let gcCount = 0;
                    for (const [key, mem] of Object.entries(lastMemories)) {
                        if (mem.life > 0) {
                            livingMemories[key] = mem;
                        } else {
                            gcCount++;
                        }
                    }
                    if (gcCount > 0) {
                        console.log(
                            `[记恶 Echo] 🧹 新对话开始: 清理了 ${gcCount} 条已枯竭的记忆`,
                        );
                        lastMemories = livingMemories;
                    }
                }

                // 🛠️ 修复点：赋值回 sessionData，此时类型匹配了 (都是对象)
                sessionData.memories = lastMemories;
            }

            // 3. 定义并行任务
            const tasks = [];

            let bm25ChatResults = [];
            let bm25KbResults = [];

            // --- 任务 A: 聊天记录检索 ---
            const chatTask = async () => {
                if (!vector) return [];
                const targetIds = Array.isArray(chatContext.ids)
                    ? chatContext.ids.filter((id) => id)
                    : [];
                if (targetIds.length === 0) return [];

                const rawIndices = (
                    await Promise.all(
                        targetIds.map((id) =>
                            getIndex(id, false).catch((e) => {
                                // 🚨 抓捕幽灵报错：把底层的崩溃原因打印出来
                                console.error(
                                    `[记恶 致命抓捕] 加载库 ${id} 时底层崩溃:`,
                                    e,
                                );
                                return null;
                            }),
                        ),
                    )
                ).filter((i) => i !== null);

                const uniqueIndices = await guardIndices(
                    [...new Set(rawIndices)],
                    "chat",
                );
                if (uniqueIndices.length === 0) return [];

                const strat = chatContext.strategy;

                if (strat && strat.enabled) {
                    strat.searchText = searchText;
                    strat.rerankConfig = rerankConfig;

                    return await performDynamicStrategy(
                        uniqueIndices,
                        vector,
                        strat, // strat 里现在包含了 searchText 和 rerankConfig
                        safeIgnoreIds,
                        { budget, signal: queryAbort.signal, prefs },
                    );
                } else {
                    // 简单模式
                    const simpleCount =
                        strat?.steps?.find((s) => s.type === "base")?.count ||
                        5;
                    const minScore = strat?.min_score || 0;
                    // 🟢 [新增] 获取参数
                    // (上游 0.2:排除改经 queryMultiIndices 的 ignoreIds 作用域化下沉,
                    //  旧的本地 simpleFilter $nin 构造随之废弃)
                    const recentWeight = strat?.recent_weight || 0;
                    // audit 修:对象形态,带叙事批次水位供批距衰减轴
                    const currentSessionId = {
                        id: strat?.current_session_id || null,
                        maxBatchId: Number.isFinite(
                            Number(strat?.current_max_batch_id),
                        )
                            ? Number(strat?.current_max_batch_id)
                            : -1,
                    };

                    if (queryAbort.signal.aborted) return [];
                    if (budget.remaining() < 500) {
                        budget.markExhausted("vector_steps");
                        return [];
                    }
                    let raw = await queryMultiIndices(
                        uniqueIndices,
                        vector,
                        simpleCount * 1.5,
                        null,
                        "SimpleChat",
                        recentWeight, // 🟢 [新增透传]
                        currentSessionId, // 🟢 [新增透传]
                        safeIgnoreIds,
                    );
                    raw["_debug_logs"] = raw["_debug_logs"] || [];
                    raw["_debug_logs"].push({
                        step: "Base",
                        library: "Simple",
                        score: 0,
                        tags: "No Strategy",
                    });
                    raw = raw
                        .filter((r) => r.score >= minScore)
                        .slice(0, simpleCount);
                    raw.sort((a, b) => {
                        const timeA = new Date(
                            a.item.metadata.timestamp || 0,
                        ).getTime();
                        const timeB = new Date(
                            b.item.metadata.timestamp || 0,
                        ).getTime();
                        return timeA - timeB;
                    });
                    return raw;
                }
            };
            tasks.push(chatTask());

            // --- 任务 B: 知识库检索 ---
            const kbTask = async () => {
                if (!vector) return []; // 🆕 embed 降级时 KB 向量轨同样优雅空(BM25 KB 轨不受影响)
                const targetIds = Array.isArray(kbContext.ids)
                    ? kbContext.ids.filter((id) => id)
                    : [];
                if (targetIds.length === 0) return [];

                const rawIndices = (
                    await Promise.all(
                        targetIds.map((id) =>
                            getIndex(id, false).catch(() => null),
                        ),
                    )
                ).filter((i) => i !== null);

                const uniqueIndices = await guardIndices(
                    [...new Set(rawIndices)],
                    "kb",
                );
                if (uniqueIndices.length === 0) return [];

                const strat = kbContext.strategy || { min_score: 0.5 };
                // 0 是合法值(0 条 = 这一路不查;相关度 0 = 不卡分数),只有没填时才用缺省(2026-11-28)
                const simpleCount = numOr(strat.search_top_k, 3);
                const minScore = numOr(strat.min_score, 0.5);

                // 🆕 KB 轮换冷却(2026-07):前端把最近几轮已注入块的复合键
                // (doc_name#chunk_index)随 kbContext.exclude_keys 传来,冷却中的
                // 条目让位给排序更深处的候选;名额多取,保证过滤后仍能凑满。
                const excludeKeys = new Set(
                    Array.isArray(kbContext.exclude_keys)
                        ? kbContext.exclude_keys
                        : [],
                );
                const fetchK =
                    simpleCount + Math.min(excludeKeys.size, 30) + 12;

                // 读盘同样从总预算里扣:预算耗尽或客户端已断开时知识库向量轨让位给 BM25
                if (queryAbort.signal.aborted) return [];
                if (budget.remaining() < 500) {
                    budget.markExhausted("kb_vector");
                    console.warn(`[记恶 KB] ⏱️ 检索总预算耗尽,本轮跳过知识库向量轨`);
                    return [];
                }

                // 2. 执行检索:从每个库各取 fetchK 条聚合排序,多取的余量供
                // 冷却/季节过滤与配额装盘挑选
                let raw = await queryMultiIndices(
                    uniqueIndices,
                    vector,
                    fetchK,
                    null,
                    "KB",
                );

                if (excludeKeys.size > 0) {
                    const before = raw.length;
                    raw = raw.filter(
                        (r) =>
                            !excludeKeys.has(
                                `${r.item?.metadata?.doc_name}#${r.item?.metadata?.chunk_index}`,
                            ),
                    );
                    if (before !== raw.length)
                        console.log(
                            `[记恶 KB 轮换] 向量轨冷却过滤 ${before - raw.length} 条`,
                        );
                }

                // 🆕 季节黑名单(2026-07,只筛向量轨):夏↔冬互斥,春/秋/四季/
                // 无标注全放行 —— 宁可漏过不可错杀;BM25 轨不筛,用户词面点名
                // (温泉/泳池之类)永远畅通。season 由前端解析时空头得出。
                const season =
                    typeof kbContext.season === "string"
                        ? kbContext.season
                        : null;
                const SEASON_OPPOSITE = { 夏: "冬", 冬: "夏" };
                const oppSeason = season ? SEASON_OPPOSITE[season] : null;
                if (oppSeason) {
                    const before = raw.length;
                    raw = raw.filter((r) => {
                        const sf = String(r.item?.metadata?.text || "").match(
                            /季节[:：]([^|\n]*)/,
                        );
                        return !(
                            sf &&
                            sf[1].includes(oppSeason) &&
                            !sf[1].includes(season)
                        );
                    });
                    if (before !== raw.length)
                        console.log(
                            `[记恶 KB 季节] 当前${season},剔除${oppSeason}装条目 ${before - raw.length} 条`,
                        );
                }

                // 🆕 配额装盘(2026-07):相关性只当粗筛,盘面结构化 ——
                // 相关性席(单库上限防垄断)+ 袜类保底席 + 杂味随机席,
                // 分治"刻板配对/小库饿死/方向收窄"。
                const keyOf = (r) =>
                    `${r.item?.metadata?.doc_name}#${r.item?.metadata?.chunk_index}`;
                const libOf = (r) => r._source_collection || "unknown";
                const isSockLib = (name) => /物性/.test(String(name));

                const pool = raw.filter((r) => r.score >= minScore);
                const sockAvailable = raw.some((r) => isSockLib(libOf(r)));
                const randomSlots = simpleCount >= 4 ? 1 : 0;
                const sockSlots = sockAvailable ? 1 : 0;
                const relevanceQuota = Math.max(
                    1,
                    simpleCount - randomSlots - sockSlots,
                );
                const perLibCap = Math.max(2, Math.ceil(relevanceQuota / 2));

                const picked = [];
                const pickedKeys = new Set();
                const libCount = {};
                for (const r of pool) {
                    if (picked.length >= relevanceQuota) break;
                    const lib = libOf(r);
                    if ((libCount[lib] || 0) >= perLibCap) continue;
                    picked.push(r);
                    pickedKeys.add(keyOf(r));
                    libCount[lib] = (libCount[lib] || 0) + 1;
                }

                // 袜类保底:袜类库开着却一条没进 → 不问分数补最优一条
                // (搭配律里裙袜是联动选择,袜类对每套造型都相关)
                if (sockSlots && !picked.some((p) => isSockLib(libOf(p)))) {
                    const sock = raw.find(
                        (r) => isSockLib(libOf(r)) && !pickedKeys.has(keyOf(r)),
                    );
                    if (sock) {
                        picked.push(sock);
                        pickedKeys.add(keyOf(sock));
                        console.log(
                            `[记恶 KB 保底] 袜类补位 (score ${(sock.score ?? 0).toFixed(3)})`,
                        );
                    }
                }

                // 杂味槽:过了季节+冷却+低分粗筛的全池随机一条,专喂跨界灵感
                if (randomSlots && picked.length < simpleCount) {
                    const rest = pool.filter((r) => !pickedKeys.has(keyOf(r)));
                    if (rest.length) {
                        const lucky =
                            rest[Math.floor(Math.random() * rest.length)];
                        picked.push(lucky);
                        pickedKeys.add(keyOf(lucky));
                        console.log(`[记恶 KB 杂味] 随机补位: ${keyOf(lucky)}`);
                    }
                }

                // 补齐:配额没用满(袜类本就入选/池子太浅)按排序续杯到满额
                for (const r of pool) {
                    if (picked.length >= simpleCount) break;
                    if (pickedKeys.has(keyOf(r))) continue;
                    picked.push(r);
                    pickedKeys.add(keyOf(r));
                }

                return picked.slice(0, simpleCount);
            };
            tasks.push(kbTask());

            // 🟢 [新增] 任务 C: BM25 聊天库检索
            const bm25ChatTask = async () => {
                if (!bm25Configs.chat || bm25Configs.chat.length === 0) return;

                const validBm25Text =
                    bm25SearchText && bm25SearchText.trim().length > 0
                        ? bm25SearchText
                        : null;
                const targetText = validBm25Text || searchText;
                if (!targetText || targetText.trim() === "") return;

                // =========================================================
                // ✨ 核心改造 1：精准剥离“最新 User 意图”与“历史上下文” (强力抗干扰版)
                // =========================================================
                let userTextPool = "";
                let contextTextPool = "";

                // 统一使用物理截断，防止没有换行符的合并文本干扰
                const lowerTargetText = targetText.toLowerCase();
                const lastUserIdx = lowerTargetText.lastIndexOf("user:");

                if (lastUserIdx !== -1) {
                    contextTextPool = targetText.substring(0, lastUserIdx);
                    userTextPool = targetText.substring(lastUserIdx);
                } else {
                    userTextPool = targetText;
                }

                // =========================================================
                // ✨ 核心改造 1.5：意图雷达 (探测时间极值)
                // =========================================================
                const intentFirstWords = [
                    "第一次",
                    "第一回",
                    "第一眼",
                    "第一面",
                    "首次",
                    "首回",
                    "初回",
                    "初次",
                    "最早",
                    "最初",
                ];
                const intentLastWords = [
                    "最后",
                    "最近",
                    "上次",
                    "上一次",
                    "上一回",
                    "上回",
                ];

                let temporalIntent = null;
                const lowerUserTextOnly = userTextPool.toLowerCase();

                if (
                    intentFirstWords.some((w) => lowerUserTextOnly.includes(w))
                ) {
                    temporalIntent = "first";
                } else if (
                    intentLastWords.some((w) => lowerUserTextOnly.includes(w))
                ) {
                    temporalIntent = "last";
                }

                // =========================================================
                // ✨ 核心改造 2：分层扫描与收集
                // =========================================================
                let userTriggeredIndexes = [];
                let contextTriggeredIndexes = [];
                let hasTrigger = false;
                let totalRules = 0;

                const lowerUserText = userTextPool.toLowerCase();
                const lowerContextText = contextTextPool.toLowerCase();

                bm25Configs.chat.forEach((config) => {
                    const dict =
                        config.dictionary || config.dict || config.words || [];
                    totalRules += dict.length;

                    dict.forEach((rule) => {
                        const rawTrigger = rule.trigger || "";
                        const triggers = rawTrigger
                            .split(/[,，]/)
                            .map((t) => t.trim())
                            .filter(Boolean);
                        const indexWord = (rule.index || "").trim();

                        const actualTriggers = [...triggers];
                        if (indexWord && !actualTriggers.includes(indexWord))
                            actualTriggers.push(indexWord);

                        if (actualTriggers.length > 0) {
                            const hitUser = actualTriggers.some((t) =>
                                lowerUserText.includes(t.toLowerCase()),
                            );
                            if (hitUser) {
                                hasTrigger = true;
                                if (indexWord)
                                    userTriggeredIndexes.push(indexWord);
                            }
                            if (!hitUser) {
                                const hitContext = actualTriggers.some((t) =>
                                    lowerContextText.includes(t.toLowerCase()),
                                );
                                if (hitContext) {
                                    hasTrigger = true;
                                    if (indexWord)
                                        contextTriggeredIndexes.push(indexWord);
                                }
                            }
                        }
                    });
                });

                if (totalRules > 0 && !hasTrigger) {
                    console.log(
                        `[记恶 BM25] 🛑 未命中任何触发词，跳过 Chat 检索。`,
                    );
                    return;
                }

                // =========================================================
                // ✨ 核心改造 3：阶梯式词频加权 (TF Boosting) & Debug 日志
                // =========================================================
                const chatTopK = bm25Configs.chat_top_k || 3;
                let intentResults = [];

                // 🌟 线路 A：如果探测到时间极值意图，交由特种部队处理
                // 🔴 核心修复：把 User 和 Context 里的实体合并！因为 User 经常用代词省略主语
                if (temporalIntent && userTriggeredIndexes.length > 0) {
                    const uniqueUserEntities = [
                        ...new Set(userTriggeredIndexes),
                    ];

                    console.log(
                        `[记恶 BM25 Debug] ⏱️ 探测到时间极值意图: [${temporalIntent}] | 关联核心实体(仅User): [${uniqueUserEntities.join(", ")}]`,
                    );

                    intentResults = await bm25Engine.temporalIntentSearch(
                        uniqueUserEntities,
                        bm25Configs.chat,
                        temporalIntent,
                        safeIgnoreIds,
                        ignoreCollectionId,
                    );

                    intentResults = intentResults.map((r) => {
                        r.score = 999.0;
                        r._is_intent = true;
                        return r;
                    });

                    console.log(
                        `[记恶 BM25 Debug] ⚡ 意图拦截执行完毕，提取了 ${intentResults.length} 条绝对时间切片。`,
                    );
                }

                // 计算剩余的 Top K 坑位
                const remainingK = Math.max(0, chatTopK - intentResults.length);
                let standardResults = [];

                // 🌟 线路 B：剩余坑位交由传统的 TF-IDF 模糊联想填充
                if (remainingK > 0) {
                    const cleanText = targetText
                        .replace(/[^\u4e00-\u9fa5a-zA-Z0-9]/g, " ")
                        .replace(/\s+/g, " ")
                        .trim();
                    let boostStrArr = [];

                    if (contextTriggeredIndexes.length > 0) {
                        const uniqueContexts = [
                            ...new Set(contextTriggeredIndexes),
                        ];
                        boostStrArr.push(uniqueContexts.join(" "));
                    }

                    if (userTriggeredIndexes.length > 0) {
                        const uniqueUsers = [...new Set(userTriggeredIndexes)];
                        boostStrArr.push(
                            uniqueUsers.map((t) => `${t} ${t} ${t}`).join(" "),
                        );
                    }

                    const finalBoostStr = boostStrArr.join(" ");
                    const boostedQuery = finalBoostStr
                        ? `${cleanText} ${finalBoostStr}`
                        : cleanText;

                    console.log(
                        `[记恶 BM25 Debug] 🚀 发往引擎的最终加权检索词 (Boosted Query):\n=> "${boostedQuery}"`,
                    );

                    standardResults = await bm25Engine.searchPipeline(
                        boostedQuery,
                        bm25Configs.chat,
                        remainingK,
                        "chat",
                        safeIgnoreIds,
                        ignoreCollectionId,
                    );
                    console.log(
                        `[记恶 BM25 Debug] 📊 常规模糊检索执行完毕，返回了 ${standardResults.length} 条结果。`,
                    );
                }

                // 🌟 合并并去重:同库同编号才是同一条(不同库的切片编号会撞号)
                const mergedMap = new Map();
                [...intentResults, ...standardResults].forEach((item) => {
                    const uniqueKey = `${item._source_db ?? item.dbId ?? ""}::${item.index || item.id}`;
                    if (!mergedMap.has(uniqueKey)) {
                        mergedMap.set(uniqueKey, item);
                    }
                });

                const combinedResults = Array.from(mergedMap.values());

                // 解决前端显示 Unknown 数据库的问题
                bm25ChatResults = combinedResults.map((r) => {
                    const src =
                        r._source_db ||
                        r.dbId ||
                        r.collectionId ||
                        r._source_collection ||
                        r.source ||
                        "Unknown";
                    return {
                        ...r,
                        type: "bm25",
                        source: src,
                        _source_collection: src,
                    };
                });
            };
            tasks.push(bm25ChatTask());

            // 🟢 [新增] 任务 D: BM25 知识库检索
            const bm25KbTask = async () => {
                if (!bm25Configs.kb || bm25Configs.kb.length === 0) return;

                const validBm25Text =
                    bm25SearchText && bm25SearchText.trim().length > 0
                        ? bm25SearchText
                        : null;
                const targetText = validBm25Text || searchText;
                if (!targetText || targetText.trim() === "") return;

                // =========================================================
                // ✨ 核心改造 1：精准剥离“最新 User 意图”与“历史上下文”
                // =========================================================
                let userTextPool = "";
                let contextTextPool = "";

                const lines = targetText.split("\n");
                let lastUserIdx = -1;

                // 1. 倒序查找，精准定位“最后一楼 User”所在的行索引
                for (let i = lines.length - 1; i >= 0; i--) {
                    if (lines[i].trim().toLowerCase().startsWith("user:")) {
                        lastUserIdx = i;
                        break;
                    }
                }

                if (lastUserIdx !== -1) {
                    // 2. 将最后一楼 User 之前的所有行，全部归入辅助上下文
                    contextTextPool = lines.slice(0, lastUserIdx).join(" ");
                    // 3. 将最后一楼 User 及其之后的多行，归入强意图池
                    userTextPool = lines.slice(lastUserIdx).join(" ");
                } else {
                    // 兜底：如果没有 user: 前缀，统统算作强意图
                    userTextPool = targetText;
                }

                // =========================================================
                // ✨ 核心改造 2：分层扫描与收集
                // =========================================================
                let userTriggeredIndexes = [];
                let contextTriggeredIndexes = [];
                let hasTrigger = false;
                let totalRules = 0;

                const lowerUserText = userTextPool.toLowerCase();
                const lowerContextText = contextTextPool.toLowerCase();

                bm25Configs.kb.forEach((config) => {
                    const dict =
                        config.dictionary || config.dict || config.words || [];
                    totalRules += dict.length;

                    dict.forEach((rule) => {
                        const rawTrigger = rule.trigger || "";
                        const triggers = rawTrigger
                            .split(/[,，]/)
                            .map((t) => t.trim())
                            .filter(Boolean);
                        const indexWord = (rule.index || "").trim();

                        const actualTriggers = [...triggers];
                        if (indexWord && !actualTriggers.includes(indexWord)) {
                            actualTriggers.push(indexWord);
                        }

                        if (actualTriggers.length > 0) {
                            // 先扫描 User 强意图池
                            const hitUser = actualTriggers.some((t) =>
                                lowerUserText.includes(t.toLowerCase()),
                            );

                            if (hitUser) {
                                hasTrigger = true;
                                if (indexWord)
                                    userTriggeredIndexes.push(indexWord);
                            }

                            // 如果 User 没命中，再看历史上下文有没有命中
                            if (!hitUser) {
                                const hitContext = actualTriggers.some((t) =>
                                    lowerContextText.includes(t.toLowerCase()),
                                );
                                if (hitContext) {
                                    hasTrigger = true;
                                    if (indexWord)
                                        contextTriggeredIndexes.push(indexWord);
                                }
                            }
                        }
                    });
                });

                // 如果配置了知识库词典但全都没命中，跳过检索
                if (totalRules > 0 && !hasTrigger) {
                    console.log(
                        `[记恶 BM25] 🛑 未命中任何触发词，跳过 KB 检索。`,
                    );
                    return;
                }

                // =========================================================
                // ✨ 核心改造 3：阶梯式词频加权 (TF Boosting)
                // =========================================================
                const cleanText = targetText
                    .replace(/[^\u4e00-\u9fa5a-zA-Z0-9]/g, " ")
                    .replace(/\s+/g, " ")
                    .trim();

                let boostStrArr = [];

                // 👉 辅助内容 (历史楼层)：重复 1 次
                if (contextTriggeredIndexes.length > 0) {
                    const uniqueContexts = [
                        ...new Set(contextTriggeredIndexes),
                    ];
                    boostStrArr.push(uniqueContexts.join(" "));
                }

                // 👉 核心意图 (最新 User)：重复 3 次
                if (userTriggeredIndexes.length > 0) {
                    const uniqueUsers = [...new Set(userTriggeredIndexes)];
                    const userBoost = uniqueUsers
                        .map((t) => `${t} ${t} ${t}`)
                        .join(" ");
                    boostStrArr.push(userBoost);
                    console.log(
                        `[记恶 KB BM25] 🎯 强意图命中(User)! 加权: [${uniqueUsers.join(", ")}]`,
                    );
                }

                const finalBoostStr = boostStrArr.join(" ");
                const boostedQuery = finalBoostStr
                    ? `${cleanText} ${finalBoostStr}`
                    : cleanText;

                const strat = kbContext.strategy || {};
                const bm25Count = numOr(strat.bm25_top_k, 3);

                // 🆕 KB 轮换冷却:与向量轨共用一张排除表(doc_name#chunk_index),多取再过滤
                const excludeKeys = new Set(
                    Array.isArray(kbContext.exclude_keys)
                        ? kbContext.exclude_keys
                        : [],
                );
                let results = await bm25Engine.searchPipeline(
                    boostedQuery,
                    bm25Configs.kb,
                    bm25Count + Math.min(excludeKeys.size, 30),
                    "kb",
                );
                if (excludeKeys.size > 0) {
                    const before = results.length;
                    results = results.filter(
                        (r) => !excludeKeys.has(`${r.doc_name}#${r.chunk_index}`),
                    );
                    if (before !== results.length)
                        console.log(
                            `[记恶 KB 轮换] BM25 轨冷却过滤 ${before - results.length} 条`,
                        );
                }
                results = results.slice(0, bm25Count);

                bm25KbResults = results.map((r) => {
                    const src =
                        r._source_db ||
                        r.dbId ||
                        r.collectionId ||
                        r._source_collection ||
                        r.source ||
                        "Unknown";
                    return {
                        ...r,
                        type: "bm25",
                        source: src,
                        _source_collection: src,
                    };
                });
            };
            tasks.push(bm25KbTask());

            // 4. 并行等待结果
            const [chatRaw, kbRaw] = await Promise.all(tasks);
            const collectedLogs =
                chatRaw && chatRaw["_debug_logs"] ? chatRaw["_debug_logs"] : [];
            // ============================================================
            // 🧠 [新增] 回响机制集成 (Echo Mechanism Integration)
            // ============================================================
            let finalChatResults = chatRaw || [];

            if (skip_echo) {
                // 🆕 audit 修(#7):补读等离轴查询跳过回响读写 —— 否则同轮第二次
                // /query 会以补读查询词为轴清洗主检索刚建立的回响池(不在新命中
                // 池即"离题遗忘"整条删除),base_life 跨轮连续性在有补读的轮次失效。
                console.log(
                    `[记恶 Echo] ⏭️ skip_echo:本次查询只读,不触发回响状态读写 (Session: ${sessionId})`,
                );
            } else if (sessionId && chatContext.ids && chatContext.ids.length > 0) {
                try {
                    console.log(
                        `[记恶 Echo] 🧠 启动回响处理... Session: ${sessionId}`,
                    );

                    // 🛠️ 修复点：直接使用预处理好的 lastMemories (含复活/GC后的状态)
                    // 不要再调用 loadSession 了

                    // 获取全局校验池
                    /* 
                    const targetIds = chatContext.ids.filter((id) => id);
                    const rawIndices = await Promise.all(
                        targetIds.map((id) =>
                            getIndex(id, false).catch(() => null),
                        ),
                    );
                    const uniqueIndices = [...new Set(rawIndices)].filter(
                        (i) => i !== null,
                    );

                    const globalTop50 = await queryMultiIndices(
                        uniqueIndices,
                        vector,
                        50,
                        null,
                        "EchoValidator",
                    );
                    */
                    const globalTop50 = chatRaw["_echo_pool"] || [];

                    console.log(
                        `[记恶 Echo] ♻️ 复用 Base 检索池: ${globalTop50.length} 条候选`,
                    );

                    // 3. 执行回响逻辑
                    // 💡 这里我们硬编码 MaxLimit = 10，或者你可以从 req.body 读一个配置
                    // 假设用户希望总切片数维持在 10 个左右 (包括正常检索的 + 回响的)
                    let dynamicImpTags = ["important"]; // 默认兜底

                    if (
                        chatContext.strategy &&
                        chatContext.strategy.important &&
                        Array.isArray(chatContext.strategy.important.labels)
                    ) {
                        dynamicImpTags =
                            chatContext.strategy.important.labels.map((t) =>
                                t.toLowerCase(),
                            );
                        console.log(
                            `[记恶 Echo] 🎯 动态重要标签: ${dynamicImpTags.join(", ")}`,
                        );
                    }

                    // 合并配置
                    const finalEchoConfig = {
                        ...(echoConfig || {}),
                        important_tags: dynamicImpTags,
                    };

                    const { echoItems, nextMemories, echoLogs } =
                        processEchoLogic(
                            finalChatResults,
                            globalTop50,
                            lastMemories, // ✅ 传入
                            finalEchoConfig,
                        );

                    // 🟢 将回响日志注入到 finalChatResults 的调试日志中
                    if (echoLogs && echoLogs.length > 0) {
                        const formattedEchoLogs = echoLogs.map((l) => {
                            const hasMeta =
                                l.meta && typeof l.meta === "object";
                            let displayTags = l.info;
                            if (
                                hasMeta &&
                                Array.isArray(l.meta.tags) &&
                                l.meta.tags.length > 0
                            ) {
                                displayTags = `${l.info} 🏷️[${l.meta.tags.join(", ")}]`;
                            }
                            return {
                                step: "Echo",
                                library: "Memory",
                                uniqueID: hasMeta ? l.meta.index : "-",
                                tags: displayTags,
                                score: hasMeta ? l.meta.score : 0,
                            };
                        });
                        collectedLogs.push(...formattedEchoLogs);
                    }

                    // 4. 合并结果
                    if (echoItems.length > 0) {
                        console.log(
                            `[记恶 Echo] 🔗 成功回响插入 ${echoItems.length} 个旧记忆`,
                        );
                        finalChatResults = [...finalChatResults, ...echoItems];
                    }

                    // 客户端已放弃这轮结果时不推进回响 life
                    if (queryAbort.signal.aborted) {
                        console.warn(
                            `[记恶 Echo] ⏹️ 客户端已断开,本轮回响状态不写回`,
                        );
                    } else {
                        await saveSession(sessionId, {
                            lastUpdated: Date.now(),
                            memories: nextMemories,
                        });
                    }
                } catch (echoErr) {
                    console.error(
                        `[记恶 Echo] ❌ 回响处理失败 (不影响主流程):`,
                        echoErr,
                    );
                }
            } else {
                console.log(
                    `[记恶 Echo] ⚠️ 跳过回响 (无 SessionID 或 结果为空)`,
                );
            }

            if (finalChatResults.length > 0) {
                finalChatResults.sort((a, b) => {
                    const itemA = a.item.metadata;
                    const itemB = b.item.metadata;

                    // 1. Timestamp
                    const timeA = new Date(itemA.timestamp || 0).getTime();
                    const timeB = new Date(itemB.timestamp || 0).getTime();
                    if (timeA > 0 && timeB > 0 && timeA !== timeB) {
                        return timeA - timeB;
                    }

                    // 2. Index (Batch_Slice)
                    const parseId = (str) => {
                        const parts = (str || "0_0").split("_");
                        return {
                            batch: parseInt(parts[0] || 0),
                            slice: parseInt(parts[1] || 0),
                        };
                    };

                    const idA = parseId(itemA.index);
                    const idB = parseId(itemB.index);

                    if (idA.batch !== idB.batch) {
                        return idA.batch - idB.batch;
                    }
                    return idA.slice - idB.slice;
                });
            }

            // 6. 格式化输出函数
            const formatResults = (rawList) => {
                if (!rawList) return [];
                return rawList.map((r) => ({
                    text: r.item.metadata.text,
                    tags: r.item.metadata.tags,
                    score: r.score,
                    rerank_score: r._rerank_score,
                    timestamp: r.item.metadata.timestamp,
                    index: r.item.metadata.index,
                    chunk_index: r.item.metadata.chunk_index,
                    batch_id: r.item.metadata.batch_id,
                    source: r["_source_collection"] || "unknown",
                    doc_name: r.item.metadata.doc_name,
                    is_echo: r._is_echo || r.is_echo || false,
                    // audit 修:衰减字段此前被剥离 → metrics.decayed 恒 0,
                    // detectRetrievalIssues 每轮误报"衰减未生效"
                    _time_decay: r._time_decay,
                    _pre_decay_score: r._pre_decay_score,
                    _decay_axis: r._decay_axis,
                    type: "vector",
                }));
            };
            const formattedVectorChat = formatResults(finalChatResults);
            const formattedVectorKb = formatResults(kbRaw);

            // ============================================================
            // 🧠 [新增] 后端核心：双轨去重与排序逻辑
            // ============================================================

            // 1. Chat 结果去重合并 (Vector + BM25)
            // RRF 融合见 fusion_rank.js:两轨先各自按相关度排名再融合,fused_score 供前端
            // 注入预算裁剪时保留高相关度切片;输出仍按时间线排序。legacy 模式复现旧的按位置记名次。
            const fusionRankMode = normalizeFusionMode(
                chatContext.strategy?.fusion_rank ??
                    req.body.fusionRankMode ??
                    FUSION_RANK_DEFAULT,
            );

            // 2. KB 结果去重合并 (Vector + BM25)
            const mergeAndSortKb = (vecList, bm25List) => {
                const uniqueMap = new Map();
                const all = [...(vecList || []), ...(bm25List || [])];

                all.forEach((item) => {
                    // 修(2026-07):两轨的键必须同族 —— 向量轨经 formatResults 不带 id,
                    // BM25 轨自带 GUID id,原先"id 优先"导致同一块两个键、跨轨去重失效
                    // (实测同一内容双份注入)。复合键 doc_name+chunk_index 两轨都有,一律优先。
                    const uniqueKey =
                        item.doc_name != null
                            ? `${item.doc_name}_${item.chunk_index ?? 0}`
                            : item.id || "unknown_" + (item.chunk_index ?? 0);

                    if (!uniqueMap.has(uniqueKey)) {
                        uniqueMap.set(uniqueKey, item);
                    }
                });

                const merged = Array.from(uniqueMap.values());

                // 先按文档名称，再按切片序号排序
                merged.sort((a, b) => {
                    const docA = a.doc_name || "";
                    const docB = b.doc_name || "";
                    if (docA !== docB) return docA.localeCompare(docB);
                    return (a.chunk_index || 0) - (b.chunk_index || 0);
                });
                return merged;
            };

            // 🆕 T2+T3:BM25-only 命中先过稠密门(must-keep 豁免),再进 RRF 融合
            // 背书集合与融合归并同一身份口径:同库同编号,或同编号同正文
            const vecKeySet = buildKeySet(formattedVectorChat);
            const gatedBm25Chat = await denseGateBm25(
                bm25ChatResults,
                vecKeySet,
                vector,
            );
            if (
                Array.isArray(bm25ChatResults) &&
                gatedBm25Chat.length !== bm25ChatResults.length
            ) {
                console.log(
                    `[记恶 稠密门] BM25 chat 结果 ${bm25ChatResults.length} → ${gatedBm25Chat.length} 条(剔除语义无关碰撞)`,
                );
            }

            const finalMergedChat = fuseChatResults(
                formattedVectorChat,
                gatedBm25Chat,
                { mode: fusionRankMode },
            );
            const finalMergedKb = mergeAndSortKb(
                formattedVectorKb,
                bm25KbResults,
            );

            // 🆕 T6:检索自评 metrics + 规则诊断
            const _vecKeysForMetrics = new Set(
                formattedVectorChat.map((r) => r.index || r.id),
            );
            const _rerankScores = formattedVectorChat
                .map((r) => r.rerank_score)
                .filter((s) => s != null);
            diag.rerank =
                chatRaw && chatRaw["_rerank_diag"]
                    ? { ...chatRaw["_rerank_diag"] }
                    : {
                          enabled: false,
                          ok: false,
                          category: null,
                          skipped: !vector
                              ? "no_vector"
                              : chatContext.strategy?.enabled
                                ? "not_run"
                                : "simple_mode",
                          ms: 0,
                          sent: 0,
                      };
            const _metrics = {
                query: {
                    vector_text_len: (searchText || "").length,
                    bm25_text_len: (bm25SearchText || "").length,
                    has_query_vector: !!vector,
                    embed_category: diag.embed?.category ?? null,
                    guard_skipped: diag.embed_guard.skipped.length,
                    guard_mixed: diag.embed_guard.warned.filter((w) =>
                        ["mixed_dims", "mixed_model"].includes(w.reason),
                    ).length,
                },
                vector_chat: {
                    rerank_enabled: !!diag.rerank.enabled,
                    rerank_skipped: diag.rerank.skipped ?? null,
                    rerank_category: diag.rerank.category ?? null,
                    rerank_sent: diag.rerank.sent ?? 0,
                    rerank_returned: diag.rerank.returned ?? 0,
                    count: formattedVectorChat.length,
                    reranked: _rerankScores.length,
                    max_rerank: _rerankScores.length
                        ? Number(Math.max(..._rerankScores).toFixed(4))
                        : null,
                    decayed: formattedVectorChat.filter(
                        (r) => r._time_decay != null,
                    ).length,
                    echo: formattedVectorChat.filter((r) => r.is_echo).length,
                },
                bm25_chat: {
                    raw: (bm25ChatResults || []).length,
                    after_gate: gatedBm25Chat.length,
                    gated_out:
                        (bm25ChatResults || []).length - gatedBm25Chat.length,
                    intent: gatedBm25Chat.filter((r) => r._is_intent).length,
                },
                fusion: {
                    rank_mode: fusionRankMode,
                    merged: finalMergedChat.length,
                    overlap: gatedBm25Chat.filter((r) =>
                        _vecKeysForMetrics.has(r.index || r.id),
                    ).length,
                },
                kb: {
                    vector: formattedVectorKb.length,
                    bm25: (bm25KbResults || []).length,
                },
                timing_ms: Date.now() - _t0,
            };
            _metrics.issues = detectRetrievalIssues(_metrics);
            if (_metrics.issues.length) {
                console.log(
                    `[记恶 检索自评] 发现 ${_metrics.issues.length} 个问题:\n  ` +
                        _metrics.issues.join("\n  "),
                );
            } else {
                console.log(
                    `[记恶 检索自评] ✅ 本轮正常 | vec ${_metrics.vector_chat.count} + bm25 ${_metrics.bm25_chat.after_gate} → 融合 ${_metrics.fusion.merged} | ${_metrics.timing_ms}ms`,
                );
            }

            // 冷却信息只回传与本轮凭据相关的指纹,避免旧 key 的冷却误导提示;
            // 冷却关闭时请求照常发出,残留记录不能再让前端提示"暂停"(与横幅刷新同一规则)
            diag.cooldown.active = relevantCooldowns(apiConfig, rerankConfig, prefs);
            diag.budget = budget.snapshot();
            if (budget.exhausted.length)
                console.warn(
                    `[记恶 RAG] ⏱️ 本轮预算耗尽步骤: ${budget.exhausted.join(", ")}(${diag.budget.used_ms}/${diag.budget.budget_ms}ms)`,
                );

            // 7. 返回扩充后的全量对象，满足前端所有 UI 模块的日志需求
            res.json({
                diag,
                // [给 RAG / BM25 模块做独立日志用]
                vector_chat_results: formattedVectorChat,
                bm25_chat_results: bm25ChatResults,

                // [给 KB 模块做独立日志用]
                vector_kb_results: formattedVectorKb,
                bm25_kb_results: bm25KbResults,

                // [给底层步骤分析用]
                _debug_logs: collectedLogs,
                _metrics, // 🆕 T6:检索自评(前端日志/排查用)

                // [给拦截器直接注入 Prompt，以及主控台看最终结果用]
                merged_chat_results: finalMergedChat,
                merged_kb_results: finalMergedKb,
            });
        } catch (err) {
            console.error(err);
            res.status(500).json({
                success: false,
                message: err.message || "Unknown Query Error",
            });
        }
    });

    router.post("/export_collection", async (req, res) => {
        const { collectionId } = req.body;
        if (!collectionId) return res.status(400).send("Missing collectionId");

        const safeName = String(collectionId).replace(
            /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
            "_",
        );
        if (!safeName || /^\.+$/.test(safeName))
            return res.status(400).send(badLibNameError(collectionId).message);
        const collectionPath = resolveWithin(VECTOR_ROOT, safeName);

        if (!fs.existsSync(collectionPath)) {
            return res.status(404).send("Database not found");
        }

        try {
            const zip = new AdmZip();
            // 将整个文件夹添加到 zip
            zip.addLocalFolder(collectionPath);

            const buffer = zip.toBuffer();

            // 设置下载头
            res.set("Content-Type", "application/zip");

            // 🔥【核心修复】文件名编码
            // Node.js 禁止 Header 含中文。我们使用 encodeURIComponent 确保安全。
            // 前端 rag.js 会拦截 Blob 并重新命名，所以这里的文件名主要是为了协议合规。
            const encodedName = encodeURIComponent(safeName);

            res.set(
                "Content-Disposition",
                `attachment; filename="${encodedName}.zip"; filename*=UTF-8''${encodedName}.zip`,
            );

            res.set("Content-Length", buffer.length);
            res.send(buffer);

            console.log(`[记恶 RAG] 📤 导出数据库成功: ${safeName}`);
        } catch (e) {
            console.error(`[记恶 RAG] Export Error: ${e.message}`);
            // 只有当 Header 还没发出去时才发送 500，防止二次报错
            if (!res.headersSent) res.status(500).send(e.message);
        }
    });

    // ==========================================
    // 🟢 新增：检查数据库是否存在 (用于导入前的确认)
    // ==========================================
    router.post("/check_collection_exists", (req, res) => {
        const { collectionId } = req.body;
        const safeName = String(collectionId).replace(
            /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
            "_",
        );
        // 空名/纯点号名会指向向量根目录本身或其上级,导入覆盖会删掉整个目录:直接拒绝
        if (!safeName || /^\.+$/.test(safeName))
            return res
                .status(400)
                .json({ exists: false, success: false, message: badLibNameError(collectionId).message });
        const collectionPath = resolveWithin(VECTOR_ROOT, safeName);

        res.json({ exists: fs.existsSync(collectionPath) });
    });

    // ==========================================
    // 🟢 新增：一键导入 (上传 ZIP)
    // ==========================================
    router.post("/import_collection", async (req, res) => {
        const { collectionId, zipData, force } = req.body; // zipData 是 base64 字符串

        if (!collectionId || !zipData)
            return res.status(400).send("Missing data");

        const safeName = String(collectionId).replace(
            /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
            "_",
        );
        // 覆盖导入会先删目标目录:空名/纯点号名(指向向量根目录本身或其上级)一律拒绝
        if (!safeName || /^\.+$/.test(safeName))
            return res.status(400).json({
                success: false,
                reason: "bad_name",
                message: badLibNameError(collectionId).message,
            });
        const collectionPath = resolveWithin(VECTOR_ROOT, safeName);

        let tmpDir = null;
        try {
            // 1. 检查是否存在
            if (fs.existsSync(collectionPath) && !force) {
                return res.json({ success: false, reason: "exists" });
            }

            // 2. 处理 Base64 并解压
            // 去掉 Data URI 前缀 (如 "data:application/zip;base64,")
            const base64Data = zipData.replace(/^data:.+;base64,/, "");
            const buffer = Buffer.from(base64Data, "base64");

            // 先解压到向量根目录之外的临时目录,核对维度通过后再替换旧库;
            // 不通过时旧库原样保留
            fs.mkdirSync(IMPORT_TMP_ROOT, { recursive: true });
            tmpDir = resolveWithin(IMPORT_TMP_ROOT, `${safeName}_${Date.now()}`);
            const zip = new AdmZip(buffer);
            zip.extractAllTo(tmpDir, true); // true = overwrite

            let importedMeta = embedIdentity.readMeta(tmpDir);
            let metaFromBackfill = false;
            if (!importedMeta) {
                try {
                    const idxJson = JSON.parse(
                        fs.readFileSync(path.join(tmpDir, "index.json"), "utf8"),
                    );
                    importedMeta = embedIdentity.backfillFromItems(idxJson.items || []);
                    metaFromBackfill = !!importedMeta;
                } catch (e) {
                    importedMeta = null;
                }
            }

            const expect = req.body.expect || {};
            const probeCfg =
                req.body.apiConfig && req.body.apiConfig.key ? req.body.apiConfig : null;
            const guardOn = resolveGuardPrefs(req.body?.guardConfig).embed_guard_enabled;
            let expectedDim = lookupKnownDim(
                expect.url || probeCfg?.url,
                expect.model || probeCfg?.model,
            );
            let probeWarning = null;
            // 进程启动后还没做过任何嵌入时当前维度未知:嵌入一次探针文本确认,失败则按原样导入并告警
            if (!expectedDim && guardOn && probeCfg && importedMeta && importedMeta.dim) {
                try {
                    const pv = await probeVectorFor(probeCfg);
                    expectedDim = Array.isArray(pv) && pv.length ? pv.length : null;
                } catch (probeErr) {
                    probeWarning = `探针嵌入失败(${probeErr.category || "unknown"})`;
                }
            }
            let warning = null;
            if (importedMeta && importedMeta.dim && expectedDim && !guardOn) {
                if (importedMeta.dim !== expectedDim)
                    warning = `导入包为 ${importedMeta.dim} 维,当前嵌入模型为 ${expectedDim} 维;身份守卫已关闭,已照常导入`;
            } else if (importedMeta && importedMeta.dim && expectedDim) {
                if (importedMeta.dim !== expectedDim) {
                    fs.rmSync(tmpDir, { recursive: true, force: true });
                    tmpDir = null;
                    console.warn(
                        `[记恶 身份] 🚫 拒绝导入 ${safeName}:包内维度 ${importedMeta.dim} ≠ 当前模型维度 ${expectedDim}`,
                    );
                    return res.json({
                        success: false,
                        reason: "dim_mismatch",
                        message: `导入包的向量维度为 ${importedMeta.dim},当前嵌入模型为 ${expectedDim} 维,已拒绝导入(旧库未改动)`,
                        lib_dim: importedMeta.dim,
                        expected_dim: expectedDim,
                    });
                }
            } else if (importedMeta && importedMeta.dim && !expectedDim) {
                warning = `无法确认当前嵌入模型的维度${probeWarning ? `(${probeWarning})` : ""},已按原样导入(包内 ${importedMeta.dim} 维)`;
            }
            // 同维度但导入包记录的模型名与当前不同:用探针核对。另一模型写的库查询时会被整库跳过,
            // 必须在导入时说清楚;核实为同一模型时记成别名,查询时不再需要探针
            let aliasToRecord = null;
            if (
                guardOn &&
                probeCfg &&
                importedMeta &&
                !importedMeta.mixed &&
                importedMeta.dim &&
                (!expectedDim || importedMeta.dim === expectedDim) &&
                embedIdentity.needsProbe(importedMeta, probeCfg.model)
            ) {
                let cos = null;
                let probeErr = null;
                try {
                    cos = embedIdentity.cosine(importedMeta.probe.vector, await probeVectorFor(probeCfg));
                } catch (pe) {
                    probeErr = pe?.category || "unknown";
                }
                if (cos !== null && cos > embedIdentity.PROBE_ALIAS_COSINE) {
                    aliasToRecord = probeCfg.model;
                } else if (cos !== null) {
                    warning = `导入包由嵌入模型 ${importedMeta.model} 写入,与当前模型 ${probeCfg.model} 不同(探针余弦 ${Number(cos.toFixed(4))}),查询时该库会被跳过,请导入后用当前模型重建`;
                } else {
                    warning = `导入包记录的嵌入模型 ${importedMeta.model} 与当前模型 ${probeCfg.model} 名称不同,探针不可用(${probeErr})未能核对,查询时可能被跳过`;
                }
            }
            if (importedMeta && importedMeta.mixed)
                warning = "导入包内向量维度不一致:查询时只用与当前模型同维度的条目,建议导入后完整重建";

            if (fs.existsSync(collectionPath)) {
                // 强制覆盖：先删除旧文件夹
                fs.rmSync(collectionPath, { recursive: true, force: true });
            }
            try {
                fs.renameSync(tmpDir, collectionPath);
            } catch (mvErr) {
                fs.cpSync(tmpDir, collectionPath, { recursive: true });
                fs.rmSync(tmpDir, { recursive: true, force: true });
            }
            tmpDir = null;
            if (importedMeta && metaFromBackfill) {
                embedIdentity.writeMetaAtomic(collectionPath, importedMeta, {
                    overwrite: false,
                });
            }
            if (importedMeta && aliasToRecord) {
                try {
                    embedIdentity.writeMetaAtomic(
                        collectionPath,
                        embedIdentity.applyWriteModel(importedMeta, aliasToRecord, { action: "alias" }),
                        { overwrite: true },
                    );
                } catch (aliasErr) {
                    console.warn(`[记恶 身份] 导入库 ${safeName} 记录模型别名失败: ${aliasErr.message}`);
                }
            }

            // 3. 强制清除可能存在的内存缓存，确保下次读取是新的
            if (activeIndexes.has(safeName)) activeIndexes.delete(safeName);
            forgetLib(safeName);

            console.log(`[记恶 RAG] 📥 导入数据库成功: ${safeName}`);
            res.json({ success: true, ...(warning ? { warning } : {}) });
        } catch (e) {
            console.error(`[记恶 RAG] Import Error: ${e.message}`);
            if (tmpDir) {
                try {
                    fs.rmSync(tmpDir, { recursive: true, force: true });
                } catch (_) {}
            }
            if (!res.headersSent) res.status(isBadName(e) ? 400 : 500).send(e.message);
        }
    });

    router.post("/merge", async (req, res) => {
        const { sourceIds, targetId } = req.body;

        if (!sourceIds || !Array.isArray(sourceIds) || sourceIds.length === 0) {
            return res.status(400).send("No source collections provided");
        }
        if (!targetId) {
            return res.status(400).send("Target collection ID is required");
        }

        const safeTargetName = String(targetId).replace(
            /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
            "_",
        );

        console.log(`[记恶 Merge] 🚀 开始合并任务 (深度读取模式)`);
        console.log(`   - 来源: ${sourceIds.join(", ")}`);
        console.log(`   - 目标: ${safeTargetName}`);

        // 目标与来源库名都要过校验(目标目录会被创建/写入)
        try {
            toSafeLibName(targetId);
            for (const srcId of sourceIds) toSafeLibName(srcId);
        } catch (nameErr) {
            return res.status(400).send(nameErr.message);
        }

        resolveGuardPrefs(req.body?.guardConfig);
        try {
            await runInQueue(safeTargetName, async () => {
                // 0. 维度预检:源库之间、源库与非空目标库之间维度不一致则整单拒绝,一条都不写
                const dimByLib = {};
                const modelsSeen = new Set();
                const hostsSeen = new Set();
                // 参与合并的身份(来源库 + 非空目标库),合并后据此判断模型是否一致
                const identityMetas = [];
                for (const srcId of sourceIds) {
                    const srcSafe = toSafeName(srcId);
                    const srcIdx = await getIndex(srcId, false);
                    if (!srcIdx) continue;
                    const d = await currentLibDim(srcSafe, srcIdx);
                    if (d) dimByLib[srcId] = d;
                    const m = libMeta.get(srcSafe);
                    modelsSeen.add(m && !embedIdentity.isUnknownModel(m.model) ? m.model : "unknown");
                    hostsSeen.add(m?.host || "");
                    identityMetas.push(m || { model: "unknown" });
                    if (m?.mixed) dimByLib[`${srcId}(混维)`] = -1;
                }
                const existingTarget = await getIndex(safeTargetName, false);
                let targetItemCount = 0;
                if (existingTarget) {
                    targetItemCount = (await existingTarget.listItems()).length;
                    if (targetItemCount > 0) {
                        const d = await currentLibDim(safeTargetName, existingTarget);
                        if (d) dimByLib[`${safeTargetName}(目标)`] = d;
                        const m = libMeta.get(safeTargetName);
                        modelsSeen.add(m && !embedIdentity.isUnknownModel(m.model) ? m.model : "unknown");
                        hostsSeen.add(m?.host || "");
                        identityMetas.push(m || { model: "unknown" });
                    }
                }
                const distinctDims = new Set(Object.values(dimByLib));
                if (distinctDims.size > 1 && guardPrefs.embed_guard_enabled) {
                    const detail = Object.entries(dimByLib)
                        .map(([k, v]) => `${k}=${v < 0 ? "混维" : v}`)
                        .join(", ");
                    const err = new Error(`合并被拒绝:各库向量维度不一致(${detail})`);
                    err.category = "dim_mismatch";
                    throw err;
                }
                const mergeDim = distinctDims.size === 1 ? [...distinctDims][0] : null;

                // 1. 初始化目标库
                const targetIndex = await getIndex(safeTargetName, true);

                let successCount = 0;
                let failCount = 0;

                // 2. 遍历所有来源库
                for (const srcId of sourceIds) {
                    try {
                        // 获取源库的文件夹路径
                        const safeSrcName = String(srcId).replace(
                            /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
                            "_",
                        );
                        const srcFolderPath = path.join(
                            VECTOR_ROOT,
                            safeSrcName,
                        );

                        console.log(`[记恶 Merge] 正在处理源库: ${srcId} ...`);

                        // 加载索引以获取 ID 列表和 Vector
                        const sourceIndex = await getIndex(srcId, false);
                        if (!sourceIndex) {
                            console.warn(
                                `[记恶 Merge] ⚠️ 源库不存在，跳过: ${srcId}`,
                            );
                            continue;
                        }

                        const items = await sourceIndex.listItems();

                        // 3. 搬运条目 (这是核心修改部分)
                        for (const item of items) {
                            try {
                                // A. 构建源文件的物理路径
                                // vectra 通常用 item.id + ".json"
                                const fileName =
                                    item.metadataFile || `${item.id}.json`;
                                const filePath = path.join(
                                    srcFolderPath,
                                    fileName,
                                );

                                // B. 🔥 核心修复：必须从磁盘读取完整内容！
                                if (!fs.existsSync(filePath)) {
                                    console.warn(
                                        `[记恶 Merge] ❌ 丢失物理文件: ${fileName}`,
                                    );
                                    failCount++;
                                    continue;
                                }

                                const fileContent = await fs.promises.readFile(
                                    filePath,
                                    "utf-8",
                                );
                                const fullData = JSON.parse(fileContent);

                                // C. 提取完整 Metadata (兼容数据结构)
                                // 有些版本数据直接在 root，有些在 metadata 字段下
                                const originalMetadata =
                                    fullData.metadata || fullData;

                                // D. 准备新的 Metadata
                                const newMetadata = {
                                    ...originalMetadata, // 这里面包含了 text, timestamp, tags 等所有数据
                                    _merge_source: srcId,
                                    _merged_at: Date.now(),
                                };

                                if (
                                    mergeDim &&
                                    (!Array.isArray(item.vector) ||
                                        item.vector.length !== mergeDim)
                                ) {
                                    failCount++;
                                    continue;
                                }

                                // E. 插入到目标库 (让 vectra 生成新 UUID)
                                await targetIndex.insertItem({
                                    vector: item.vector, // 向量可以直接从索引取，这个没问题
                                    metadata: newMetadata,
                                });

                                successCount++;
                            } catch (readErr) {
                                console.error(
                                    `[记恶 Merge] 读取/写入单条失败 (${item.id}): ${readErr.message}`,
                                );
                                failCount++;
                            }
                        }
                    } catch (libErr) {
                        console.error(
                            `[记恶 Merge] 处理源库 ${srcId} 异常: ${libErr.message}`,
                        );
                    }
                }

                console.log(
                    `[记恶 Merge] ✅ 合并完成! 成功: ${successCount}, 失败: ${failCount}`,
                );

                let mergeWarning = null;
                if (successCount > 0) {
                    // 维度按合并后目标库的实际条目统计(守卫关闭时可能混维);模型身份按来源库核对:
                    // 模型名不同的来源用探针核实,核实不了或确属不同模型时标混模型(查询告警不跳过)
                    const oldMeta = libMeta.get(safeTargetName);
                    let dimSummary = null;
                    try {
                        dimSummary = embedIdentity.summarizeDims(await targetIndex.listItems());
                    } catch (_) {}
                    const ident = embedIdentity.mergeModelIdentity(identityMetas);
                    const isMixedDims = !!(dimSummary && dimSummary.dims.length > 1);
                    const nextMeta = {
                        model: ident.model,
                        dim: dimSummary?.dim ?? mergeDim,
                        host: hostsSeen.size === 1 ? [...hostsSeen][0] : "",
                        created_at: targetItemCount > 0 ? oldMeta?.created_at : undefined,
                        updated_at: new Date().toISOString(),
                        ...(ident.unknown
                            ? { backfilled: true }
                            : { models: ident.models, aliases: ident.aliases, probe: ident.probe }),
                        ...(ident.mixedModel ? { mixed_model: true } : {}),
                        ...(isMixedDims ? { mixed: true, dims: dimSummary.dims } : {}),
                    };
                    const { error } = writeLibMetaSafe(safeTargetName, nextMeta);
                    const notes = [];
                    if (isMixedDims)
                        notes.push(`合并后库内混维(${dimSummary.dims.join("/")}),查询只用与当前模型同维度的条目,建议完整重建`);
                    if (ident.mixedModel)
                        notes.push("来源库由不同嵌入模型写入(或无法用探针核实),合并后的库已标为混模型,需用当前模型重建");
                    if (error) notes.push(`身份文件写入失败: ${error}`);
                    if (notes.length) {
                        mergeWarning = notes.join(";");
                        console.warn(`[记恶 Merge] ${safeTargetName}: ${mergeWarning}`);
                    }
                }

                res.json({
                    success: true,
                    targetId: safeTargetName,
                    stats: { success: successCount, failed: failCount },
                    ...(mergeWarning ? { warning: mergeWarning } : {}),
                });
            });
        } catch (err) {
            console.error(`[记恶 Merge] Critical Error: ${err.message}`);
            if (!res.headersSent)
                res.status(err.category === "dim_mismatch" ? 400 : 500).send(err.message);
        }
    });

    router.post("/rebuild_collection", async (req, res) => {
        const { collectionId, apiConfig } = req.body;

        if (!collectionId) return res.status(400).send("Missing collectionId");
        // 校验 API 配置
        if (!apiConfig || !apiConfig.key)
            return res.status(400).send("Missing API Config");

        const safeName = String(collectionId).replace(
            /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
            "_",
        );

        console.log(`[记恶 Rebuild] 🚀 开始重建库: ${safeName}`);
        if (!safeName || /^\.+$/.test(safeName))
            return res.status(400).json({
                success: false,
                message: badLibNameError(collectionId).message,
                category: "bad_name",
            });

        resolveGuardPrefs(req.body?.guardConfig);
        try {
            await runInQueue(safeName, async () => {
                const targetIndex = await getIndex(safeName, false); // 必须存在
                if (!targetIndex) {
                    throw new Error("Collection not found");
                }

                const items = await targetIndex.listItems();
                const folderPath = resolveWithin(VECTOR_ROOT, safeName);

                let successCount = 0;
                let failCount = 0;
                // 孤儿条目(元数据文件缺失/无正文)无法重建,计入失败但不阻塞身份定稿
                let orphanCount = 0;
                // 最后一次失败的类别与简短原因(已脱敏),随响应回传供前端写事故
                let lastError = null;
                // 本路由就是换模型的入口,豁免写入维度拒绝;结束后按结果更新身份
                const oldMeta = libMeta.get(safeName) || null;
                let newDim = null;
                let halted = null;

                // 遍历所有条目
                for (const item of items) {
                    try {
                        // 1. 读取物理文件获取文本
                        const fileName = item.metadataFile || `${item.id}.json`;
                        const filePath = path.join(folderPath, fileName);

                        if (!fs.existsSync(filePath)) {
                            console.warn(
                                `[记恶 Rebuild] ❌ 文件丢失: ${fileName}`,
                            );
                            failCount++;
                            orphanCount++;
                            lastError = { category: "orphan", message: "条目元数据文件缺失,无法重建" };
                            continue;
                        }

                        const fileContent = await fs.promises.readFile(
                            filePath,
                            "utf-8",
                        );
                        const fullData = JSON.parse(fileContent);
                        // 兼容元数据位置
                        const meta = fullData.metadata || fullData;
                        const text = meta.text;

                        if (!text) {
                            console.warn(
                                `[记恶 Rebuild] ⚠️ 条目无文本，跳过: ${item.id}`,
                            );
                            failCount++;
                            orphanCount++;
                            lastError = { category: "orphan", message: "条目无正文,无法重建" };
                            continue;
                        }

                        // 2. 重新向量化 (调用 OpenAI/DeepSeek)
                        // 注意：这里是串行的，速度较慢，但安全
                        const newVector = await getEmbedding(text, apiConfig);
                        if (newDim === null) newDim = newVector.length;

                        // 3. 更新数据库
                        // Vectra 没有原地的 update，我们需要：先删 -> 后加
                        // 为了保留原来的 ID 引用（如果有外部依赖），理想情况是保留 ID。
                        // 但 RAG 系统通常只依赖内容，生成新 ID 也是安全的。
                        // 为了稳妥，我们采用“删除旧条目 -> 插入新条目”

                        // A. 删除旧的
                        await targetIndex.deleteItem(item.id);
                        // 同时删除旧物理文件（因为 insertItem 会生成新的）
                        if (fs.existsSync(filePath)) fs.unlinkSync(filePath);

                        // B. 插入新的 (携带旧的 metadata)
                        await targetIndex.insertItem({
                            vector: newVector,
                            metadata: meta, // 包含 timestamp, index, batch_id, tags 等
                        });

                        successCount++;

                        // 简单的后端日志进度
                        if (successCount % 5 === 0)
                            console.log(
                                `[记恶 Rebuild] ${safeName}: ${successCount}/${items.length}`,
                            );
                    } catch (err) {
                        console.error(
                            `[记恶 Rebuild] 单条失败 (${item.id}) [${err.category || "unknown"}]: ${err.message}`,
                        );
                        failCount++;
                        lastError = {
                            category: err.category || "unknown",
                            message: redactAll(String(err.message || ""), apiConfig?.key).slice(0, 160),
                        };
                        // 凭据不可用时剩余条目必然同样失败,停下保留旧向量
                        if (
                            err.category === "cooldown" ||
                            COOLDOWN_CATEGORIES.has(err.category)
                        ) {
                            halted = { category: err.category, until: err.until || null };
                            console.warn(
                                `[记恶 Rebuild] ⏸️ 嵌入凭据不可用(${err.category}),停止重建,未处理条目保留旧向量`,
                            );
                            break;
                        }
                    }
                }

                console.log(
                    `[记恶 Rebuild] ✅ 库 ${safeName} 重建完毕. 成功: ${successCount}, 失败: ${failCount}`,
                );

                const notes = [];
                // 孤儿条目不计入阻塞身份定稿的失败
                const processedAll = !halted && failCount - orphanCount === 0;
                const newModel = apiConfig?.model || "unknown";
                if (successCount > 0 && newDim) {
                    // 重建后库内的真实维度分布(孤儿条目或未处理条目可能仍是旧维度)
                    let dimSummary = null;
                    try {
                        dimSummary = embedIdentity.summarizeDims(await targetIndex.listItems());
                    } catch (_) {}
                    const stillMixedDims = !!(dimSummary && dimSummary.dims.length > 1);
                    if (processedAll) {
                        try {
                            const { warning: idWarn } = await createLibIdentity(
                                safeName,
                                newDim,
                                apiConfig,
                                {
                                    createdAt: oldMeta?.created_at || null,
                                    mixed: stillMixedDims,
                                    dims: stillMixedDims ? dimSummary.dims : null,
                                },
                            );
                            if (idWarn) notes.push(idWarn);
                        } catch (idErr) {
                            notes.push(`身份文件写入失败: ${idErr.message}`);
                        }
                        if (stillMixedDims)
                            notes.push(
                                `库内仍有无法重建的旧维度孤儿条目(维度 ${dimSummary.dims.join("/")}),查询只用与当前模型同维度的条目`,
                            );
                    } else if (stillMixedDims || (oldMeta && oldMeta.dim && oldMeta.dim !== newDim)) {
                        // 部分重建且新旧维度不同:记新维度并标混维;查询只用同维度条目,写入接受库内已有维度
                        const mixedDims = stillMixedDims
                            ? dimSummary.dims
                            : [...new Set([oldMeta?.dim, newDim].filter(Boolean))];
                        const { error } = writeLibMetaSafe(safeName, {
                            ...(oldMeta || {}),
                            model: newModel,
                            dim: newDim,
                            host: hostOf(apiConfig?.url || ""),
                            probe: undefined,
                            backfilled: false,
                            models: [...(oldMeta?.models || [oldMeta?.model]), newModel],
                            mixed: mixedDims.length > 1,
                            dims: mixedDims,
                            updated_at: new Date().toISOString(),
                        });
                        notes.push(
                            `重建未完成且新旧维度不同(旧 ${oldMeta?.dim ?? "未知"} / 新 ${newDim}),库内已混维:查询只用与当前模型同维度的条目,请修复后完整重建一次${error ? `(身份文件写入失败: ${error})` : ""}`,
                        );
                    } else if (
                        oldMeta &&
                        !embedIdentity.isUnknownModel(oldMeta.model) &&
                        !embedIdentity.isVerifiedModel(oldMeta, newModel)
                    ) {
                        // 部分重建、维度相同但模型不同:库内新旧模型的向量并存,标混模型(查询告警不跳过)
                        const { error } = writeLibMetaSafe(safeName, {
                            ...oldMeta,
                            model: newModel,
                            host: hostOf(apiConfig?.url || ""),
                            probe: undefined,
                            backfilled: false,
                            models: [...(oldMeta.models || [oldMeta.model]), newModel],
                            mixed_model: true,
                            updated_at: new Date().toISOString(),
                        });
                        notes.push(
                            `重建未完成且新旧模型不同(旧 ${oldMeta.model} / 新 ${newModel}),库已标为混模型,请修复后完整重建一次${error ? `(身份文件写入失败: ${error})` : ""}`,
                        );
                    }
                }
                if (orphanCount > 0)
                    notes.push(`${orphanCount} 条孤儿条目(元数据文件缺失或无正文)无法重建,已保留原状`);
                const warning = notes.length ? notes.join(";") : null;

                res.json({
                    success: true,
                    collectionId: safeName,
                    stats: { success: successCount, failed: failCount, orphans: orphanCount },
                    ...(halted ? { halted } : {}),
                    ...(lastError && failCount > 0 ? { last_error: lastError } : {}),
                    ...(warning ? { warning } : {}),
                });
            });
        } catch (err) {
            console.error(`[记恶 Rebuild] Error: ${err.message}`);
            // 发送 500 会导致前端 catch，包含错误信息
            if (!res.headersSent)
                res.status(isBadName(err) ? 400 : 500).json({
                    success: false,
                    message: redactAll(String(err.message || ""), apiConfig?.key),
                    category: err.category || null,
                });
        }
    });

    // API: 物理删除整个向量库文件夹 (慎用)
    router.post("/delete_collection", async (req, res) => {
        const { collectionId } = req.body;

        // 安全检查：不允许删除空名或根目录
        if (
            !collectionId ||
            typeof collectionId !== "string" ||
            collectionId.trim() === "" ||
            collectionId.includes("..") ||
            collectionId.includes("/") ||
            collectionId.includes("\\")
        ) {
            return res.status(400).send("Invalid or unsafe collectionId");
        }
        // 纯点号名(如 ".")清洗后指向向量根目录本身:删除会清掉全部库
        let deleteDir;
        try {
            ({ dir: deleteDir } = libDirOf(collectionId));
        } catch (nameErr) {
            return res.status(400).send(nameErr.message);
        }

        try {
            // 1. 先从内存缓存中移除
            if (activeIndexes.has(collectionId)) {
                activeIndexes.delete(collectionId);
            }
            if (writeQueues.has(collectionId)) {
                writeQueues.delete(collectionId);
            }

            // 2. 构建路径
            const safeName = String(collectionId).replace(
                /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
                "_",
            );
            const collectionPath = deleteDir;

            activeIndexes.delete(safeName);
            forgetLib(safeName);

            // 3. 检查是否存在
            if (!fs.existsSync(collectionPath)) {
                return res.json({
                    success: true,
                    message: "Folder did not exist",
                });
            }

            // 4. 物理删除 (递归)
            // Node.js 14.14+ 支持 { recursive: true }
            fs.rmSync(collectionPath, { recursive: true, force: true });

            // 🌟 移除了强制删除 BM25 库的代码，实现两库分离独立删除

            console.log(`[记恶 RAG] 🗑️ 向量数据库已物理删除: ${collectionId}`);
            res.json({ success: true });
        } catch (err) {
            console.error(
                `[记恶 RAG] Delete Collection Error: ${err.message}`,
            );
            res.status(500).send(err.message);
        }
    });

    router.post("/delete_batch", async (req, res) => {
        const { collectionId, batch_id } = req.body;
        if (collectionId) {
            try {
                libDirOf(collectionId);
            } catch (nameErr) {
                return res.status(400).send(nameErr.message);
            }
        }

        // 使用队列包装，确保安全;异步处理函数里的异常必须接住,否则未处理的 rejection 会让酒馆进程退出
        try {
        await runInQueue(collectionId, async () => {
            if (!collectionId || batch_id === undefined) {
                // 注意：这里是在 async 回调里，不能直接 return res
                // 必须抛出错误让 runInQueue 的 catch 捕获，或者在这里发送响应
                res.status(400).send("Missing collectionId or batch_id");
                return;
            }

            const targetIndex = await getIndex(collectionId);

            // 1. 强制重新加载，确保拿到磁盘最新状态
            // (LocalIndex 有时会缓存旧数据，虽然我们加了 activeIndexes，但为了保险起见，listItems 是安全的)
            const allItems = await targetIndex.listItems();

            // 2. 筛选目标 (严格字符串比对)
            // 注意：一定要做 String 转换，防止 json 里是数字而参数是字符串导致漏选
            const targets = allItems.filter(
                (item) =>
                    item.metadata &&
                    String(item.metadata.batch_id) === String(batch_id),
            );

            if (targets.length === 0) {
                console.log(
                    `[记恶 RAG] Batch ${batch_id} 无旧数据，无需删除。`,
                );
                // audit 修(#10):向量条目为零 ≠ BM25 干净 —— 向量化整批失败时
                // BM25 里可能躺着 slice_ 兜底 id 幽灵,按批扫一遍再走
                await bm25Engine
                    .deleteByBatchId(collectionId, batch_id)
                    .catch((e) => console.error(e));
                res.json({ success: true, count: 0 });
                return;
            }

            console.log(
                `[记恶 RAG] 🔍 发现 Batch ${batch_id} 待删除条目: ${targets.length} 个`,
            );

            // =========================================================
            // 🔥 核心修复：预先构建“死刑名单” (Deletion Plan)
            // 防止在删除过程中 item 对象属性丢失或索引状态改变
            // =========================================================
            const deletionPlan = targets.map((item) => {
                // 构建绝对路径
                // 假设 collectionId 本身就是文件夹名（经过 safeName 处理）
                const safeName = String(collectionId).replace(
                    /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
                    "_",
                );
                const collectionPath = path.join(VECTOR_ROOT, safeName);

                return {
                    id: item.id,
                    // 确保拿到 metadataFile，如果不存在则为 null
                    filePath: item.metadataFile
                        ? path.join(collectionPath, item.metadataFile)
                        : null,
                };
            });

            // =========================================================
            // 3. 执行处决 (Execute Deletion)
            // =========================================================
            let deletedCount = 0;
            let physicalDeleteCount = 0;

            for (const plan of deletionPlan) {
                try {
                    // A. 逻辑删除 (从 index.json 移除)
                    await targetIndex.deleteItem(plan.id);
                    deletedCount++;

                    // B. 物理删除 (从磁盘移除 .json)
                    if (plan.filePath) {
                        if (fs.existsSync(plan.filePath)) {
                            fs.unlinkSync(plan.filePath);
                            physicalDeleteCount++;
                            // console.log(`[记恶] 🗑️ 文件已删: ${path.basename(plan.filePath)}`);
                        } else {
                            // 文件不存在可能是已经被删了，或者路径不对，打印个警告以便调试
                            console.warn(
                                `[记恶] ⚠️ 文件未找到 (跳过): ${plan.filePath}`,
                            );
                        }
                    }
                } catch (err) {
                    console.error(
                        `[记恶] 删除单条失败 (ID: ${plan.id}): ${err.message}`,
                    );
                }
            }

            const idsToDelete = deletionPlan.map((p) => p.id);
            // audit 修(#10 幽灵切片):向量化失败的切片在 BM25 里是 slice_{unique_id}
            // 兜底 id,GUID 名单永远删不到 —— 把兜底 id 一并列入(不存在则 no-op)
            for (const t of targets) {
                const mi = t?.metadata?.index;
                if (mi !== undefined && mi !== null)
                    idsToDelete.push(`slice_${mi}`);
            }
            if (idsToDelete.length > 0) {
                // 加 catch 防止由于 BM25 没数据报错影响主流程
                await bm25Engine
                    .deleteDocuments(collectionId, idsToDelete)
                    .catch((e) => console.error(e));
            }
            // 再按批扫一遍,兜住"部分切片向量从未入库"的混合场景
            await bm25Engine
                .deleteByBatchId(collectionId, batch_id)
                .catch((e) => console.error(e));

            console.log(
                `[记恶 RAG] 🧹 Batch ${batch_id} 清理完毕: 索引删除了 ${deletedCount} 个, 物理文件删除了 ${physicalDeleteCount} 个`,
            );

            // 4. 响应前端
            res.json({
                success: true,
                count: deletedCount,
                physicalCount: physicalDeleteCount,
            });
        });
        } catch (err) {
            console.error(`[记恶 RAG] 按批删除失败: ${err.message}`);
            if (!res.headersSent) res.status(isBadName(err) ? 400 : 500).send(err.message);
        }
    });

    router.post("/delete", async (req, res) => {
        // keepBm25:true =「仅删除向量文件」,关键词库里这一段留着(2026-11-28)
        const { collectionId, index, keepBm25 } = req.body;
        if (collectionId) {
            try {
                libDirOf(collectionId);
            } catch (nameErr) {
                return res.status(400).send(nameErr.message);
            }
        }

        try {
        await runInQueue(collectionId, async () => {
            if (!collectionId || index === undefined) {
                res.status(400).send("Missing collectionId or index");
                return;
            }

            console.log(
                `[记恶 RAG] 收到删除请求: Collection=${collectionId}, Index=${index}`,
            );

            const targetIndex = await getIndex(collectionId);
            const allItems = await targetIndex.listItems();

            // 1. 筛选目标
            const targets = allItems.filter(
                (item) =>
                    item.metadata &&
                    String(item.metadata.index) === String(index),
            );

            if (targets.length === 0) {
                console.log(
                    `[记恶 RAG] 未找到 Index ${index} 的记录，跳过删除。`,
                );
                // audit 修(#10):向量条目缺失时 BM25 可能有 slice_ 兜底 id 幽灵
                if (!keepBm25) {
                    await bm25Engine
                        .deleteDocuments(collectionId, [`slice_${index}`])
                        .catch((e) => console.error(e));
                }
                res.json({ success: true, count: 0 });
                return;
            }

            // 2. 构建“死刑名单” (Deletion Plan)
            const safeName = String(collectionId).replace(
                /[^a-zA-Z0-9@\-\._\u4e00-\u9fa5]/g,
                "_",
            );
            const collectionPath = path.join(VECTOR_ROOT, safeName);

            const deletionPlan = targets.map((item) => ({
                id: item.id,
                filePath: item.metadataFile
                    ? path.join(collectionPath, item.metadataFile)
                    : null,
            }));

            // 3. 执行删除
            let deletedCount = 0;
            let physicalDeleteCount = 0;

            for (const plan of deletionPlan) {
                try {
                    // A. 逻辑删除
                    await targetIndex.deleteItem(plan.id);
                    deletedCount++;

                    // B. 物理删除
                    if (plan.filePath) {
                        if (fs.existsSync(plan.filePath)) {
                            fs.unlinkSync(plan.filePath);
                            physicalDeleteCount++;
                            // console.log(`[记恶] 🗑️ 单条物理文件已删: ${path.basename(plan.filePath)}`);
                        }
                    }
                } catch (e) {
                    console.warn(`[记恶 RAG] 单条删除异常: ${e.message}`);
                }
            }

            const idsToDelete = deletionPlan.map((p) => p.id);
            // audit 修(#10):附带 slice_ 兜底 id(不存在则 no-op)
            idsToDelete.push(`slice_${index}`);
            if (idsToDelete.length > 0 && !keepBm25) {
                await bm25Engine
                    .deleteDocuments(collectionId, idsToDelete)
                    .catch((e) => console.error(e));
            }

            console.log(
                `[记恶 RAG] ✅ Index ${index} 删除完成: 索引-${deletedCount}, 文件-${physicalDeleteCount}`,
            );
            res.json({
                success: true,
                count: deletedCount,
                physicalCount: physicalDeleteCount,
            });
        });
        } catch (err) {
            console.error(`[记恶 RAG] 单条删除失败: ${err.message}`);
            if (!res.headersSent) res.status(isBadName(err) ? 400 : 500).send(err.message);
        }
    });

    router.post("/proxy/forward", async (req, res) => {
        const { targetUrl, method, headers, body, isStream } = req.body;
        if (!targetUrl)
            return res.status(400).json({ error: "Missing targetUrl" });

        try {
            // 日志里遮掉网址里的密钥参数(谷歌官方地址带 ?key=…)和代理地址里的账号密码(2026-11-28)
            const maskUrl = (u) =>
                String(u || "")
                    .replace(/([?&](?:key|api_key|apikey|access_token|token)=)[^&#]*/gi, "$1***")
                    .replace(/\/\/[^/@\s]+@/g, "//***@");
            console.log(
                `[记恶 Proxy] 🌐 转发 -> ${method || "GET"} ${maskUrl(targetUrl)}`,
            );
            const fetchOptions = {
                method: method || "GET",
                headers: headers || {},
            };
            if (body)
                fetchOptions.body =
                    typeof body === "string" ? body : JSON.stringify(body);

            // =========================================================
            // ✨ 核心修改：根据 ST 的配置智能判断是否挂载代理
            // =========================================================
            let useProxy = false;

            if (stProxyConfig.enabled && stProxyConfig.url) {
                useProxy = true;
                // 检查是否在 bypass (直连) 豁免名单中
                for (const bypassUrl of stProxyConfig.bypass) {
                    if (targetUrl.includes(bypassUrl)) {
                        useProxy = false;
                        break;
                    }
                }
            }

            if (useProxy) {
                // 挂载 ST 配置的动态代理
                fetchOptions.dispatcher = new ProxyAgent(stProxyConfig.url);
                console.log(
                    `[记恶 Proxy] 🛡️ 正在使用代理转发: ${maskUrl(stProxyConfig.url)}`,
                );
            } else {
                // ⚡ 不配置 dispatcher，原生走直连
                console.log(`[记恶 Proxy] ⚡ 正在使用直连转发 (无代理)`);
            }

            const response = await fetch(targetUrl, fetchOptions);

            if (!response.ok) {
                const errText = await response.text();
                // 限流的等待时长交给前端的重发退避
                const retryAfter = response.headers.get("retry-after");
                if (retryAfter) res.setHeader("Retry-After", retryAfter);
                return res.status(response.status).send(errText);
            }

            // 前端的重排测试连接走这里:同主机+模型+key 请求成功即解除该凭据冷却。
            // 状态更新等大请求也走这里,没有冷却记录时不解析请求体
            if (cooldownStore.list().length > 0) {
                try {
                    const authHeader =
                        (headers && (headers.Authorization || headers.authorization)) || "";
                    const m = /^Bearer\s+(.+)$/i.exec(String(authHeader));
                    const parsedBody =
                        typeof body === "string" ? JSON.parse(body) : body || {};
                    if (m && parsedBody && parsedBody.model) {
                        const fp = fingerprint(targetUrl, parsedBody.model, m[1].trim());
                        if (cooldownStore.clear(fp) > 0)
                            console.log(`[记恶 冷却] 🔓 转发请求成功,已解除凭据 ${fp} 的冷却`);
                    }
                } catch (_) {}
            }

            if (isStream) {
                res.setHeader("Content-Type", "text/event-stream");
                res.setHeader("Cache-Control", "no-cache");
                res.setHeader("Connection", "keep-alive");
                if (response.body.pipe) {
                    response.body.pipe(res);
                } else {
                    const reader = response.body.getReader();
                    while (true) {
                        const { done, value } = await reader.read();
                        if (done) break;
                        res.write(Buffer.from(value));
                    }
                    res.end();
                }
            } else {
                const data = await response.json();
                res.json(data);
            }
        } catch (error) {
            console.error(`[记恶 Proxy] 崩溃:`, error);
            // 转发自身出错(连不上上游、超时、连接被断):状态码仍用 500 兼容旧前端,另用响应头
            // 标出底层错误码,前端据此与上游返回的 500 区分;响应体解析失败这类没有错误码的不标
            const proxyError = String(
                error?.cause?.code ||
                    error?.code ||
                    (error?.name === "TypeError" ? "FETCH_FAILED" : ""),
            );
            if (res.headersSent) return res.end();
            if (proxyError) res.setHeader("X-Grudge-Proxy-Error", proxyError);
            res.status(500).json({
                error: error.message,
                ...(proxyError ? { proxy_error: proxyError } : {}),
            });
        }
    });

    console.log("[记恶 RAG] 后端服务已启动 (支持多聊天隔离)");
}

module.exports = {
    init,
    exit: async () => {},
    info: {
        // id 是路由与数据目录的根,红线不改;name/description 仅展示
        id: "grudge-rag",
        name: "记恶 Grudge-Memory RAG",
        description: "记恶后端(Batch/Slice)",
    },
};
