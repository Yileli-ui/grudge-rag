// 向量库 embedding 身份守卫:每个库目录内放 embed_meta.json,记录写入该库的
// 模型名、维度、主机名、创建/更新时间与一条固定探针文本的向量(不记 key)。
// 约束:放在库目录内是为了随 /export_collection 整目录一起导出;vectra 与后端
// 都不 readdir 库目录内部,不会被当成条目或库。
// 混维(mixed + dims)与混模型(mixed_model)只告警、不整库跳过:查询层只让与查询
// 同维度的条目参与检索(index.js queryIndexSafe),写入只接受库内已有的维度。
// models 记录写入过该库的模型名(含未核实的),aliases 记录经探针核实为同一模型的别名。
const fs = require("fs");
const path = require("path");
const crypto = require("node:crypto");
const { StringDecoder } = require("node:string_decoder");

const META_FILE = "embed_meta.json";
const META_VERSION = 1;
// 探针文本只送嵌入接口,不进任何对话模型;改动会让已有探针全部失效
const PROBE_TEXT =
    "记恶检索身份探针:用于核对同一向量库前后是否由同一个嵌入模型写入。Embedding identity probe for vector library consistency.";
const PROBE_TEXT_ID = crypto
    .createHash("sha256")
    .update(PROBE_TEXT)
    .digest("hex")
    .slice(0, 8);
const PROBE_ALIAS_COSINE = 0.99;
const LEGACY_LIB_RE = /_legacy_3072d$/;
const MAX_LIST = 8;

function nowIso() {
    return new Date().toISOString();
}

function normModel(m) {
    return String(m ?? "").trim().toLowerCase();
}

function isUnknownModel(m) {
    const s = normModel(m);
    return !s || s === "unknown";
}

function inList(list, model) {
    const k = normModel(model);
    return !!k && Array.isArray(list) && list.some((x) => normModel(x) === k);
}

function roundVector(vec) {
    return vec.map((x) => Math.round(x * 1e6) / 1e6);
}

function cosine(a, b) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || a.length === 0)
        return null;
    let dot = 0;
    let na = 0;
    let nb = 0;
    for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    const denom = Math.sqrt(na) * Math.sqrt(nb);
    return denom > 0 ? dot / denom : null;
}

function cleanDims(list) {
    if (!Array.isArray(list)) return [];
    return [...new Set(list.map(Number).filter((d) => Number.isInteger(d) && d > 0))]
        .sort((a, b) => a - b)
        .slice(0, MAX_LIST);
}

function cleanNames(list) {
    const out = [];
    for (const m of Array.isArray(list) ? list : []) {
        const s = String(m ?? "").trim().slice(0, 200);
        if (isUnknownModel(s) || inList(out, s)) continue;
        out.push(s);
        if (out.length >= MAX_LIST) break;
    }
    return out;
}

// 只保留白名单字段,防止任何调用方把凭据字段带进文件
function sanitizeMeta(meta) {
    if (!meta || typeof meta !== "object") return null;
    const dim = Number(meta.dim);
    const out = {
        version: META_VERSION,
        model: isUnknownModel(meta.model) ? "unknown" : String(meta.model),
        dim: Number.isInteger(dim) && dim > 0 ? dim : null,
        host: String(meta.host || ""),
        created_at: meta.created_at || nowIso(),
        updated_at: meta.updated_at || meta.created_at || nowIso(),
    };
    if (
        meta.probe &&
        Array.isArray(meta.probe.vector) &&
        meta.probe.vector.length > 0 &&
        meta.probe.vector.every((x) => typeof x === "number" && Number.isFinite(x))
    ) {
        out.probe = {
            text_id: String(meta.probe.text_id || PROBE_TEXT_ID),
            vector: roundVector(meta.probe.vector),
        };
    }
    if (meta.backfilled) out.backfilled = true;
    const dims = cleanDims([...(Array.isArray(meta.dims) ? meta.dims : []), ...(meta.mixed ? [out.dim] : [])]);
    if (meta.mixed || dims.length > 1) {
        out.mixed = true;
        const all = cleanDims([...dims, out.dim]);
        if (all.length) out.dims = all;
    }
    if (meta.mixed_model) out.mixed_model = true;
    const models = cleanNames(meta.models);
    if (models.length) out.models = models;
    const aliases = cleanNames(meta.aliases);
    if (aliases.length) out.aliases = aliases;
    return out;
}

function readMeta(dir) {
    try {
        const p = path.join(dir, META_FILE);
        if (!fs.existsSync(p)) return null;
        const parsed = JSON.parse(fs.readFileSync(p, "utf8"));
        return sanitizeMeta(parsed);
    } catch (e) {
        return null;
    }
}

// 先写临时文件再 rename;overwrite=false 时已存在则不覆盖(查询路径回填与写入队列不在同一队列)
function writeMetaAtomic(dir, meta, { overwrite = true } = {}) {
    const clean = sanitizeMeta(meta);
    if (!clean) return null;
    const target = path.join(dir, META_FILE);
    if (!overwrite && fs.existsSync(target)) return readMeta(dir);
    if (!fs.existsSync(dir)) return null;
    const tmp = `${target}.${process.pid}.${Date.now()}.tmp`;
    try {
        fs.writeFileSync(tmp, JSON.stringify(clean), "utf8");
        try {
            fs.renameSync(tmp, target);
        } catch (e) {
            fs.copyFileSync(tmp, target);
        }
    } finally {
        try {
            if (fs.existsSync(tmp)) fs.unlinkSync(tmp);
        } catch (_) {}
    }
    return clean;
}

function vectorDims(items) {
    const dims = new Set();
    for (const it of items || []) {
        if (Array.isArray(it?.vector) && it.vector.length > 0) dims.add(it.vector.length);
    }
    return dims;
}

// 按条目统计维度:dim 取条数最多的维度(并列时取先出现的),dims 为库内全部维度
function summarizeDims(items) {
    const counts = new Map();
    for (const it of items || []) {
        const n = Array.isArray(it?.vector) ? it.vector.length : 0;
        if (n > 0) counts.set(n, (counts.get(n) || 0) + 1);
    }
    if (!counts.size) return null;
    let dim = null;
    for (const [d, c] of counts) if (dim === null || c > counts.get(dim)) dim = d;
    return { dim, dims: cleanDims([...counts.keys()]), counts: Object.fromEntries(counts) };
}

// 老库没有身份文件:维度按多数条目回填,模型记 unknown;库内有多种维度时标混维
function backfillFromItems(items) {
    const s = summarizeDims(items);
    if (!s) return null;
    const meta = {
        model: "unknown",
        dim: s.dim,
        host: "",
        created_at: nowIso(),
        updated_at: nowIso(),
        backfilled: true,
    };
    if (s.dims.length > 1) {
        meta.mixed = true;
        meta.dims = s.dims;
    }
    return sanitizeMeta(meta);
}

function buildMeta({
    model,
    dim,
    host,
    probeVector = null,
    createdAt = null,
    mixed = false,
    dims = null,
    mixedModel = false,
    models = null,
    aliases = null,
}) {
    const meta = {
        model,
        dim,
        host,
        created_at: createdAt || nowIso(),
        updated_at: nowIso(),
        models: Array.isArray(models) ? models : [model],
    };
    if (Array.isArray(probeVector)) meta.probe = { text_id: PROBE_TEXT_ID, vector: probeVector };
    if (mixed) meta.mixed = true;
    if (Array.isArray(dims)) meta.dims = dims;
    if (mixedModel) meta.mixed_model = true;
    if (Array.isArray(aliases)) meta.aliases = aliases;
    return sanitizeMeta(meta);
}

// 库记录的模型名或已核实的别名
function isVerifiedModel(meta, model) {
    if (!meta) return false;
    return normModel(meta.model) === normModel(model) || inList(meta.aliases, model);
}

// 查询是否要为该库计算当前模型的探针:模型名已知、不是库模型也不是已核实别名、库里有同版探针
function needsProbe(meta, queryModel) {
    if (!meta || isUnknownModel(meta.model) || isUnknownModel(queryModel)) return false;
    if (isVerifiedModel(meta, queryModel)) return false;
    return !!(meta.probe && meta.probe.text_id === PROBE_TEXT_ID);
}

// 混维库一律告警不跳过(查询层只取与查询同维度的条目);非混维库维度不符才跳过。
// 混模型库告警不跳过。模型名不同:探针余弦 > 0.99 视为同一模型只告警;≤ 0.99 且当前模型
// 从未写过该库才跳过——写过则库里有它的条目,整库跳过会让这些条目读不到。
function judgeQuery(meta, { queryDim, queryModel, probeCos = null } = {}) {
    if (!meta || !meta.dim) return { action: "ok", reason: "no_meta" };
    if (meta.mixed) return { action: "warn", reason: "mixed_dims" };
    if (Number(queryDim) !== meta.dim) return { action: "skip", reason: "dim_mismatch" };
    if (meta.mixed_model) return { action: "warn", reason: "mixed_model" };
    if (isUnknownModel(meta.model) || isUnknownModel(queryModel))
        return { action: "ok", reason: "model_unknown" };
    if (normModel(meta.model) === normModel(queryModel)) return { action: "ok", reason: "same_model" };
    if (inList(meta.aliases, queryModel)) return { action: "ok", reason: "alias_verified" };
    const wroteHere = inList(meta.models, queryModel);
    if (probeCos === null || probeCos === undefined || !Number.isFinite(probeCos))
        return {
            action: "warn",
            reason: wroteHere ? "model_in_lib_unverified" : "model_differs_no_probe",
        };
    if (probeCos > PROBE_ALIAS_COSINE) return { action: "warn", reason: "model_alias" };
    if (wroteHere) return { action: "warn", reason: "mixed_model" };
    return { action: "skip", reason: "model_mismatch" };
}

// 写入/合并/导入:库非空且维度不符拒绝;混维库只接受库内已有的维度;空库没有冲突对象,放行并重写身份
function judgeWrite(meta, vecDim, { itemCount = null } = {}) {
    if (itemCount === 0) return { action: "ok", reason: "empty_lib" };
    if (!meta || !meta.dim) return { action: "ok", reason: "no_meta" };
    const vd = Number(vecDim);
    if (meta.mixed) {
        const dims = Array.isArray(meta.dims) && meta.dims.length ? meta.dims : null;
        if (!dims || dims.includes(vd)) return { action: "ok", reason: "mixed_same_dim" };
        return { action: "reject", reason: "dim_mismatch" };
    }
    if (vd !== meta.dim) return { action: "reject", reason: "dim_mismatch" };
    return { action: "ok", reason: "same_dim" };
}

// 写入侧的模型核对只在"库记录的模型已知、且本次模型名既不是库模型、也不是别名、也没写过该库"时需要
function writeModelCheckNeeded(meta, writeModel) {
    if (!meta || isUnknownModel(meta.model) || isUnknownModel(writeModel)) return false;
    if (isVerifiedModel(meta, writeModel) || inList(meta.models, writeModel)) return false;
    return true;
}

// 写入侧结论:alias=同一模型别名;mixed_model=别的模型写进来了(照常写入,库标混模型);
// unverified=无法核对(库无探针或探针不可用),照常写入并记下模型名
function judgeWriteModel(meta, writeModel, probeCos = null) {
    if (!writeModelCheckNeeded(meta, writeModel)) return { action: "ok", reason: "known_model" };
    if (!meta.probe || meta.probe.text_id !== PROBE_TEXT_ID)
        return { action: "unverified", reason: "no_lib_probe" };
    if (probeCos === null || probeCos === undefined || !Number.isFinite(probeCos))
        return { action: "unverified", reason: "probe_unavailable" };
    if (probeCos > PROBE_ALIAS_COSINE) return { action: "alias", reason: "model_alias" };
    return { action: "mixed_model", reason: "model_mismatch" };
}

// 按写入侧结论更新身份(返回新对象,不改入参)
function applyWriteModel(meta, writeModel, verdict) {
    if (!meta || !verdict || verdict.action === "ok") return meta;
    const next = { ...meta, updated_at: nowIso() };
    next.models = cleanNames([...(meta.models || [meta.model]), writeModel]);
    if (verdict.action === "alias") next.aliases = cleanNames([...(meta.aliases || []), writeModel]);
    if (verdict.action === "mixed_model") next.mixed_model = true;
    return sanitizeMeta(next);
}

// 守卫关闭时写入了新维度:库标混维,dim 记本次写入的维度,dims 并入库内全部维度
function markMixedDims(meta, newDim) {
    if (!meta) return meta;
    const dims = cleanDims([...(meta.dims || []), meta.dim, Number(newDim)]);
    return sanitizeMeta({
        ...meta,
        dim: Number(newDim) || meta.dim,
        dims,
        mixed: dims.length > 1 || !!meta.mixed,
        updated_at: nowIso(),
    });
}

// 合并多个库的模型身份:任一来源模型未知则整体未知;模型名不同的来源用探针核实,
// 全部核实为同一模型记别名,否则标混模型(查询时告警不跳过)
function mergeModelIdentity(metas) {
    const list = (metas || []).filter(Boolean);
    if (!list.length || list.some((m) => isUnknownModel(m.model)))
        return { model: "unknown", unknown: true, probe: null, models: [], aliases: [], mixedModel: false };
    const first = list[0];
    const aliases = [...(first.aliases || [])];
    let same = !list.some((m) => m.mixed_model);
    for (const m of list.slice(1)) {
        if (isVerifiedModel(first, m.model) || isVerifiedModel(m, first.model)) {
            if (normModel(m.model) !== normModel(first.model)) aliases.push(m.model);
            continue;
        }
        const cos =
            first.probe && m.probe && first.probe.text_id === m.probe.text_id
                ? cosine(first.probe.vector, m.probe.vector)
                : null;
        if (cos !== null && cos > PROBE_ALIAS_COSINE) aliases.push(m.model);
        else same = false;
    }
    return {
        model: first.model,
        unknown: false,
        probe: first.probe || null,
        models: cleanNames(list.flatMap((m) => [m.model, ...(m.models || [])])),
        aliases: cleanNames(aliases),
        mixedModel: !same,
    };
}

function isLegacyLibName(name) {
    return LEGACY_LIB_RE.test(String(name || ""));
}

// 库名清洗规则(与 index.js、bm25_engine.js 一致)
function toSafeName(id) {
    return String(id ?? "").replace(/[^a-zA-Z0-9@\-\._一-龥]/g, "_");
}

function badLibNameError(rawName) {
    const err = new Error(
        `非法库名 ${JSON.stringify(String(rawName ?? "")).slice(0, 60)}:清洗后为空或只剩点号`,
    );
    err.status = 400;
    err.category = "bad_name";
    return err;
}

// 清洗后为空或全是点号(会指向根目录本身或其上级)的库名一律拒绝
function toSafeLibName(rawName) {
    const safeName = toSafeName(rawName);
    if (!safeName || /^\.+$/.test(safeName)) throw badLibNameError(rawName);
    return safeName;
}

// 拼出的路径解析后必须位于根目录之内且不等于根目录本身
function resolveWithin(root, name) {
    const rootAbs = path.resolve(root);
    const target = path.resolve(rootAbs, String(name ?? ""));
    const rel = path.relative(rootAbs, target);
    if (!rel || rel === ".." || rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel))
        throw badLibNameError(name);
    return target;
}

// 不加载整库、只读 index.json 开头即可判断空库与首条向量维度(大库整文件可达数十 MB)
function peekVectorDimFromJsonText(text) {
    const s = String(text || "");
    const itemsAt = s.indexOf('"items"');
    if (itemsAt < 0) return { complete: false };
    const open = s.indexOf("[", itemsAt);
    if (open < 0) return { complete: false };
    const rest = s.slice(open + 1).trimStart();
    if (rest.startsWith("]")) return { complete: true, empty: true, dim: null };
    const vAt = s.indexOf('"vector"', open);
    if (vAt < 0) return { complete: false };
    const vOpen = s.indexOf("[", vAt);
    if (vOpen < 0) return { complete: false };
    const vClose = s.indexOf("]", vOpen);
    if (vClose < 0) return { complete: false };
    const body = s.slice(vOpen + 1, vClose).trim();
    const dim = body ? body.split(",").length : 0;
    return { complete: true, empty: false, dim: dim > 0 ? dim : null };
}

function peekIndexFile(filePath, { maxBytes = 1024 * 1024, chunkBytes = 64 * 1024 } = {}) {
    let fd = null;
    try {
        fd = fs.openSync(filePath, "r");
        const decoder = new StringDecoder("utf8");
        let text = "";
        let pos = 0;
        const buf = Buffer.alloc(chunkBytes);
        while (pos < maxBytes) {
            const n = fs.readSync(fd, buf, 0, chunkBytes, pos);
            if (n <= 0) break;
            text += decoder.write(buf.subarray(0, n));
            pos += n;
            const r = peekVectorDimFromJsonText(text);
            if (r.complete) return r;
        }
        return { complete: false };
    } catch (e) {
        return { complete: false, error: e.code || e.message };
    } finally {
        if (fd !== null) {
            try {
                fs.closeSync(fd);
            } catch (_) {}
        }
    }
}

module.exports = {
    META_FILE,
    PROBE_TEXT,
    PROBE_TEXT_ID,
    PROBE_ALIAS_COSINE,
    cosine,
    normModel,
    sanitizeMeta,
    readMeta,
    writeMetaAtomic,
    vectorDims,
    summarizeDims,
    backfillFromItems,
    buildMeta,
    isVerifiedModel,
    needsProbe,
    judgeQuery,
    judgeWrite,
    writeModelCheckNeeded,
    judgeWriteModel,
    applyWriteModel,
    markMixedDims,
    mergeModelIdentity,
    isLegacyLibName,
    isUnknownModel,
    toSafeName,
    badLibNameError,
    toSafeLibName,
    resolveWithin,
    peekVectorDimFromJsonText,
    peekIndexFile,
};
