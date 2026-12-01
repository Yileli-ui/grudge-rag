// 事故日志(data/incidents.jsonl)的轮转、读取、过滤与脱敏。
// /incident 写入与 /incident/query 只读查询共用;fs 一律由调用方注入,不在模块顶层碰磁盘,
// 单测可以直接驱动。查询结果会回到浏览器里显示,所以出口处逐字段脱敏,条数有上限。

// 单份日志超过这个大小就轮转;保留当前文件加 .1 .2 .3 三代
const INCIDENT_ROTATE_BYTES = 4 * 1024 * 1024;
const INCIDENT_GENERATIONS = 3;
// 读取时每份最多取末尾这么多字节:轮转是在追加之前检查的,当前文件会略超 4MB;
// 轮转失败时文件会一直长,只取末尾保证一次查询的内存有界
const INCIDENT_READ_CAP = INCIDENT_ROTATE_BYTES + 1024 * 1024;
const QUERY_LIMIT_DEFAULT = 5;
const QUERY_LIMIT_MAX = 20;
// 与写入端的截断长度一致(index.js /incident),否则超长的聊天名永远比不上
const CHAT_MAX_LEN = 120;
const MODULE_MAX_LEN = 40;
const MASK = "***";
// extra 是前端任意传来的对象,嵌套过深的部分整体遮住,不逐层冒险
const MASK_MAX_DEPTH = 8;

// 凭据字段名(不区分大小写,整名匹配):几个通用名,或以凭据词结尾的名字
// (openai_api_key、client_secret、refresh_token 之类);prompt_tokens、monkey、cache_key 不命中
const SECRET_NAME_SRC =
    "(?:[\\w-]*?[_-])?(?:api[_-]?key|apikey|secret|password|passwd|(?:access|refresh|id|auth)[_-]?token)" +
    "|key|token|authorization|proxy-authorization|x-api-key";
const SECRET_NAME_RE = new RegExp(`^(?:${SECRET_NAME_SRC})$`, "i");
// 文本里的 JSON 字段:原样一层与被再次字符串化的一层("…" 与 \"…\");值为数字的也遮
const JSON_FIELD_RE = new RegExp(
    `("(?:${SECRET_NAME_SRC})"\\s*:\\s*)(?:"(?:[^"\\\\]|\\\\.)*"|-?\\d[\\d.eE+\\-]*)`,
    "gi",
);
const JSON_FIELD_ESCAPED_RE = new RegExp(
    `(\\\\"(?:${SECRET_NAME_SRC})\\\\"\\s*:\\s*)\\\\"[\\s\\S]*?\\\\"`,
    "gi",
);
// URL 查询串里的凭据(部分服务把 key 放在 ?key= 上)
const QUERY_PARAM_RE = /([?&](?:key|api_key|apikey|access_token|token)=)[^&\s"'#]+/gi;
// 请求头写法的 Authorization:认证方案名(Bearer、Basic 等)留着便于排查,只遮后面的凭据
const AUTH_HEADER_RE = /\b((?:proxy-)?authorization[ \t]*[:=][ \t]*)(?:([A-Za-z][\w-]*)[ \t]+)?([^\s,;"'&}]+)/gi;
// 请求头或赋值写法的其他凭据名后面那一段
const HEADER_RE = /\b((?:x-api-key|api[-_]?key)\s*[:=]\s*)(?!\*\*\*)[^\s,;"'&}]+/gi;
const BEARER_RE = /(Bearer\s+)(?!\*\*\*)[^\s"',;]+/gi;
const SK_RE = /\bsk-[A-Za-z0-9_\-]{6,}/g;
const GOOGLE_KEY_RE = /\bAIza[0-9A-Za-z_\-]{20,}/g;

function maskAuthHeader(m, head, scheme, cred) {
    // 已经遮过的(上一轮 JSON 字段或本函数)原样留着,重复脱敏结果不变
    if (cred.startsWith(MASK)) return m;
    return scheme ? `${head}${scheme} ${MASK}` : `${head}${MASK}`;
}

function maskString(s) {
    return s
        .replace(JSON_FIELD_RE, `$1"${MASK}"`)
        .replace(JSON_FIELD_ESCAPED_RE, `$1\\"${MASK}\\"`)
        .replace(QUERY_PARAM_RE, `$1${MASK}`)
        .replace(AUTH_HEADER_RE, maskAuthHeader)
        .replace(HEADER_RE, `$1${MASK}`)
        .replace(BEARER_RE, `$1${MASK}`)
        .replace(SK_RE, MASK)
        .replace(GOOGLE_KEY_RE, MASK);
}

function maskValue(value, depth) {
    if (typeof value === "string") return maskString(value);
    if (value === null || typeof value !== "object") return value;
    if (depth >= MASK_MAX_DEPTH) return MASK;
    if (Array.isArray(value)) return value.map((v) => maskValue(v, depth + 1));
    const out = {};
    for (const [k, v] of Object.entries(value)) {
        const hidden = SECRET_NAME_RE.test(String(k)) && v !== null && v !== undefined && v !== "";
        // JSON.parse 会产出自有属性 "__proto__",直接赋值会改原型,改用 defineProperty
        Object.defineProperty(out, k, {
            value: hidden ? MASK : maskValue(v, depth + 1),
            enumerable: true,
            writable: true,
            configurable: true,
        });
    }
    return out;
}

// 字符串:遮住 sk- 长串、Bearer 令牌、Authorization 头、文本里 JSON 凭据字段
// (key、api_key、token、authorization 等)的值;数组与对象:返回逐层脱敏的副本
// (凭据字段名的值整体换成三个星号),不改入参;其他类型原样返回
function maskSecrets(value) {
    return maskValue(value, 0);
}

function normalizeLimit(limit) {
    const n = Math.floor(Number(limit));
    if (limit === null || limit === undefined || !Number.isFinite(n) || n <= 0) return QUERY_LIMIT_DEFAULT;
    return Math.min(n, QUERY_LIMIT_MAX);
}

// since 取 ISO 字符串或毫秒时间戳;给了但解析不了按没给处理(结果照样脱敏、限条数)
function parseSince(since) {
    if (since === null || since === undefined || since === "") return null;
    const ms = typeof since === "number" ? since : Date.parse(String(since));
    return Number.isFinite(ms) ? ms : null;
}

function isPlainRecord(v) {
    return v !== null && typeof v === "object" && !Array.isArray(v);
}

function toItem(rec) {
    return {
        ts: typeof rec.ts === "string" ? rec.ts : null,
        module: maskSecrets(String(rec.module ?? "")),
        reason: maskSecrets(String(rec.reason ?? "")),
        chat: maskSecrets(String(rec.chat ?? "")),
        msg_id: maskSecrets(rec.msg_id ?? null),
        channel: maskSecrets(String(rec.channel ?? "")),
        model: maskSecrets(String(rec.model ?? "")),
        raw: maskSecrets(
            rec.raw === null || rec.raw === undefined
                ? ""
                : typeof rec.raw === "string"
                  ? rec.raw
                  : JSON.stringify(rec.raw),
        ),
        extra: maskSecrets(rec.extra ?? null),
    };
}

// lines:按时间先后排列的日志行(旧的在前);坏行、空行、非对象行跳过。
// chat 给了才比(按写入端同样截到 120 字再比),msgId 给了才比(数字与数字串视为相同),
// modules 为非空数组或单个模块名才比,since 给了才比(ts 早于它或无法解析的记录不要)。
// 返回新的在前、最多 limit 条(缺省 5,上限 20),只含固定字段,每个文本字段都已脱敏。
function queryIncidents(lines, { chat, msgId, modules, since, limit } = {}) {
    const list = Array.isArray(lines) ? lines : String(lines ?? "").split(/\r?\n/);
    const cap = normalizeLimit(limit);
    const chatQ = chat === null || chat === undefined ? null : String(chat).slice(0, CHAT_MAX_LEN);
    const msgQ = msgId === null || msgId === undefined || msgId === "" ? null : String(msgId);
    // 单个模块名按一项列表处理,免得传错形状时静默变成"不过滤"
    const modList = typeof modules === "string" && modules ? [modules] : modules;
    const modQ =
        Array.isArray(modList) && modList.length
            ? new Set(modList.map((m) => String(m ?? "").slice(0, MODULE_MAX_LEN)))
            : null;
    const sinceMs = parseSince(since);

    const hits = [];
    for (let i = 0; i < list.length; i++) {
        const line = typeof list[i] === "string" ? list[i].trim() : "";
        if (!line) continue;
        let rec;
        try {
            rec = JSON.parse(line);
        } catch {
            continue;
        }
        if (!isPlainRecord(rec)) continue;
        if (chatQ !== null && String(rec.chat ?? "") !== chatQ) continue;
        if (msgQ !== null && (rec.msg_id === null || rec.msg_id === undefined || String(rec.msg_id) !== msgQ))
            continue;
        if (modQ && !modQ.has(String(rec.module ?? ""))) continue;
        const tsMs = typeof rec.ts === "string" ? Date.parse(rec.ts) : NaN;
        if (sinceMs !== null && !(Number.isFinite(tsMs) && tsMs >= sinceMs)) continue;
        hits.push({ rec, tsMs: Number.isFinite(tsMs) ? tsMs : -Infinity, order: i });
    }
    // 时间倒序;同一时刻或时间缺失时按行序倒序(后写的在前)
    hits.sort((a, b) => (a.tsMs === b.tsMs ? b.order - a.order : b.tsMs > a.tsMs ? 1 : -1));
    return hits.slice(0, cap).map((h) => toItem(h.rec));
}

// 超过 maxBytes 时 .2→.3、.1→.2、当前→.1(三代都在时最旧的 .3 被覆盖)。
// 只挪到第一个空位为止:上次中途失败留下的空位先被填上,重试不会再多丢一代。
// 中途某一步失败就停下,宁可当前文件继续长,下次写入再试
function rotateIncidentLog(logPath, fsImpl, { maxBytes = INCIDENT_ROTATE_BYTES } = {}) {
    let size;
    try {
        size = fsImpl.statSync(logPath).size;
    } catch {
        return { rotated: false, reason: "missing" };
    }
    if (!(size > maxBytes)) return { rotated: false, reason: "small" };
    try {
        let free = 1;
        while (free < INCIDENT_GENERATIONS && fsImpl.existsSync(`${logPath}.${free}`)) free++;
        for (let g = free - 1; g >= 1; g--) {
            fsImpl.renameSync(`${logPath}.${g}`, `${logPath}.${g + 1}`);
        }
        fsImpl.renameSync(logPath, `${logPath}.1`);
        return { rotated: true, reason: "rotated" };
    } catch (e) {
        return { rotated: false, reason: "error", error: String(e?.message || e) };
    }
}

function readTail(file, size, maxBytes, fsImpl) {
    if (size <= maxBytes) return fsImpl.readFileSync(file);
    const buf = Buffer.alloc(maxBytes);
    const fd = fsImpl.openSync(file, "r");
    let got = 0;
    try {
        while (got < maxBytes) {
            const n = fsImpl.readSync(fd, buf, got, maxBytes - got, size - maxBytes + got);
            if (n <= 0) break;
            got += n;
        }
    } finally {
        fsImpl.closeSync(fd);
    }
    // 从中间截开的第一行不完整,丢到第一个换行为止(换行是单字节,之后的 UTF-8 不会被切坏)
    const nl = buf.indexOf(0x0a);
    return nl < 0 || nl >= got ? Buffer.alloc(0) : buf.subarray(nl + 1, got);
}

// 按 .3 .2 .1 当前 的顺序读(旧的在前),每份最多取末尾 maxBytes;不存在的代跳过。
// 读取中途被轮转挪走(ENOENT)也跳过,其余读错照常抛出,由路由返回 500
function readIncidentLines(logPath, fsImpl, { maxBytes = INCIDENT_READ_CAP } = {}) {
    const files = [];
    for (let g = INCIDENT_GENERATIONS; g >= 1; g--) files.push(`${logPath}.${g}`);
    files.push(logPath);
    const lines = [];
    for (const file of files) {
        let buf;
        try {
            const st = fsImpl.statSync(file);
            if (!st.isFile()) continue;
            buf = readTail(file, st.size, maxBytes, fsImpl);
        } catch (e) {
            if (e && e.code === "ENOENT") continue;
            throw e;
        }
        for (const line of buf.toString("utf8").split(/\r?\n/)) {
            if (line.trim()) lines.push(line);
        }
    }
    return lines;
}

module.exports = {
    INCIDENT_ROTATE_BYTES,
    INCIDENT_GENERATIONS,
    INCIDENT_READ_CAP,
    QUERY_LIMIT_DEFAULT,
    QUERY_LIMIT_MAX,
    maskSecrets,
    queryIncidents,
    rotateIncidentLog,
    readIncidentLines,
};
