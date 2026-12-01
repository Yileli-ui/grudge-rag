const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const {
    INCIDENT_ROTATE_BYTES,
    QUERY_LIMIT_DEFAULT,
    QUERY_LIMIT_MAX,
    maskSecrets,
    queryIncidents,
    rotateIncidentLog,
    readIncidentLines,
} = require("../incident_store");

// 夹具一律用占位符;凭据形状只按长度与前缀拼出,不含任何真实值
const SK = "sk-" + "x".repeat(32);
const TOKEN = "t".repeat(24);
const GKEY = "AIza" + "g".repeat(35);

function rec(fields) {
    return JSON.stringify({
        ts: "2026-01-01T00:00:00.000Z",
        module: "status_guard",
        reason: "<reason>",
        chat: "<chat-a>",
        msg_id: 1,
        channel: "status",
        model: "<model>",
        raw: "<raw>",
        extra: null,
        ...fields,
    });
}

function tsAt(minute) {
    return new Date(Date.UTC(2026, 0, 1, 0, minute)).toISOString();
}

function tmpDir() {
    return fs.mkdtempSync(path.join(os.tmpdir(), "grudge-incident-"));
}

test("queryIncidents filters by chat, msg_id and module, newest first", () => {
    const lines = [
        rec({ ts: tsAt(1), raw: "<r1>" }),
        rec({ ts: tsAt(2), raw: "<r2>", chat: "<chat-b>" }),
        rec({ ts: tsAt(3), raw: "<r3>", msg_id: 2 }),
        rec({ ts: tsAt(4), raw: "<r4>", module: "think_engine" }),
        rec({ ts: tsAt(5), raw: "<r5>", module: "status_gc" }),
        rec({ ts: tsAt(6), raw: "<r6>" }),
    ];
    const items = queryIncidents(lines, {
        chat: "<chat-a>",
        msgId: 1,
        modules: ["status_guard", "status_gc"],
        limit: 10,
    });
    assert.deepEqual(
        items.map((i) => i.raw),
        ["<r6>", "<r5>", "<r1>"],
    );
});

test("queryIncidents compares msg_id loosely and only when given", () => {
    const lines = [
        rec({ ts: tsAt(1), raw: "<r1>", msg_id: 7 }),
        rec({ ts: tsAt(2), raw: "<r2>", msg_id: "7" }),
        rec({ ts: tsAt(3), raw: "<r3>", msg_id: null }),
        rec({ ts: tsAt(4), raw: "<r4>", msg_id: 8 }),
    ];
    assert.deepEqual(
        queryIncidents(lines, { chat: "<chat-a>", msgId: "7", limit: 10 }).map((i) => i.raw),
        ["<r2>", "<r1>"],
    );
    assert.deepEqual(
        queryIncidents(lines, { chat: "<chat-a>", msgId: 7, limit: 10 }).map((i) => i.raw),
        ["<r2>", "<r1>"],
    );
    // 没给楼号:本聊天全部楼,包括 msg_id 为空的
    assert.deepEqual(
        queryIncidents(lines, { chat: "<chat-a>", limit: 10 }).map((i) => i.raw),
        ["<r4>", "<r3>", "<r2>", "<r1>"],
    );
    // 空数组的 modules 不当过滤条件
    assert.equal(queryIncidents(lines, { chat: "<chat-a>", modules: [], limit: 10 }).length, 4);
});

test("queryIncidents treats a single module name as a one-item list", () => {
    const lines = [
        rec({ ts: tsAt(1), raw: "<r1>", module: "status_gc" }),
        rec({ ts: tsAt(2), raw: "<r2>", module: "status_guard" }),
    ];
    assert.deepEqual(
        queryIncidents(lines, { chat: "<chat-a>", modules: "status_gc", limit: 10 }).map((i) => i.raw),
        ["<r1>"],
    );
    assert.equal(queryIncidents(lines, { chat: "<chat-a>", modules: "", limit: 10 }).length, 2);
});

test("queryIncidents truncates the chat filter the same way the writer does", () => {
    const longChat = "<chat>" + "c".repeat(200);
    const lines = [rec({ chat: longChat.slice(0, 120), raw: "<r1>" })];
    assert.equal(queryIncidents(lines, { chat: longChat }).length, 1);
    assert.equal(queryIncidents(lines, { chat: "<chat-a>" }).length, 0);
});

test("queryIncidents applies since and drops records whose ts cannot be read", () => {
    const lines = [
        rec({ ts: tsAt(1), raw: "<r1>" }),
        rec({ ts: tsAt(5), raw: "<r5>" }),
        rec({ ts: "<bad-ts>", raw: "<rbad>" }),
        rec({ ts: tsAt(9), raw: "<r9>" }),
    ];
    assert.deepEqual(
        queryIncidents(lines, { chat: "<chat-a>", since: tsAt(5), limit: 10 }).map((i) => i.raw),
        ["<r9>", "<r5>"],
    );
    assert.deepEqual(
        queryIncidents(lines, { chat: "<chat-a>", since: Date.parse(tsAt(6)), limit: 10 }).map((i) => i.raw),
        ["<r9>"],
    );
    // 解析不了的 since 按没给处理;没有 since 时时间坏掉的记录排在最后
    assert.deepEqual(
        queryIncidents(lines, { chat: "<chat-a>", since: "<bad-since>", limit: 10 }).map((i) => i.raw),
        ["<r9>", "<r5>", "<r1>", "<rbad>"],
    );
});

test("queryIncidents skips bad lines and keeps line order for equal timestamps", () => {
    const lines = [
        "",
        "   ",
        "{not json",
        "[1,2,3]",
        "42",
        "null",
        '"<text>"',
        rec({ raw: "<r1>" }) + "\r",
        rec({ raw: "<r2>" }).slice(0, 30),
        rec({ raw: "<r3>" }),
    ];
    assert.deepEqual(
        queryIncidents(lines, { chat: "<chat-a>", limit: 10 }).map((i) => i.raw),
        ["<r3>", "<r1>"],
    );
    // 整段文本也能接受
    assert.equal(queryIncidents(lines.join("\n"), { chat: "<chat-a>", limit: 10 }).length, 2);
    assert.deepEqual(queryIncidents([], { chat: "<chat-a>" }), []);
    assert.deepEqual(queryIncidents(undefined, {}), []);
});

test("queryIncidents caps limit at 20 and defaults invalid limits", () => {
    const lines = [];
    for (let i = 0; i < 40; i++) lines.push(rec({ ts: tsAt(i), raw: `<r${i}>` }));
    assert.equal(QUERY_LIMIT_MAX, 20);
    assert.equal(queryIncidents(lines, { chat: "<chat-a>", limit: 100 }).length, 20);
    assert.equal(queryIncidents(lines, { chat: "<chat-a>", limit: 20 }).length, 20);
    assert.equal(queryIncidents(lines, { chat: "<chat-a>", limit: "7" }).length, 7);
    for (const bad of [undefined, null, 0, -3, "<bad-limit>", NaN]) {
        assert.equal(queryIncidents(lines, { chat: "<chat-a>", limit: bad }).length, QUERY_LIMIT_DEFAULT);
    }
    assert.equal(queryIncidents(lines, { chat: "<chat-a>", limit: 100 })[0].raw, "<r39>");
});

test("queryIncidents returns only the fixed fields", () => {
    const lines = [rec({ raw: { part: "<obj-raw>" }, extra: { attempt: 2 }, secret_blob: "<blob>" })];
    const [item] = queryIncidents(lines, { chat: "<chat-a>" });
    assert.deepEqual(Object.keys(item).sort(), [
        "channel",
        "chat",
        "extra",
        "model",
        "module",
        "msg_id",
        "raw",
        "reason",
        "ts",
    ]);
    assert.equal(item.raw, JSON.stringify({ part: "<obj-raw>" }));
    assert.deepEqual(item.extra, { attempt: 2 });
    assert.equal(queryIncidents([rec({ raw: undefined })], { chat: "<chat-a>" })[0].raw, "");
});

test("maskSecrets hides key-shaped strings, bearer tokens and JSON credential fields", () => {
    const text = [
        `<a> ${SK} <b>`,
        `Authorization: Bearer ${TOKEN}`,
        `{"key": "${TOKEN}", "api_key":"${TOKEN}", "token" : "${TOKEN}", "Authorization": "Bearer ${TOKEN}"}`,
        `{\\"api_key\\":\\"${TOKEN}\\",\\"x\\":1}`,
        `<url>?key=${TOKEN}&alt=<alt>`,
        `x-api-key: ${TOKEN}`,
        `<g> ${GKEY}`,
    ].join("\n");
    const out = maskSecrets(text);
    assert.ok(!out.includes(TOKEN), out);
    assert.ok(!out.includes(SK), out);
    assert.ok(!out.includes(GKEY), out);
    assert.ok(out.includes('"key": "***"'), out);
    assert.ok(out.includes('"api_key":"***"'), out);
    assert.ok(out.includes('"token" : "***"'), out);
    assert.ok(out.includes('\\"api_key\\":\\"***\\"'), out);
    assert.ok(out.includes("?key=***&alt=<alt>"), out);
    assert.ok(out.includes("Bearer ***"), out);
    assert.ok(out.includes("<a> *** <b>"), out);
    // 重复脱敏结果不变
    assert.equal(maskSecrets(out), out);
});

test("maskSecrets hides other auth schemes, secret-like names and numeric key values", () => {
    const NUM = "9".repeat(12);
    const text = [
        `Authorization: Basic ${TOKEN}`,
        `proxy-authorization=${TOKEN}`,
        `{"password":"${TOKEN}","key":${NUM},"openai_api_key": "${TOKEN}","client_secret":"${TOKEN}","refresh_token":"${TOKEN}"}`,
    ].join("\n");
    const out = maskSecrets(text);
    assert.ok(!out.includes(TOKEN), out);
    assert.ok(!out.includes(NUM), out);
    assert.ok(out.includes("Authorization: Basic ***"), out);
    assert.ok(out.includes("proxy-authorization=***"), out);
    assert.ok(out.includes('"password":"***"'), out);
    assert.ok(out.includes('"key":"***"'), out);
    assert.ok(out.includes('"openai_api_key": "***"'), out);
    assert.equal(maskSecrets(out), out);
});

test("maskSecrets leaves ordinary text and usage fields alone", () => {
    const text = `{"prompt_tokens": 12, "completion_tokens": 3, "max_tokens": 5, "tokens": "<n>", "monkey": "<m>", "cache_key": "<ck>"} sk-ab task-${"y".repeat(12)} authorization failed <plain>`;
    assert.equal(maskSecrets(text), text);
    assert.equal(maskSecrets(""), "");
    assert.equal(maskSecrets(5), 5);
    assert.equal(maskSecrets(null), null);
    assert.equal(maskSecrets(undefined), undefined);
    assert.equal(maskSecrets(true), true);
});

test("maskSecrets deep-masks objects without touching the input", () => {
    const input = {
        attempt: 1,
        usage: { prompt_tokens: 10, completion_tokens: 2 },
        headers: { Authorization: `Bearer ${TOKEN}`, "X-Api-Key": TOKEN },
        cfg: {
            apiKey: TOKEN,
            key: null,
            token: "",
            url: `<url>?key=${TOKEN}`,
            openai_api_key: TOKEN,
            client_secret: TOKEN,
            password: TOKEN,
            cache_key: "<ck>",
        },
        list: [SK, { access_token: TOKEN }],
        note: `<note> ${SK}`,
    };
    const snapshot = JSON.stringify(input);
    const out = maskSecrets(input);
    assert.equal(JSON.stringify(input), snapshot);
    assert.deepEqual(out, {
        attempt: 1,
        usage: { prompt_tokens: 10, completion_tokens: 2 },
        headers: { Authorization: "***", "X-Api-Key": "***" },
        cfg: {
            apiKey: "***",
            key: null,
            token: "",
            url: "<url>?key=***",
            openai_api_key: "***",
            client_secret: "***",
            password: "***",
            cache_key: "<ck>",
        },
        list: ["***", { access_token: "***" }],
        note: "<note> ***",
    });
});

test("maskSecrets is safe with __proto__ keys and very deep nesting", () => {
    const parsed = JSON.parse(`{"__proto__": {"key": "${TOKEN}"}, "a": 1}`);
    const out = maskSecrets(parsed);
    assert.equal(Object.getPrototypeOf(out), Object.prototype);
    assert.deepEqual(Object.keys(out), ["__proto__", "a"]);
    assert.equal(Object.getOwnPropertyDescriptor(out, "__proto__").value.key, "***");

    let deep = { leaf: TOKEN + " " + SK };
    for (let i = 0; i < 20; i++) deep = { next: deep };
    assert.ok(!JSON.stringify(maskSecrets(deep)).includes(SK));
});

test("queryIncidents masks every text field of the returned records", () => {
    const lines = [
        rec({
            reason: `<reason> ${SK}`,
            raw: `<raw> {"api_key": "${TOKEN}"} Bearer ${TOKEN}`,
            model: `<model> ${SK}`,
            extra: { msg_id: 1, headers: { authorization: TOKEN }, note: SK },
        }),
    ];
    const [item] = queryIncidents(lines, { chat: "<chat-a>" });
    const dump = JSON.stringify(item);
    assert.ok(!dump.includes(TOKEN), dump);
    assert.ok(!dump.includes(SK), dump);
    assert.equal(item.extra.msg_id, 1);
    assert.equal(item.extra.headers.authorization, "***");
});

test("rotateIncidentLog keeps three generations and drops the oldest", () => {
    const dir = tmpDir();
    try {
        const log = path.join(dir, "incidents.jsonl");
        const opts = { maxBytes: 10 };
        assert.equal(INCIDENT_ROTATE_BYTES, 4 * 1024 * 1024);
        assert.deepEqual(rotateIncidentLog(log, fs, opts), { rotated: false, reason: "missing" });

        fs.writeFileSync(log, "<small>");
        assert.deepEqual(rotateIncidentLog(log, fs, opts), { rotated: false, reason: "small" });
        assert.equal(fs.readFileSync(log, "utf8"), "<small>");

        for (const gen of ["<gen-a>", "<gen-b>", "<gen-c>", "<gen-d>"]) {
            fs.writeFileSync(log, gen + "_".repeat(20));
            assert.equal(rotateIncidentLog(log, fs, opts).rotated, true);
            assert.equal(fs.existsSync(log), false);
        }
        const read = (suffix) => fs.readFileSync(log + suffix, "utf8").slice(0, 7);
        assert.equal(read(".1"), "<gen-d>");
        assert.equal(read(".2"), "<gen-c>");
        assert.equal(read(".3"), "<gen-b>");
        assert.equal(fs.existsSync(log + ".4"), false);
    } finally {
        fs.rmSync(dir, { recursive: true, force: true });
    }
});

test("rotateIncidentLog uses the 4MB threshold by default", () => {
    const calls = [];
    const fakeFs = {
        statSync: () => ({ size: INCIDENT_ROTATE_BYTES }),
        existsSync: () => true,
        renameSync: (a, b) => calls.push([a, b]),
    };
    assert.equal(rotateIncidentLog("<log>", fakeFs).rotated, false);
    fakeFs.statSync = () => ({ size: INCIDENT_ROTATE_BYTES + 1 });
    assert.equal(rotateIncidentLog("<log>", fakeFs).rotated, true);
    assert.deepEqual(calls, [
        ["<log>.2", "<log>.3"],
        ["<log>.1", "<log>.2"],
        ["<log>", "<log>.1"],
    ]);
});

test("rotateIncidentLog stops on a failed shift instead of overwriting a generation", () => {
    const dir = tmpDir();
    try {
        const log = path.join(dir, "incidents.jsonl");
        fs.writeFileSync(log, "<cur>" + "_".repeat(20));
        fs.writeFileSync(log + ".1", "<one>");
        fs.writeFileSync(log + ".2", "<two>");
        const flaky = {
            ...fs,
            statSync: fs.statSync,
            existsSync: fs.existsSync,
            renameSync: (a, b) => {
                if (a === log + ".1") throw Object.assign(new Error("<busy>"), { code: "EBUSY" });
                return fs.renameSync(a, b);
            },
        };
        const r = rotateIncidentLog(log, flaky, { maxBytes: 10 });
        assert.equal(r.rotated, false);
        assert.equal(r.reason, "error");
        assert.equal(fs.readFileSync(log + ".1", "utf8"), "<one>");
        assert.equal(fs.readFileSync(log + ".3", "utf8"), "<two>");
        assert.ok(fs.readFileSync(log, "utf8").startsWith("<cur>"));

        // 下次正常时从空出的位置接着挪,三代都在
        assert.equal(rotateIncidentLog(log, fs, { maxBytes: 10 }).rotated, true);
        assert.equal(fs.readFileSync(log + ".3", "utf8"), "<two>");
        assert.equal(fs.readFileSync(log + ".2", "utf8"), "<one>");
        assert.ok(fs.readFileSync(log + ".1", "utf8").startsWith("<cur>"));
    } finally {
        fs.rmSync(dir, { recursive: true, force: true });
    }
});

test("rotateIncidentLog fills the gap left by a failed last step without losing a generation", () => {
    const dir = tmpDir();
    try {
        const log = path.join(dir, "incidents.jsonl");
        fs.writeFileSync(log, "<cur>" + "_".repeat(20));
        fs.writeFileSync(log + ".1", "<one>");
        fs.writeFileSync(log + ".2", "<two>");
        fs.writeFileSync(log + ".3", "<old>");
        const flaky = {
            statSync: fs.statSync,
            existsSync: fs.existsSync,
            renameSync: (a, b) => {
                if (a === log) throw Object.assign(new Error("<busy>"), { code: "EBUSY" });
                return fs.renameSync(a, b);
            },
        };
        assert.equal(rotateIncidentLog(log, flaky, { maxBytes: 10 }).reason, "error");
        // 三代都在时最旧的一代照常让位;当前文件没挪走,.1 空着
        assert.equal(fs.existsSync(log + ".1"), false);
        assert.equal(fs.readFileSync(log + ".2", "utf8"), "<one>");
        assert.equal(fs.readFileSync(log + ".3", "utf8"), "<two>");

        // 重试只填空位,不再挪 .2 .3
        assert.equal(rotateIncidentLog(log, fs, { maxBytes: 10 }).rotated, true);
        assert.ok(fs.readFileSync(log + ".1", "utf8").startsWith("<cur>"));
        assert.equal(fs.readFileSync(log + ".2", "utf8"), "<one>");
        assert.equal(fs.readFileSync(log + ".3", "utf8"), "<two>");
        assert.equal(fs.existsSync(log), false);
    } finally {
        fs.rmSync(dir, { recursive: true, force: true });
    }
});

test("readIncidentLines reads the generations oldest first and skips missing ones", () => {
    const dir = tmpDir();
    try {
        const log = path.join(dir, "incidents.jsonl");
        assert.deepEqual(readIncidentLines(log, fs), []);
        fs.writeFileSync(log + ".3", "<l3a>\n<l3b>\n");
        fs.writeFileSync(log + ".1", "<l1a>\r\n\r\n<l1b>\r\n");
        fs.writeFileSync(log, "<cur>\n");
        assert.deepEqual(readIncidentLines(log, fs), ["<l3a>", "<l3b>", "<l1a>", "<l1b>", "<cur>"]);
    } finally {
        fs.rmSync(dir, { recursive: true, force: true });
    }
});

test("readIncidentLines keeps only the tail of an oversized file and drops the cut line", () => {
    const dir = tmpDir();
    try {
        const log = path.join(dir, "incidents.jsonl");
        const body = ["<首行占位>", "<中间占位>", "<末行占位>"].join("\n") + "\n";
        fs.writeFileSync(log, body);
        // 多取 4 个字节:截点落在首行末尾那个中文字符的中间,首行残段整行丢弃,其余行完整
        const tailBytes = Buffer.byteLength("<中间占位>\n<末行占位>\n") + 4;
        assert.deepEqual(readIncidentLines(log, fs, { maxBytes: tailBytes }), ["<中间占位>", "<末行占位>"]);
        assert.deepEqual(readIncidentLines(log, fs, { maxBytes: Buffer.byteLength(body) }), [
            "<首行占位>",
            "<中间占位>",
            "<末行占位>",
        ]);
        // 截取范围内没有换行时整份不给
        fs.writeFileSync(log, "<行一>\n<行二>");
        assert.deepEqual(readIncidentLines(log, fs, { maxBytes: 3 }), []);
    } finally {
        fs.rmSync(dir, { recursive: true, force: true });
    }
});

test("rotated logs remain queryable across all generations", () => {
    const dir = tmpDir();
    try {
        const log = path.join(dir, "incidents.jsonl");
        const opts = { maxBytes: 10 };
        for (let i = 0; i < 5; i++) {
            rotateIncidentLog(log, fs, opts);
            fs.appendFileSync(log, rec({ ts: tsAt(i), raw: `<r${i}>`, extra: { key: TOKEN } }) + "\n");
        }
        // 五次写入、四次轮转:当前 + 三代共四份,最旧的一份已被丢弃
        const items = queryIncidents(readIncidentLines(log, fs), { chat: "<chat-a>", msgId: 1, limit: 20 });
        assert.deepEqual(
            items.map((i) => i.raw),
            ["<r4>", "<r3>", "<r2>", "<r1>"],
        );
        assert.ok(items.every((i) => i.extra.key === "***"));
    } finally {
        fs.rmSync(dir, { recursive: true, force: true });
    }
});
