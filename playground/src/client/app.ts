import {
  MODES,
  decodeOutput,
  type InputFormat,
  type ModeDefinition,
  type ModeKey,
  type RunResponseJson,
  type RunResult,
  type RuntimeTarget,
  type WasmExports,
} from "../types.ts";

interface Preset {
  readonly label: string;
  readonly format: InputFormat;
  readonly value: string;
}

interface ModeUiMeta extends ModeDefinition {
  readonly errPosLabel: string;
  readonly errLenLabel: string;
  readonly escapeHint: string;
  readonly hexHint: string;
  readonly defaultInput: string;
  readonly defaultFormat?: InputFormat;
  readonly presets: readonly Preset[];
}

const MODE_META: Record<ModeKey, ModeUiMeta> = {
  utf8: {
    ...MODES.utf8,
    errPosLabel: "valid_up_to()",
    errLenLabel: "error_len()",
    escapeHint: "Supports text + \\xNN raw bytes (e.g. ab\\xF0\\x9F\\x41) and \\u{...} escapes",
    hexHint: "Space-separated hex bytes (e.g. 61 62 F0 9F 41)",
    defaultInput: "ab\\xF0\\x9F\\x41 — Grüße, 世界 🌍",
    presets: [
      { label: "Truncated emoji", format: "escapes", value: "ab\\xF0\\x9F\\x41" },
      { label: "Valid multilingual", format: "escapes", value: "Grüße, 世界 🌍" },
      { label: "Overlong NUL", format: "escapes", value: "\\xC0\\x80hello" },
      { label: "CESU-8 surrogate", format: "escapes", value: "x\\xED\\xA0\\x80y" },
      { label: "Unexpected EOF", format: "escapes", value: "ab\\xF0\\x9F\\x98" },
      {
        label: "Maximal subpart (WHATWG)",
        format: "escapes",
        value: "\\xF0\\x9F\\x98\\x80\\xF4\\x90\\x80\\x80hi",
      },
    ],
  },
  utf16: {
    ...MODES.utf16,
    errPosLabel: "first_lone_surrogate (unit)",
    errLenLabel: "unit span",
    escapeHint: "Supports text + \\uXXXX code units (e.g. a\\uD800b, \\uD83D\\uDE00)",
    hexHint: "Space-separated 16-bit hex code units (e.g. 0061 D800 0062)",
    defaultInput: "a\\uD800b + pair \\uD83D\\uDE00 + lone \\uDC00",
    presets: [
      { label: "Lone high surrogate", format: "escapes", value: "a\\uD800b" },
      { label: "Lone low surrogate", format: "escapes", value: "a\\uDC00b" },
      { label: "Valid emoji pair", format: "escapes", value: "Hello \\uD83D\\uDE00 世界" },
      { label: "Reversed pair", format: "escapes", value: "\\uDE00\\uD83D" },
      { label: "High + valid pair", format: "escapes", value: "\\uD800\\uD83D\\uDE00" },
      { label: "Hex units", format: "hex", value: "0061 D800 D83D DE00 DC00 0062" },
    ],
  },
  utf16le: {
    ...MODES.utf16le,
    errPosLabel: "first_lone_surrogate (byte)",
    errLenLabel: "byte span",
    escapeHint: "Text + \\uXXXX (encoded LE) + \\xNN raw bytes (even or odd length)",
    hexHint: "Space-separated UTF-16LE hex bytes (e.g. 61 00 00 D8 62 00)",
    defaultInput: "a\\uD800b 🌍",
    presets: [
      { label: "Lone high (LE)", format: "hex", value: "61 00 00 D8 62 00" },
      { label: "Valid emoji (LE)", format: "hex", value: "3D D8 00 DE 20 00 6F 00 6B 00" },
      { label: "Trailing odd byte", format: "hex", value: "61 00 3D D8 00" },
      { label: "Text + \\uD800", format: "escapes", value: "hello \\uD800 world" },
    ],
  },
  utf16be: {
    ...MODES.utf16be,
    errPosLabel: "first_lone_surrogate (byte)",
    errLenLabel: "byte span",
    escapeHint: "Text + \\uXXXX (encoded BE) + \\xNN raw bytes (zero pre-swap SIMD)",
    hexHint: "Space-separated UTF-16BE hex bytes (e.g. 00 61 D8 00 00 62)",
    defaultInput: "00 61 D8 00 D8 3D DE 00 00 62",
    defaultFormat: "hex",
    presets: [
      { label: "Lone high + emoji (BE)", format: "hex", value: "00 61 D8 00 D8 3D DE 00 00 62" },
      { label: "Valid emoji (BE)", format: "hex", value: "D8 3D DE 00 00 20 4E 16 75 4C" },
      { label: "Trailing odd byte", format: "hex", value: "00 61 D8 3D DE" },
      { label: "Text + \\uDC00", format: "escapes", value: "BE \\uDC00 test" },
    ],
  },
};

function requireEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
}

const els = {
  mode: requireEl<HTMLSelectElement>("mode-select"),
  format: requireEl<HTMLSelectElement>("format-select"),
  runtime: requireEl<HTMLSelectElement>("runtime-select"),
  input: requireEl<HTMLTextAreaElement>("input-box"),
  syntaxHint: requireEl<HTMLSpanElement>("syntax-hint"),
  inputStats: requireEl<HTMLSpanElement>("input-stats"),
  parseError: requireEl<HTMLDivElement>("parse-error"),
  presets: requireEl<HTMLDivElement>("presets"),
  clearBtn: requireEl<HTMLButtonElement>("clear-btn"),
  runBtn: requireEl<HTMLButtonElement>("run-btn"),
  benchBtn: requireEl<HTMLButtonElement>("bench-btn"),
  backendBadge: requireEl<HTMLSpanElement>("backend-badge"),
  wasmSizeBadge: requireEl<HTMLSpanElement>("wasm-size-badge"),
  statusBadge: requireEl<HTMLSpanElement>("status-badge"),
  cowBadge: requireEl<HTMLSpanElement>("cow-badge"),
  statusDetail: requireEl<HTMLSpanElement>("status-detail"),
  execMeta: requireEl<HTMLSpanElement>("exec-meta"),
  errPosLabel: requireEl<HTMLSpanElement>("err-pos-label"),
  errLenLabel: requireEl<HTMLSpanElement>("err-len-label"),
  metricErrPos: requireEl<HTMLSpanElement>("metric-err-pos"),
  metricErrLen: requireEl<HTMLSpanElement>("metric-err-len"),
  metricRepl: requireEl<HTMLSpanElement>("metric-repl"),
  metricOutSize: requireEl<HTMLSpanElement>("metric-out-size"),
  renderedOutput: requireEl<HTMLDivElement>("rendered-output"),
  inTokensLabel: requireEl<HTMLSpanElement>("in-tokens-label"),
  outTokensLabel: requireEl<HTMLSpanElement>("out-tokens-label"),
  inputTokens: requireEl<HTMLDivElement>("input-tokens"),
  outputTokens: requireEl<HTMLDivElement>("output-tokens"),
  rustSnippet: requireEl<HTMLElement>("rust-snippet"),
  copyTextBtn: requireEl<HTMLButtonElement>("copy-text-btn"),
  copyHexBtn: requireEl<HTMLButtonElement>("copy-hex-btn"),
  copyRustBtn: requireEl<HTMLButtonElement>("copy-rust-btn"),
};

let wasmExports: WasmExports | null = null;
let wasmBackend = "loading";
let lastResult: RunResult | null = null;
let lastInputBytes: Uint8Array = new Uint8Array();
let lastWorkerTimer: number | undefined;

async function initWasm(): Promise<void> {
  try {
    const resp = await fetch("/rogue_unit_wasm.wasm");
    const buf = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(buf, {});
    wasmExports = instance.exports as WasmExports;
    wasmBackend = new TextDecoder().decode(
      new Uint8Array(wasmExports.memory.buffer, wasmExports.backend_ptr(), wasmExports.backend_len()),
    );
    els.backendBadge.textContent = wasmBackend;
    els.wasmSizeBadge.textContent = `${(buf.byteLength / 1024).toFixed(1)} KiB .wasm`;
  } catch (err) {
    els.backendBadge.textContent = "edge fallback";
    els.runtime.value = "worker";
    console.error("Browser WASM init failed, falling back to Worker:", err);
  }
}

function parseInput(mode: ModeKey, format: InputFormat, raw: string): Uint8Array {
  if (format === "hex") {
    const tokens = raw.trim().split(/[\s,]+/).filter(Boolean);
    if (mode === "utf16") {
      const units: number[] = [];
      for (const tok of tokens) {
        const clean = tok.replace(/^0x/i, "");
        if (!/^[0-9a-fA-F]{1,4}$/.test(clean)) {
          throw new Error(`Invalid 16-bit hex code unit: "${tok}"`);
        }
        units.push(Number.parseInt(clean, 16));
      }
      const bytes = new Uint8Array(units.length * 2);
      const view = new DataView(bytes.buffer);
      for (let i = 0; i < units.length; i++) {
        view.setUint16(i * 2, units[i], true);
      }
      return bytes;
    }
    const bytes: number[] = [];
    for (const tok of tokens) {
      const clean = tok.replace(/^0x/i, "");
      if (!/^[0-9a-fA-F]+$/.test(clean) || clean.length % 2 !== 0) {
        throw new Error(`Invalid hex byte token: "${tok}"`);
      }
      for (let i = 0; i < clean.length; i += 2) {
        bytes.push(Number.parseInt(clean.slice(i, i + 2), 16));
      }
    }
    return new Uint8Array(bytes);
  }

  if (mode === "utf8") {
    return parseUtf8Escapes(raw);
  }
  return parseUtf16Escapes(raw, mode !== "utf16be", mode === "utf16");
}

function parseUtf8Escapes(str: string): Uint8Array {
  const enc = new TextEncoder();
  const out: number[] = [];
  let i = 0;
  while (i < str.length) {
    if (str[i] === "\\" && i + 1 < str.length) {
      const next = str[i + 1];
      if (next === "x" && /^[0-9a-fA-F]{2}/.test(str.slice(i + 2, i + 4))) {
        out.push(Number.parseInt(str.slice(i + 2, i + 4), 16));
        i += 4;
        continue;
      }
      if (next === "u" && str[i + 2] === "{") {
        const close = str.indexOf("}", i + 3);
        if (close !== -1) {
          const hex = str.slice(i + 3, close);
          if (/^[0-9a-fA-F]{1,6}$/.test(hex)) {
            const cp = Number.parseInt(hex, 16);
            if (cp > 0x10ffff) throw new Error(`Code point out of range: \\u{${hex}}`);
            for (const b of enc.encode(String.fromCodePoint(cp))) out.push(b);
            i = close + 1;
            continue;
          }
        }
      }
      if (next === "n") { out.push(0x0a); i += 2; continue; }
      if (next === "r") { out.push(0x0d); i += 2; continue; }
      if (next === "t") { out.push(0x09); i += 2; continue; }
      if (next === "0") { out.push(0x00); i += 2; continue; }
      if (next === "\\") { out.push(0x5c); i += 2; continue; }
    }
    const cp = str.codePointAt(i) ?? 0;
    const ch = String.fromCodePoint(cp);
    for (const b of enc.encode(ch)) out.push(b);
    i += ch.length;
  }
  return new Uint8Array(out);
}

function parseUtf16Escapes(str: string, le: boolean, unitsOnly: boolean): Uint8Array {
  const bytes: number[] = [];
  const pushU16 = (u: number): void => {
    if (le) {
      bytes.push(u & 0xff, (u >> 8) & 0xff);
    } else {
      bytes.push((u >> 8) & 0xff, u & 0xff);
    }
  };
  let i = 0;
  while (i < str.length) {
    if (str[i] === "\\" && i + 1 < str.length) {
      const next = str[i + 1];
      if (next === "u" && /^[0-9a-fA-F]{4}/.test(str.slice(i + 2, i + 6))) {
        pushU16(Number.parseInt(str.slice(i + 2, i + 6), 16));
        i += 6;
        continue;
      }
      if (!unitsOnly && next === "x" && /^[0-9a-fA-F]{2}/.test(str.slice(i + 2, i + 4))) {
        bytes.push(Number.parseInt(str.slice(i + 2, i + 4), 16));
        i += 4;
        continue;
      }
      if (next === "n") { pushU16(0x0a); i += 2; continue; }
      if (next === "r") { pushU16(0x0d); i += 2; continue; }
      if (next === "t") { pushU16(0x09); i += 2; continue; }
      if (next === "0") { pushU16(0x00); i += 2; continue; }
      if (next === "\\") { pushU16(0x5c); i += 2; continue; }
    }
    pushU16(str.charCodeAt(i));
    i += 1;
  }
  return new Uint8Array(bytes);
}

function runBrowserWasm(mode: ModeKey, inputBytes: Uint8Array): RunResult {
  if (!wasmExports) throw new Error("Browser WASM is not initialized.");
  const meta = MODE_META[mode];
  const ex = wasmExports;
  const ptr = ex.prepare_input(inputBytes.length);
  if (ptr === 0 && inputBytes.length > 0) {
    throw new Error("Input exceeds 1 MiB limit.");
  }
  new Uint8Array(ex.memory.buffer, ptr, inputBytes.length).set(inputBytes);
  const t0 = performance.now();
  const status = ex.run(meta.id, inputBytes.length);
  const elapsedUs = Math.round((performance.now() - t0) * 1000 * 10) / 10;
  if (status === 2) throw new Error("WASM execution failed.");

  const outputBytes = new Uint8Array(ex.memory.buffer, ex.res_out_ptr(), ex.res_out_len()).slice();
  const rawErrPos = ex.res_error_pos();
  const rawErrLen = ex.res_error_len();
  return {
    mode,
    api: meta.api,
    validateApi: meta.validateApi,
    unit: meta.unit,
    backend: wasmBackend,
    runtime: "browser",
    valid: ex.res_is_valid() === 1,
    wasBorrowed: ex.res_was_borrowed() === 1,
    errorPos: rawErrPos >= 0 ? rawErrPos : null,
    errorLen: rawErrLen >= 0 ? rawErrLen : null,
    oddTrailingByte: ex.res_odd_trailing_byte() === 1,
    replacements: ex.res_replacements(),
    inputBytes,
    outputBytes,
    outputText: decodeOutput(mode, outputBytes),
    durationUs: elapsedUs,
  };
}

async function runWorkerEdge(mode: ModeKey, inputBytes: Uint8Array): Promise<RunResult> {
  const t0 = performance.now();
  const resp = await fetch("/api/run", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ mode, bytes: Array.from(inputBytes) }),
  });
  const rttMs = Math.round((performance.now() - t0) * 10) / 10;
  const data = (await resp.json()) as RunResponseJson & { error?: string };
  if (!resp.ok) throw new Error(data.error ?? `HTTP ${resp.status}`);
  return {
    ...data,
    inputBytes: new Uint8Array(data.inputBytes),
    outputBytes: new Uint8Array(data.outputBytes),
    rttMs,
  };
}

function bytesToU16s(bytes: Uint8Array, le: boolean): number[] {
  const out: number[] = [];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i + 2 <= bytes.byteLength; i += 2) {
    out.push(view.getUint16(i, le));
  }
  return out;
}

type UnitClass = "ok" | "pair" | "err";

function classifyU16Units(units: readonly number[]): UnitClass[] {
  const cls: UnitClass[] = new Array<UnitClass>(units.length).fill("ok");
  for (let i = 0; i < units.length; i++) {
    const u = units[i];
    const isHigh = u >= 0xd800 && u <= 0xdbff;
    const isLow = u >= 0xdc00 && u <= 0xdfff;
    if (isHigh) {
      if (i + 1 < units.length && units[i + 1] >= 0xdc00 && units[i + 1] <= 0xdfff) {
        cls[i] = "pair";
        cls[i + 1] = "pair";
        i++;
      } else {
        cls[i] = "err";
      }
    } else if (isLow) {
      cls[i] = "err";
    }
  }
  return cls;
}

function renderTokens(
  container: HTMLDivElement,
  mode: ModeKey,
  bytes: Uint8Array,
  isOutput: boolean,
  result: RunResult,
): void {
  container.textContent = "";
  const LIMIT = 256;

  if (mode === "utf16") {
    const units = bytesToU16s(bytes, true);
    const cls = isOutput ? null : classifyU16Units(units);
    const inUnits = isOutput ? bytesToU16s(result.inputBytes, true) : units;
    const show = Math.min(units.length, LIMIT);
    for (let i = 0; i < show; i++) {
      const span = document.createElement("span");
      span.className = "tok";
      const u = units[i];
      span.textContent = u.toString(16).toUpperCase().padStart(4, "0");
      span.title = `unit[${i}] = U+${span.textContent}`;
      if (!isOutput && cls) {
        if (cls[i] === "err") span.classList.add("tok-err");
        else if (cls[i] === "pair") span.classList.add("tok-pair");
      } else if (isOutput) {
        if (u === 0xfffd && (i >= inUnits.length || inUnits[i] !== 0xfffd)) {
          span.classList.add("tok-repl");
        } else if (u >= 0xd800 && u <= 0xdfff) {
          span.classList.add("tok-pair");
        }
      }
      container.appendChild(span);
    }
    if (units.length > LIMIT) {
      const more = document.createElement("span");
      more.className = "tok-more";
      more.textContent = `… +${units.length - LIMIT} units`;
      container.appendChild(more);
    }
    return;
  }

  const le = mode === "utf16le";
  const u16Cls = mode === "utf8" ? null : classifyU16Units(bytesToU16s(bytes, le));
  const inBytes = result.inputBytes;
  const show = Math.min(bytes.length, LIMIT);

  for (let i = 0; i < show; i++) {
    const span = document.createElement("span");
    span.className = "tok";
    const b = bytes[i];
    span.textContent = b.toString(16).toUpperCase().padStart(2, "0");
    span.title = `byte[${i}] = 0x${span.textContent}`;

    if (!isOutput) {
      if (mode === "utf8") {
        if (result.errorPos !== null) {
          const spanLen = result.errorLen ?? Math.max(1, bytes.length - result.errorPos);
          if (i >= result.errorPos && i < result.errorPos + spanLen) {
            span.classList.add("tok-err");
          }
        }
      } else if (u16Cls) {
        const unitIdx = Math.floor(i / 2);
        if (result.oddTrailingByte && i === bytes.length - 1) {
          span.classList.add("tok-err");
        } else if (u16Cls[unitIdx] === "err") {
          span.classList.add("tok-err");
        } else if (u16Cls[unitIdx] === "pair") {
          span.classList.add("tok-pair");
        }
      }
    } else if (mode === "utf8") {
      const isFffdByte =
        (b === 0xef && bytes[i + 1] === 0xbf && bytes[i + 2] === 0xbd) ||
        (i >= 1 && bytes[i - 1] === 0xef && b === 0xbf && bytes[i + 1] === 0xbd) ||
        (i >= 2 && bytes[i - 2] === 0xef && bytes[i - 1] === 0xbf && b === 0xbd);
      if (isFffdByte && !result.valid) span.classList.add("tok-repl");
    } else {
      const pairBase = i & ~1;
      const b0 = bytes[pairBase];
      const b1 = bytes[pairBase + 1];
      const isRepl = le ? b0 === 0xfd && b1 === 0xff : b0 === 0xff && b1 === 0xfd;
      const sameIn =
        pairBase + 1 < inBytes.length && inBytes[pairBase] === b0 && inBytes[pairBase + 1] === b1;
      if (isRepl && !sameIn) span.classList.add("tok-repl");
      else if (u16Cls && u16Cls[Math.floor(i / 2)] === "pair") span.classList.add("tok-pair");
    }
    container.appendChild(span);
  }

  if (bytes.length > LIMIT) {
    const more = document.createElement("span");
    more.className = "tok-more";
    more.textContent = `… +${bytes.length - LIMIT} bytes`;
    container.appendChild(more);
  }
}

function renderOutputText(text: string): void {
  els.renderedOutput.textContent = "";
  if (text.length === 0) {
    const note = document.createElement("span");
    note.className = "empty-note";
    note.textContent = "(empty string)";
    els.renderedOutput.appendChild(note);
    return;
  }
  const parts = text.split("\uFFFD");
  parts.forEach((part, idx) => {
    if (part) els.renderedOutput.appendChild(document.createTextNode(part));
    if (idx < parts.length - 1) {
      const chip = document.createElement("span");
      chip.className = "fffd-glyph";
      chip.title = "U+FFFD REPLACEMENT CHARACTER";
      chip.textContent = "\uFFFD";
      els.renderedOutput.appendChild(chip);
    }
  });
}

function formatRustSnippet(mode: ModeKey, inputBytes: Uint8Array): string {
  const maxShow = 24;
  if (mode === "utf16") {
    const units = bytesToU16s(inputBytes, true);
    const items = units
      .slice(0, maxShow)
      .map((u) => `0x${u.toString(16).toUpperCase().padStart(4, "0")}`)
      .join(", ");
    const ellipsis = units.length > maxShow ? `, /* +${units.length - maxShow} more */` : "";
    return [
      `let input: &[u16] = &[${items}${ellipsis}];`,
      "let lone = rogue_unit::utf16::first_lone_surrogate(input);",
      "let fixed = rogue_unit::utf16::to_well_formed(input); // Cow<'_, [u16]>",
    ].join("\n");
  }
  const items = Array.from(inputBytes.slice(0, maxShow))
    .map((b) => `0x${b.toString(16).toUpperCase().padStart(2, "0")}`)
    .join(", ");
  const ellipsis = inputBytes.length > maxShow ? `, /* +${inputBytes.length - maxShow} more */` : "";
  if (mode === "utf8") {
    return [
      `let input: &[u8] = &[${items}${ellipsis}];`,
      "let valid = rogue_unit::utf8::validate(input);",
      "let fixed = rogue_unit::utf8::to_well_formed(input); // Cow<'_, str>",
    ].join("\n");
  }
  const fnSuffix = mode === "utf16le" ? "le_bytes" : "be_bytes";
  return [
    `let input: &[u8] = &[${items}${ellipsis}];`,
    `let lone = rogue_unit::utf16::first_lone_surrogate_${fnSuffix}(input);`,
    `let fixed = rogue_unit::utf16::to_well_formed_${fnSuffix}(input); // Cow<'_, [u8]>`,
  ].join("\n");
}

function renderResult(res: RunResult): void {
  lastResult = res;
  const meta = MODE_META[res.mode];
  els.errPosLabel.textContent = meta.errPosLabel;
  els.errLenLabel.textContent = meta.errLenLabel;

  if (res.valid) {
    els.statusBadge.textContent = "WELL-FORMED";
    els.statusBadge.className = "status-badge ok";
    els.cowBadge.textContent = res.wasBorrowed ? "Cow::Borrowed (zero-copy)" : "Cow::Owned";
    els.statusDetail.textContent = `Valid ${res.mode.toUpperCase()} — returned without allocating or copying.`;
  } else {
    els.statusBadge.textContent = "ROGUE / INVALID";
    els.statusBadge.className = "status-badge err";
    els.cowBadge.textContent = "Cow::Owned (repaired)";
    if (res.oddTrailingByte) {
      els.statusDetail.textContent = `Odd trailing byte at offset ${res.inputBytes.length - 1}; even prefix repaired + U+FFFD appended.`;
    } else if (res.mode === "utf8") {
      const lenStr = res.errorLen === null ? "None (unexpected EOF)" : `Some(${res.errorLen})`;
      els.statusDetail.textContent = `First invalid UTF-8 sequence at byte ${res.errorPos} (error_len = ${lenStr}).`;
    } else {
      const unitWord = res.mode === "utf16" ? "code unit" : "byte offset";
      els.statusDetail.textContent = `First lone surrogate at ${unitWord} ${res.errorPos}.`;
    }
  }

  els.metricErrPos.textContent = res.errorPos === null ? "None" : String(res.errorPos);
  els.metricErrLen.textContent =
    res.errorPos === null ? "—" : res.errorLen === null ? "None (EOF)" : String(res.errorLen);
  els.metricRepl.textContent = String(res.replacements);
  els.metricOutSize.textContent =
    res.mode === "utf16"
      ? `${res.outputBytes.length / 2} units (${res.outputBytes.length} B)`
      : `${res.outputBytes.length} bytes`;

  if (res.runtime === "browser") {
    els.execMeta.textContent = `Browser WASM (${res.backend}) · ${res.durationUs ?? 0} µs`;
  } else {
    const colo = res.colo ? ` (${res.colo})` : "";
    const rtt = res.rttMs !== undefined ? ` · ${res.rttMs} ms RTT` : "";
    els.execMeta.textContent = `Cloudflare Edge${colo} (${res.backend})${rtt}`;
  }

  renderOutputText(res.outputText);
  els.inTokensLabel.textContent = res.mode === "utf16" ? "Input code units (u16)" : "Input bytes (hex)";
  els.outTokensLabel.textContent = res.mode === "utf16" ? "Output code units (u16)" : "Output bytes (hex)";
  renderTokens(els.inputTokens, res.mode, res.inputBytes, false, res);
  renderTokens(els.outputTokens, res.mode, res.outputBytes, true, res);
  els.rustSnippet.textContent = formatRustSnippet(res.mode, res.inputBytes);
}

function updateStats(mode: ModeKey, bytes: Uint8Array): void {
  if (mode === "utf16") {
    els.inputStats.textContent = `${bytes.length / 2} code units (${bytes.length} B)`;
  } else {
    els.inputStats.textContent = `${bytes.length} bytes`;
  }
}

function currentMode(): ModeKey {
  return els.mode.value as ModeKey;
}

function currentFormat(): InputFormat {
  return els.format.value as InputFormat;
}

function currentRuntime(): RuntimeTarget {
  return els.runtime.value as RuntimeTarget;
}

async function execute(): Promise<void> {
  const mode = currentMode();
  const format = currentFormat();
  const runtime = currentRuntime();

  let bytes: Uint8Array;
  try {
    bytes = parseInput(mode, format, els.input.value);
    els.parseError.hidden = true;
    els.parseError.textContent = "";
  } catch (err) {
    els.parseError.hidden = false;
    els.parseError.textContent = err instanceof Error ? err.message : String(err);
    return;
  }

  lastInputBytes = bytes;
  updateStats(mode, bytes);

  try {
    const res =
      runtime === "browser" && wasmExports
        ? runBrowserWasm(mode, bytes)
        : await runWorkerEdge(mode, bytes);
    renderResult(res);
  } catch (err) {
    els.parseError.hidden = false;
    els.parseError.textContent = err instanceof Error ? err.message : String(err);
  }
}

function renderPresets(mode: ModeKey): void {
  const meta = MODE_META[mode];
  els.presets.textContent = "";
  for (const preset of meta.presets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-chip";
    btn.textContent = preset.label;
    btn.addEventListener("click", () => {
      els.format.value = preset.format;
      updateHint();
      els.input.value = preset.value;
      void execute();
    });
    els.presets.appendChild(btn);
  }
}

function updateHint(): void {
  const meta = MODE_META[currentMode()];
  els.syntaxHint.textContent = currentFormat() === "hex" ? meta.hexHint : meta.escapeHint;
}

function flashButton(btn: HTMLButtonElement, label: string): void {
  const prev = btn.textContent;
  btn.textContent = label;
  window.setTimeout(() => {
    btn.textContent = prev;
  }, 1100);
}

els.mode.addEventListener("change", () => {
  const mode = currentMode();
  const meta = MODE_META[mode];
  els.format.value = meta.defaultFormat ?? "escapes";
  renderPresets(mode);
  updateHint();
  els.input.value = meta.defaultInput;
  void execute();
});

els.format.addEventListener("change", () => {
  updateHint();
  void execute();
});

els.runtime.addEventListener("change", () => {
  void execute();
});

els.input.addEventListener("input", () => {
  if (currentRuntime() === "browser" && wasmExports) {
    void execute();
  } else {
    window.clearTimeout(lastWorkerTimer);
    lastWorkerTimer = window.setTimeout(() => void execute(), 220);
  }
});

els.runBtn.addEventListener("click", () => {
  void execute();
});

els.clearBtn.addEventListener("click", () => {
  els.input.value = "";
  void execute();
});

els.benchBtn.addEventListener("click", () => {
  if (!wasmExports) return;
  const meta = MODE_META[currentMode()];
  const bytes = lastInputBytes;
  const ex = wasmExports;
  const ptr = ex.prepare_input(bytes.length);
  new Uint8Array(ex.memory.buffer, ptr, bytes.length).set(bytes);
  const iters = 50_000;
  for (let i = 0; i < 1000; i++) ex.run(meta.id, bytes.length);
  const t0 = performance.now();
  for (let i = 0; i < iters; i++) ex.run(meta.id, bytes.length);
  const ms = Math.max(0.001, performance.now() - t0);
  const totalBytes = Math.max(1, bytes.length) * iters;
  const mibPerSec = totalBytes / (ms / 1000) / (1024 * 1024);
  const throughput =
    mibPerSec >= 1024 ? `${(mibPerSec / 1024).toFixed(2)} GiB/s` : `${mibPerSec.toFixed(1)} MiB/s`;
  els.execMeta.textContent = `50k× WASM SIMD128: ${ms.toFixed(1)} ms (${throughput})`;
});

els.copyTextBtn.addEventListener("click", async () => {
  if (!lastResult) return;
  await navigator.clipboard.writeText(lastResult.outputText);
  flashButton(els.copyTextBtn, "Copied!");
});

els.copyHexBtn.addEventListener("click", async () => {
  if (!lastResult) return;
  const hex = Array.from(lastResult.outputBytes)
    .map((b) => b.toString(16).toUpperCase().padStart(2, "0"))
    .join(" ");
  await navigator.clipboard.writeText(hex);
  flashButton(els.copyHexBtn, "Copied!");
});

els.copyRustBtn.addEventListener("click", async () => {
  await navigator.clipboard.writeText(els.rustSnippet.textContent ?? "");
  flashButton(els.copyRustBtn, "Copied!");
});

renderPresets("utf8");
updateHint();
els.input.value = MODE_META.utf8.defaultInput;
await initWasm();
await execute();
