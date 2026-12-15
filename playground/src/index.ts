import wasmModule from "./rogue_unit_wasm.wasm";
import {
  MODES,
  decodeOutput,
  isModeKey,
  type RunRequestBody,
  type RunResponseJson,
  type WasmExports,
} from "./types.ts";

const MAX_BYTES = 1024 * 1024;

let cachedExports: WasmExports | null = null;
let cachedBackend: string | null = null;

function getWasm(): { ex: WasmExports; backend: string } {
  if (!cachedExports || !cachedBackend) {
    const instance = new WebAssembly.Instance(wasmModule, {});
    cachedExports = instance.exports as WasmExports;
    const ptr = cachedExports.backend_ptr();
    const len = cachedExports.backend_len();
    cachedBackend = new TextDecoder().decode(new Uint8Array(cachedExports.memory.buffer, ptr, len));
  }
  return { ex: cachedExports, backend: cachedBackend };
}

function parseHexBytes(hex: string): Uint8Array {
  const cleaned = hex.replace(/[^0-9a-fA-F]/g, "");
  if (cleaned.length % 2 !== 0) {
    throw new Error("Hex string must contain an even number of hex digits.");
  }
  const out = new Uint8Array(cleaned.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = Number.parseInt(cleaned.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "access-control-allow-origin": "*",
      "access-control-allow-methods": "GET, POST, OPTIONS",
      "access-control-allow-headers": "content-type",
      "cache-control": "no-store",
    },
  });
}

export default {
  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);
    const cf = (request as Request & { cf?: IncomingRequestCfProperties }).cf;

    if (request.method === "OPTIONS" && url.pathname.startsWith("/api/")) {
      return new Response(null, {
        status: 204,
        headers: {
          "access-control-allow-origin": "*",
          "access-control-allow-methods": "GET, POST, OPTIONS",
          "access-control-allow-headers": "content-type",
        },
      });
    }

    if (url.pathname === "/api/info" && request.method === "GET") {
      const { backend } = getWasm();
      return jsonResponse({
        crate: "rogue-unit",
        backend,
        runtime: "cloudflare-worker",
        colo: cf?.colo ?? "local",
        modes: Object.keys(MODES),
      });
    }

    if (url.pathname === "/api/run" && request.method === "POST") {
      try {
        const payload = (await request.json()) as RunRequestBody | null;
        const modeKey = typeof payload?.mode === "string" ? payload.mode : "utf8";
        if (!isModeKey(modeKey)) {
          return jsonResponse(
            {
              error: `Unknown mode "${modeKey}". Expected one of: ${Object.keys(MODES).join(", ")}.`,
            },
            400,
          );
        }
        const mode = MODES[modeKey];

        let inputBytes: Uint8Array;
        if (Array.isArray(payload?.bytes)) {
          if (payload.bytes.length > MAX_BYTES) {
            return jsonResponse({ error: `Input exceeds ${MAX_BYTES} bytes.` }, 413);
          }
          inputBytes = new Uint8Array(payload.bytes.length);
          for (let i = 0; i < payload.bytes.length; i++) {
            const v: unknown = payload.bytes[i];
            if (typeof v !== "number" || !Number.isInteger(v) || v < 0 || v > 255) {
              return jsonResponse({ error: `Invalid byte value at index ${i}: ${String(v)}` }, 400);
            }
            inputBytes[i] = v;
          }
        } else if (typeof payload?.hex === "string") {
          inputBytes = parseHexBytes(payload.hex);
          if (inputBytes.length > MAX_BYTES) {
            return jsonResponse({ error: `Input exceeds ${MAX_BYTES} bytes.` }, 413);
          }
        } else if (typeof payload?.text === "string") {
          inputBytes = new TextEncoder().encode(payload.text);
        } else {
          return jsonResponse(
            { error: "Provide `bytes` (number[]), `hex` (string), or `text` (string)." },
            400,
          );
        }

        const { ex, backend } = getWasm();
        const ptr = ex.prepare_input(inputBytes.length);
        if (ptr === 0 && inputBytes.length > 0) {
          return jsonResponse({ error: "Input exceeds maximum buffer size." }, 413);
        }
        new Uint8Array(ex.memory.buffer, ptr, inputBytes.length).set(inputBytes);

        const t0 = performance.now();
        const status = ex.run(mode.id, inputBytes.length);
        const elapsedMs = performance.now() - t0;

        if (status === 2) {
          return jsonResponse({ error: "WASM execution rejected mode or length." }, 400);
        }

        const outPtr = ex.res_out_ptr();
        const outLen = ex.res_out_len();
        const outputBytes = new Uint8Array(ex.memory.buffer, outPtr, outLen).slice();
        const valid = ex.res_is_valid() === 1;
        const wasBorrowed = ex.res_was_borrowed() === 1;
        const rawErrPos = ex.res_error_pos();
        const rawErrLen = ex.res_error_len();
        const oddTrailingByte = ex.res_odd_trailing_byte() === 1;
        const replacements = ex.res_replacements();
        const outputText = decodeOutput(modeKey, outputBytes);

        const body: RunResponseJson = {
          mode: modeKey,
          api: mode.api,
          validateApi: mode.validateApi,
          unit: mode.unit,
          backend,
          runtime: "cloudflare-worker",
          colo: cf?.colo ?? "local",
          valid,
          wasBorrowed,
          errorPos: rawErrPos >= 0 ? rawErrPos : null,
          errorLen: rawErrLen >= 0 ? rawErrLen : null,
          oddTrailingByte,
          replacements,
          inputBytes: Array.from(inputBytes),
          outputBytes: Array.from(outputBytes),
          outputText,
          durationUs: elapsedMs > 0 ? Math.round(elapsedMs * 1000 * 10) / 10 : null,
        };
        return jsonResponse(body);
      } catch (err) {
        return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
      }
    }

    return jsonResponse({ error: "Not found" }, 404);
  },
} satisfies ExportedHandler;
