export type ModeKey = "utf8" | "utf16" | "utf16le" | "utf16be";
export type InputFormat = "escapes" | "hex";
export type RuntimeTarget = "browser" | "worker";

export interface ModeDefinition {
  readonly id: number;
  readonly api: string;
  readonly validateApi: string;
  readonly unit: "byte" | "u16";
}

export const MODES: Record<ModeKey, ModeDefinition> = {
  utf8: {
    id: 0,
    api: "utf8::to_well_formed",
    validateApi: "utf8::validate",
    unit: "byte",
  },
  utf16: {
    id: 1,
    api: "utf16::to_well_formed",
    validateApi: "utf16::first_lone_surrogate",
    unit: "u16",
  },
  utf16le: {
    id: 2,
    api: "utf16::to_well_formed_le_bytes",
    validateApi: "utf16::first_lone_surrogate_le_bytes",
    unit: "byte",
  },
  utf16be: {
    id: 3,
    api: "utf16::to_well_formed_be_bytes",
    validateApi: "utf16::first_lone_surrogate_be_bytes",
    unit: "byte",
  },
};

export interface WasmExports extends WebAssembly.Exports {
  readonly memory: WebAssembly.Memory;
  readonly backend_ptr: () => number;
  readonly backend_len: () => number;
  readonly prepare_input: (byteLen: number) => number;
  readonly run: (mode: number, byteLen: number) => number;
  readonly res_is_valid: () => number;
  readonly res_was_borrowed: () => number;
  readonly res_error_pos: () => number;
  readonly res_error_len: () => number;
  readonly res_odd_trailing_byte: () => number;
  readonly res_replacements: () => number;
  readonly res_out_ptr: () => number;
  readonly res_out_len: () => number;
}

export interface RunRequestBody {
  mode?: string;
  bytes?: unknown;
  hex?: unknown;
  text?: unknown;
}

export interface RunResult {
  mode: ModeKey;
  api: string;
  validateApi: string;
  unit: "byte" | "u16";
  backend: string;
  runtime: "browser" | "cloudflare-worker";
  colo?: string;
  valid: boolean;
  wasBorrowed: boolean;
  errorPos: number | null;
  errorLen: number | null;
  oddTrailingByte: boolean;
  replacements: number;
  inputBytes: Uint8Array;
  outputBytes: Uint8Array;
  outputText: string;
  durationUs: number | null;
  rttMs?: number;
}

export interface RunResponseJson extends Omit<RunResult, "inputBytes" | "outputBytes" | "rttMs"> {
  inputBytes: number[];
  outputBytes: number[];
}

export function isModeKey(value: string): value is ModeKey {
  return Object.hasOwn(MODES, value);
}

export function decodeOutput(mode: ModeKey, bytes: Uint8Array): string {
  const opts = { fatal: true, ignoreBOM: true };
  if (mode === "utf8") {
    return new TextDecoder("utf-8", opts).decode(bytes);
  }
  if (mode === "utf16" || mode === "utf16le") {
    return new TextDecoder("utf-16le", opts).decode(bytes);
  }
  return new TextDecoder("utf-16be", opts).decode(bytes);
}
