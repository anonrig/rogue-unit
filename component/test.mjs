import assert from "node:assert/strict";
import { info, utf8, utf16 } from "./dist/rogue_unit_component.js";

assert.equal(info.backend(), "wasm-simd128");

// UTF-8
assert.equal(utf8.isValid(new TextEncoder().encode("Grüße, 世界 🌍")), true);
assert.equal(utf8.isValid(new Uint8Array([0x61, 0x62, 0xf0, 0x9f, 0x41])), false);
assert.equal(utf8.validate(new TextEncoder().encode("hello 🌍")), "hello 🌍");
assert.throws(
  () => utf8.validate(new Uint8Array([0x61, 0x62, 0xf0, 0x9f, 0x41])),
  (e) => e.payload.validUpTo === 2n && e.payload.errorLen === 2,
);
assert.throws(
  () => utf8.validate(new Uint8Array([0x61, 0x62, 0xf0, 0x9f])),
  (e) => e.payload.validUpTo === 2n && e.payload.errorLen === undefined,
);
assert.equal(utf8.toWellFormed(new Uint8Array([0x61, 0x62, 0xf0, 0x9f, 0x41])), "ab\uFFFDA");

// UTF-16 code units
assert.equal(utf16.isWellFormed(new Uint16Array([0x0061, 0xd83d, 0xde00, 0x0062])), true);
assert.equal(utf16.isWellFormed(new Uint16Array([0x0061, 0xd800, 0x0062])), false);
assert.equal(utf16.firstLoneSurrogate(new Uint16Array([0x0061, 0xd800, 0x0062])), 1n);
assert.equal(utf16.firstLoneSurrogate(new Uint16Array([0x0061, 0xd83d, 0xde00])), undefined);
assert.deepEqual(
  Array.from(utf16.toWellFormed(new Uint16Array([0x0061, 0xd800, 0xd83d, 0xde00, 0xdc00]))),
  [0x0061, 0xfffd, 0xd83d, 0xde00, 0xfffd],
);

// UTF-16LE / UTF-16BE byte slices
assert.equal(utf16.isWellFormedLeBytes(new Uint8Array([0x61, 0x00, 0x3d, 0xd8, 0x00, 0xde])), true);
assert.equal(utf16.isWellFormedBeBytes(new Uint8Array([0x00, 0x61, 0xd8, 0x3d, 0xde, 0x00])), true);
assert.equal(utf16.firstLoneSurrogateLeBytes(new Uint8Array([0x61, 0x00, 0x00])), 2n);
assert.equal(
  utf16.firstLoneSurrogateBeBytes(new Uint8Array([0x00, 0x61, 0xd8, 0x00, 0x00, 0x62])),
  2n,
);
assert.deepEqual(
  Array.from(utf16.toWellFormedLeBytes(new Uint8Array([0x61, 0x00, 0x00, 0xd8, 0x62, 0x00]))),
  [0x61, 0x00, 0xfd, 0xff, 0x62, 0x00],
);
assert.deepEqual(
  Array.from(utf16.toWellFormedBeBytes(new Uint8Array([0x00, 0x61, 0xd8, 0x00, 0x00, 0x62]))),
  [0x00, 0x61, 0xff, 0xfd, 0x00, 0x62],
);
assert.throws(() => utf16.toWellFormedBeBytes(new Uint8Array([0x00, 0x61, 0x00])));

console.log("component WIT end-to-end tests passed (backend: wasm-simd128)");
