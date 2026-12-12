// Run from the project root after build.sh, with a local Recall Fast Refined ROM.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {Console, initSync} from "../../target/player/pkg/oracle_player.js";
import {enterPrompt, press, readStory, shellPage, PAD} from "./web/oracle.js";

initSync({module: readFileSync(new URL("../../target/player/pkg/oracle_player_bg.wasm", import.meta.url))});
const rom = readFileSync(process.argv[2]);
assert.throws(() => new Console(new Uint8Array(16)));
assert.equal(shellPage(new Uint8Array(32768)), null);
const page = shellPage(rom);
assert.ok(page);
const gb = new Console(rom);
for (let i = 0; i < 32; i++) gb.frame(0);
assert.equal(gb.pixels().length, 160 * 144);
assert.equal(gb.read(page + 0x71), 0);
for (const invalid of ["", "123456789012345678901", "🙂"]) {
  assert.throws(() => enterPrompt(gb, page, invalid));
}
press(gb, PAD.right);
press(gb, PAD.a);
assert.equal(gb.read(page), 66);
press(gb, PAD.b);
assert.equal(gb.read(page + 0x20), 0);
enterPrompt(gb, page, "The ancient dragon");
for (let i = 0; i < 16000 && !gb.read(page + 0x8d); i++) gb.frame(0);
assert.equal(gb.read(page + 0x71), 3);
assert.equal(gb.read(page + 0x26), 24);
assert.equal(readStory(gb).replaceAll("\n", " "),
  'The ancient dragon appeared, its eyes glowing with wisdom. "You seek the truth," it said.');
for (let i = 0; i < 60; i++) gb.frame(0);
press(gb, PAD.start);
for (let i = 0; i < 60; i++) gb.frame(0);
assert.equal(gb.read(page + 0x71), 0);
assert.equal(gb.read(page + 0x20), 0);
const limit = '1234567890123456()"/';
assert.equal(limit.length, 20);
enterPrompt(gb, page, limit);
assert.equal(gb.read(page + 0x20), 20);
gb.free();
console.log("WASM keyboard, 24-token cartridge output and reset passed");
