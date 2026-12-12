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
const orbit = gb.read(page + 0x71) === 4;
if (process.argv.includes("--orbit")) assert.ok(orbit, "Orbit must enter the launch phase");
if (orbit) {
  assert.equal(gb.read(0xff47), 0x1b);
  assert.equal(gb.read(0x9a02), 1);
  assert.equal(gb.read(0x9a11), 0);
  const skip = new Console(rom);
  for (let i = 0; i < 32; i++) skip.frame(0);
  for (let i = 0; i < 24; i++) skip.frame(PAD.a);
  assert.equal(skip.read(page + 0x71), 0);
  assert.equal(skip.read(page + 0x20), 0, "held skip must not type");
  skip.free();
  let complete = false;
  for (let i = 0; i < 128; i++) {
    gb.frame(0);
    if (gb.read(page + 0x71) === 4 && gb.read(0x9a11) === 1 && (gb.read(0xff40) & 0x80)) complete = true;
  }
  assert.ok(complete, "the launch bar should fill before automatic keyboard entry");
}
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
let partial = false;
for (let i = 0; i < 16000 && !gb.read(page + 0x8d); i++) {
  gb.frame(0);
  if (orbit && !partial && gb.read(page + 0x26) === 14 && gb.read(page + 0x73) >= 32) {
    const row = base => Array.from({length: 16}, (_, j) => gb.read(base + j));
    assert.equal(String.fromCharCode(...row(0x9c22)), "WRITING    14/24");
    // 14 of 24 tokens fill 74 pixels. The other bar advances independently.
    assert.deepEqual(row(0x9c42), [...Array(9).fill(0x18), 0x12, ...Array(6).fill(0x10)]);
    assert.equal(gb.read(0x9c82), 0x18);
    partial = true;
  }
}
assert.equal(gb.read(page + 0x71), 3);
assert.equal(gb.read(page + 0x26), 24);
if (orbit) {
  assert.ok(partial, "both progress bars should advance");
  gb.frame(0);
  const snapshot = gb.pixels();
  for (let i = 0; i < 30; i++) gb.frame(0);
  assert.deepEqual(gb.pixels(), snapshot, "no animation on the finished story");
}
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
