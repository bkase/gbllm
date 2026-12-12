import init, {Console} from "/pkg/oracle_player.js";
import {enterPrompt, readStory, shellPage} from "./oracle.js";

const fps = 4194304 / 70224;
let gb, page, speed = 0, paused = false, timer, last, debt = 0, lastPaint = 0;
let orbit = false;
let reported = false, submitting = false;
// Latch short clicks for a frame even when the browser sends down and up
// together. Never advance extra frames for manual controls.
let held = 0;
const changes = [];
function nextButtons() {
  if (changes.length) held = changes.shift();
  return held;
}
function phase() {
  const value = page ? gb.read(page + 0x71) : 0;
  if (value !== 0) submitting = false;
  return submitting ? 1 : value;
}
function paint() {
  const stage = phase();
  const pixels = gb.pixels();
  // Wait for the finished page to settle before reading the tile map.
  const done = page && stage === 3 && gb.read(page + 0x8d) === 1;
  const story = done && !reported ? readStory(gb) : null;
  reported = Boolean(done);
  postMessage({pixels, stage, orbit, count: page ? gb.read(page + 0x26) : 0,
               shell: Boolean(page), story}, [pixels.buffer]);
  lastPaint = performance.now();
}
function fail(error) {
  clearTimeout(timer);
  postMessage({error: error.message || String(error)});
}
function tick() {
  if (!gb || paused) return;
  try {
    const now = performance.now();
    // Keep menus readable at normal speed. Only accelerate actual inference.
    const stage = phase();
    const rate = page && (stage === 0 || stage === 3 || stage === 4) ? 1 : speed;
    debt = Math.min(debt + (now - last) * fps * rate / 1000, 60);
    last = now;
    while ((!rate || debt >= 1) && performance.now() - now < 12) {
      gb.frame(nextButtons());
      if (rate) debt--;
      if (stage !== phase()) { debt = 0; break; }
    }
    if (performance.now() - lastPaint >= 16 || stage !== phase()) paint();
    timer = setTimeout(tick, rate ? Math.max(0, (1 - debt) * 1000 / (fps * rate)) : 0);
  } catch (error) { fail(error); }
}
self.onmessage = async ({data}) => {
  try {
    if (data.rom) {
      await init();
      page = shellPage(data.rom);
      gb = new Console(data.rom);
      // Launch is a real cartridge phase. Let it play at 1× on cold boot,
      // but fast-forward it before automatic typing or for reduced motion.
      for (let i = 0; i < 32; i++) {
        gb.frame(0);
        if (phase() === 4 && (gb.read(0xff40) & 0x80)) {
          orbit = true;
          gb.frame(0); // Finish the first visible frame after LCD enable.
          break;
        }
      }
      if (orbit && (data.prompt || data.reducedMotion)) {
        for (let i = 0; i < 128 && phase() === 4; i++) gb.frame(0);
        gb.frame(0);
      }
      if (data.prompt) {
        enterPrompt(gb, page, data.prompt);
        submitting = true;
      }
      speed = data.speed;
      paint();
      last = performance.now();
      tick();
    } else if (gb) {
      if (data.buttons !== undefined && !paused) changes.push(data.buttons);
      if (data.speed !== undefined) speed = data.speed;
      if (data.paused !== undefined) {
        paused = data.paused;
        held = 0;
        changes.length = 0;
        clearTimeout(timer);
        last = performance.now();
        if (!paused) tick();
      }
    }
  } catch (error) { fail(error); }
};
