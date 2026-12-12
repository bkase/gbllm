// End-to-end gbf-debug acceptance for the Champion 5-block 27-expert Split-Head L128 Hopfield Sci-Fi &
// Fantasy MoE interactive subword cartridge (`gbllm-scifi-champion-b5-split128-e27-interactive.gb`) with the
// "Pocket Oracle" UI (framed word-wrapped story page on BG, keyboard / neural-console drawer on the window).
//
// This script deliberately performs no debugger-side memory mutation. The
// prompt enters through JOYP alone: every D-pad/A press occupies one idle frame
// and is followed by one released idle frame. START is released as soon as the
// ROM reaches its post-tokenizer boundary. After generation the cartridge
// holds THE END; one more START (pure JOYP) returns it to a clean typing page.

const PROMPT = "Deep in the forest";
const PROMPT_BYTES = Array.from(PROMPT).map((char) => char.charCodeAt(0));
const EXPECTED_PROMPT_IDS = [68, 101, 449, 298, 261, 806];
// verify.sh selects a golden sequence for each separately distilled checkpoint.
const refined = typeof REFINED_CHAMPION !== "undefined" && REFINED_CHAMPION;
const posttrained = typeof POSTTRAINED_CHAMPION !== "undefined" && POSTTRAINED_CHAMPION;
const recall = typeof RECALL_CHAMPION !== "undefined" && RECALL_CHAMPION;
const EXPECTED_GENERATED_IDS = recall ? [
  44, 824, 316, 258, 554, 101, 551, 792, 46, 289, 792, 847,
  841, 291, 299, 258, 554, 101, 551, 792, 343, 542, 386, 260,
] : posttrained ? [
  44, 258, 476, 580, 543, 419, 258, 737, 910, 46, 289, 910,
  316, 337, 268, 297, 44, 362, 312, 316, 818, 46, 367, 292,
] : refined ? [
  44, 258, 554, 101, 273, 119, 108, 968, 795, 261, 417, 363,
  101, 121, 46, 289, 273, 119, 108, 364, 258, 950, 800, 334,
] : [
  44, 258, 476, 580, 543, 419, 258, 735, 892, 46, 289, 892,
  316, 405, 278, 945, 303, 261, 911, 278, 542, 386, 554, 946,
];
const EXPECTED_INITIAL_RNG = 0x5eed;
// Host mirror (`oracle_story_layout`) of prompt + continuation on the 18-column
// framed page: the prompt stays on the page and words never split.
const EXPECTED_STORY_ROWS = recall ? [
  "Deep in the       ",
  "forest, there was ",
  "a wise old tree.  ",
  "The tree told     ",
  "tales of a wise   ",
  "old tree that     ",
  "granted           ",
  ...Array(5).fill("                  "),
] : posttrained ? [
  "Deep in the       ",
  "forest, a girl    ",
  "named Mia found a ",
  "hidden path. The  ",
  "path was rough,   ",
  "but she was brave.",
  "She p             ",
  ...Array(5).fill("                  "),
] : refined ? [
  "Deep in the       ",
  "forest, a wise owl",
  "watched over the  ",
  "valley. The owl   ",
  "had a special     ",
  ...Array(7).fill("                  "),
] : [
  "Deep in the       ",
  "forest, a girl    ",
  "named Mia found a ",
  "strange stone. The",
  "stone was said to ",
  "hold the power to ",
  "grant wishes      ",
  "                  ",
  "                  ",
  "                  ",
  "                  ",
  "                  ",
];
const STEADY_SECONDS_GATE = recall ? 7.90 : posttrained ? 8.30 : refined ? 8.80 : 10.05;
const M_CYCLES_PER_SECOND = 1048576;

const IDLE_FRAME_BUDGET = 100000;
const TOKENIZE_BUDGET = 4194304;
const MODEL_BOUNDARY_BUDGET = 12 * 1048576;
const MAX_GENERATED_TOKENS = 64;

const BG_MAP_BASE = 0x9800;
const WINDOW_MAP_BASE = 0x9c00;
const STORY_FIRST_ROW = 1;
const STORY_ROWS = 12;
const STORY_COLS = 18;
const BG_MAP_STRIDE = 32;
const KB_WINDOW_ROW = 1;
const CARET_OAM = 0xfe10;
const UI_STATE_TYPING = 0;
const UI_STATE_DONE = 1;
const UI_PHASE_DONE = 3;

const KEY_BYTES = [];
for (let byte = 0x41; byte <= 0x5a; byte += 1) KEY_BYTES.push(byte);
for (let byte = 0x61; byte <= 0x7a; byte += 1) KEY_BYTES.push(byte);
for (let byte = 0x30; byte <= 0x39; byte += 1) KEY_BYTES.push(byte);
for (const byte of [
  0x20, 0x2e, 0x2c, 0x21, 0x3f, 0x2d, 0x27,
  0x3a, 0x3b, 0x28, 0x29, 0x22, 0x2f, 0x0a,
]) {
  KEY_BYTES.push(byte);
}

function fail(message) {
  throw new Error(`scifi-champion-b5-e27 acceptance failed: ${message}`);
}

function assert(condition, message) {
  if (!condition) fail(message);
}

function requireSymbol(name) {
  const address = gb.symbol(name);
  if (address === null) fail(`missing required symbol ${name}`);
  return address;
}

const symbols = {
  idle: requireSymbol("subword_shell_idle"),
  tokenizeDone: requireSymbol("subword_tokenize_done"),
  warmBoundary: requireSymbol("subword_warm_boundary"),
  tokenBoundary: requireSymbol("subword_token_boundary"),
  generationDone: requireSymbol("subword_generation_done"),
  promptBytes: requireSymbol("subword_prompt_bytes"),
  promptByteLen: requireSymbol("subword_prompt_byte_len"),
  promptTokenIds: requireSymbol("subword_prompt_token_ids"),
  promptTokenLen: requireSymbol("subword_prompt_token_len"),
  rng: requireSymbol("subword_rng"),
  sampledLo: requireSymbol("subword_sampled_lo"),
  sampledHi: requireSymbol("subword_sampled_hi"),
  uiState: requireSymbol("subword_ui_state"),
  uiPhase: requireSymbol("subword_ui_phase"),
  storyLine: requireSymbol("subword_story_line"),
  storyCol: requireSymbol("subword_story_col"),
  kbCursor: requireSymbol("subword_prompt_bytes") + 0x22,
};

function storyRowAddress(row) {
  return BG_MAP_BASE + (STORY_FIRST_ROW + row) * BG_MAP_STRIDE + 1;
}

function captureStory() {
  const tiles = [];
  const rows = [];
  for (let row = 0; row < STORY_ROWS; row += 1) {
    const rowTiles = Array.from(gb.read(storyRowAddress(row), STORY_COLS));
    tiles.push(...rowTiles);
    rows.push(
      rowTiles
        .map((tile) => (tile >= 0x20 && tile <= 0x7e ? String.fromCharCode(tile) : "?"))
        .join(""),
    );
  }
  return { tiles, rows };
}

function keyboardInWindow() {
  const cursor = readU8(symbols.kbCursor);
  for (let cell = 0; cell < KEY_BYTES.length; cell += 1) {
    const row = Math.floor(cell / 19);
    const col = cell % 19;
    const tile = readU8(WINDOW_MAP_BASE + (KB_WINDOW_ROW + row) * BG_MAP_STRIDE + col);
    const want = cell === cursor ? (KEY_BYTES[cell] + 0x80) & 0xff : KEY_BYTES[cell];
    if (tile !== want) return false;
  }
  return true;
}

function readU8(address) {
  return Array.from(gb.read(address, 1))[0];
}

function readU16Le(address) {
  const bytes = Array.from(gb.read(address, 2));
  return bytes[0] | (bytes[1] << 8);
}

function readSplitU16(lowAddress, highAddress) {
  return readU8(lowAddress) | (readU8(highAddress) << 8);
}

function arraysEqual(left, right) {
  return left.length === right.length && left.every((value, i) => value === right[i]);
}

function runTo(target, maxMCycles, phase) {
  const outcome = gb.run_until(target, maxMCycles);
  assert(
    outcome.reason === "pc_reached" && outcome.pc_at_stop === target,
    `${phase} did not reach ${target.toString(16)}: ${JSON.stringify(outcome)}`,
  );
  return outcome;
}

function stepAndRunTo(target, maxMCycles, phase) {
  const step = gb.step(1);
  const run = runTo(target, maxMCycles, phase);
  return { step, run };
}

const boot = runTo(symbols.idle, IDLE_FRAME_BUDGET, "boot/idle");

const idleFrameMCycles = [];
let joypPressCount = 0;

function idleFrame(buttons, phase) {
  gb.input(buttons);
  const boundary = stepAndRunTo(symbols.idle, IDLE_FRAME_BUDGET, phase);
  idleFrameMCycles.push(Number(boundary.run.m_cycles_floor_consumed));
}

function pressAndRelease(button, phase) {
  idleFrame([button], `${phase}/press`);
  idleFrame([], `${phase}/release`);
  joypPressCount += 1;
}

assert(KEY_BYTES.length === 76, `keyboard has ${KEY_BYTES.length} cells, expected 76`);
let cursor = 0;
for (let promptIndex = 0; promptIndex < PROMPT_BYTES.length; promptIndex += 1) {
  const byte = PROMPT_BYTES[promptIndex];
  const target = KEY_BYTES.indexOf(byte);
  assert(target >= 0, `prompt byte ${byte} is absent from the keyboard`);

  const cursorRow = Math.floor(cursor / 19);
  const cursorCol = cursor % 19;
  const targetRow = Math.floor(target / 19);
  const targetCol = target % 19;

  for (let row = cursorRow; row < targetRow; row += 1) {
    pressAndRelease("down", `byte-${promptIndex}/down`);
  }
  for (let row = targetRow; row < cursorRow; row += 1) {
    pressAndRelease("up", `byte-${promptIndex}/up`);
  }
  for (let col = cursorCol; col < targetCol; col += 1) {
    pressAndRelease("right", `byte-${promptIndex}/right`);
  }
  for (let col = targetCol; col < cursorCol; col += 1) {
    pressAndRelease("left", `byte-${promptIndex}/left`);
  }
  pressAndRelease("a", `byte-${promptIndex}/type`);
  cursor = target;
}

const typingIdleFrameCount = idleFrameMCycles.length;
const typedPromptLen = readU8(symbols.promptByteLen);
const typedPromptBytes = Array.from(gb.read(symbols.promptBytes, typedPromptLen));
assert(
  arraysEqual(typedPromptBytes, PROMPT_BYTES),
  `JOYP prompt mismatch: observed ${JSON.stringify(typedPromptBytes)}`,
);
// The prompt is typed straight onto the story page (row 1, columns 1..18):
// "Deep in the forest" is an exact 18-column fit, so the caret sprite waits at
// the start of the next line.
const promptEcho = Array.from(gb.read(storyRowAddress(0), STORY_COLS));
assert(
  arraysEqual(promptEcho.slice(0, PROMPT_BYTES.length), PROMPT_BYTES) &&
    promptEcho.slice(PROMPT_BYTES.length).every((tile) => tile === 0x20),
  `story-page prompt echo mismatch: observed ${JSON.stringify(promptEcho)}`,
);
const typedCaret = Array.from(gb.read(CARET_OAM, 2));
assert(
  arraysEqual(typedCaret, [16 + 8 * 2, 16]),
  `caret sprite not at the writing tip: ${JSON.stringify(typedCaret)}`,
);
assert(keyboardInWindow(), "4x19 keyboard is not resident in the window map");
assert(readU8(symbols.uiState) === UI_STATE_TYPING, "shell is not in the typing state");

const rngBeforeSubmit = readU16Le(symbols.rng);
assert(
  rngBeforeSubmit === EXPECTED_INITIAL_RNG,
  `ROM-owned RNG seed is ${rngBeforeSubmit.toString(16)}, expected ${EXPECTED_INITIAL_RNG.toString(16)}`,
);
gb.input(["start"]);
const tokenize = stepAndRunTo(symbols.tokenizeDone, TOKENIZE_BUDGET, "on-device BPE");
gb.input([]);

const promptTokenLen = readU8(symbols.promptTokenLen);
const promptTokenIds = [];
for (let i = 0; i < promptTokenLen; i += 1) {
  promptTokenIds.push(readU16Le(symbols.promptTokenIds + 2 * i));
}
assert(
  arraysEqual(promptTokenIds, EXPECTED_PROMPT_IDS),
  `on-device BPE mismatch: observed ${JSON.stringify(promptTokenIds)}, expected ${JSON.stringify(EXPECTED_PROMPT_IDS)}`,
);

const warmBoundaryMCycles = [];
for (let i = 0; i < promptTokenIds.length; i += 1) {
  const boundary = stepAndRunTo(
    symbols.warmBoundary,
    MODEL_BOUNDARY_BUDGET,
    `prompt warm boundary ${i}`,
  );
  warmBoundaryMCycles.push(Number(boundary.run.m_cycles_floor_consumed));
}

if (recall || posttrained) {
  const prefillSeconds = warmBoundaryMCycles.reduce((a, b) => a + b, 0) / M_CYCLES_PER_SECOND;
  assert(warmBoundaryMCycles[0] < (recall ? 620000 : M_CYCLES_PER_SECOND), "slow first prompt ID");
  assert(prefillSeconds <= (recall ? 21.6 : 23.5), `prefill took ${prefillSeconds.toFixed(3)} seconds`);
}

const firstBoundary = stepAndRunTo(
  symbols.tokenBoundary,
  MODEL_BOUNDARY_BUDGET,
  "first generated token boundary",
);
const generatedIds = [readSplitU16(symbols.sampledLo, symbols.sampledHi)];
const generationBoundaryMCycles = [Number(firstBoundary.run.m_cycles_floor_consumed)];

gb.step(1);
gb.add_breakpoint(symbols.tokenBoundary);
gb.add_breakpoint(symbols.generationDone);
let generationDone = null;
while (generationDone === null) {
  const boundary = gb.run_until_breakpoint(MODEL_BOUNDARY_BUDGET);
  assert(
    boundary.reason === "breakpoint",
    `generation boundary exceeded the 12-second device budget: ${JSON.stringify(boundary)}`,
  );
  if (boundary.pc_at_stop === symbols.generationDone) {
    generationDone = boundary;
    break;
  }
  assert(
    boundary.pc_at_stop === symbols.tokenBoundary,
    `unexpected generation breakpoint at ${boundary.pc_at_stop.toString(16)}`,
  );
  generatedIds.push(readSplitU16(symbols.sampledLo, symbols.sampledHi));
  generationBoundaryMCycles.push(Number(boundary.m_cycles_floor_consumed));
  assert(
    generatedIds.length <= MAX_GENERATED_TOKENS,
    `generation did not terminate within ${MAX_GENERATED_TOKENS} tokens`,
  );

  gb.remove_breakpoint(symbols.tokenBoundary);
  gb.step(1);
  gb.add_breakpoint(symbols.tokenBoundary);
}
gb.remove_breakpoint(symbols.tokenBoundary);
gb.remove_breakpoint(symbols.generationDone);

const transcript = captureStory();
assert(
  arraysEqual(generatedIds, EXPECTED_GENERATED_IDS),
  `generated u16 sequence drifted: observed ${JSON.stringify(generatedIds)}`,
);
assert(
  arraysEqual(transcript.rows, EXPECTED_STORY_ROWS),
  `story page drifted from the host mirror: ${JSON.stringify(transcript.rows)}`,
);
assert(
  transcript.rows[0].startsWith("Deep in the") && transcript.rows[1].startsWith("forest,"),
  "prompt and continuation must share the page",
);
const writtenRows = EXPECTED_STORY_ROWS.filter((row) => row.trimEnd().length > 0);
const finalCaret = Array.from(gb.read(CARET_OAM, 2));
assert(
  arraysEqual(finalCaret, [16 + 8 * writtenRows.length, 16 + 8 * writtenRows[writtenRows.length - 1].trimEnd().length]),
  `final caret sprite is misplaced: ${JSON.stringify(finalCaret)}`,
);
const rngAfterGeneration = readU16Le(symbols.rng);
const steadyMCycles = generationBoundaryMCycles.slice(1);
const steadyMeanSeconds =
  steadyMCycles.reduce((sum, value) => sum + value, 0) /
  steadyMCycles.length /
  M_CYCLES_PER_SECOND;
assert(
  steadyMeanSeconds <= STEADY_SECONDS_GATE,
  `steady generation ${steadyMeanSeconds.toFixed(3)} s/token exceeds ${STEADY_SECONDS_GATE}`,
);

// THE END holds the whole story until START.
gb.input([]);
const returnedToIdle = stepAndRunTo(symbols.idle, IDLE_FRAME_BUDGET, "THE END idle");
for (let frame = 0; frame < 90; frame += 1) {
  idleFrame([], `THE END frame ${frame}`);
}
const theEndTab = Array.from(gb.read(WINDOW_MAP_BASE + 2, 13))
  .map((tile) => String.fromCharCode(tile))
  .join("");
assert(readU8(symbols.uiState) === UI_STATE_DONE, "THE END state not held");
assert(readU8(symbols.uiPhase) === UI_PHASE_DONE, "THE END phase not held");
assert(theEndTab === "THE END 24/24", `THE END tab reads ${JSON.stringify(theEndTab)}`);
assert(
  arraysEqual(captureStory().rows, EXPECTED_STORY_ROWS),
  "THE END must keep the finished story on the page",
);
assert(readU8(symbols.promptByteLen) === 0, "typed-byte length did not reset");
assert(readU8(symbols.promptTokenLen) === 0, "BPE-token length did not reset");
const framebuffer = Array.from(gb.framebuffer());
assert(framebuffer.length === 160 * 144, `framebuffer has ${framebuffer.length} pixels`);
assert(framebuffer.every((pixel) => pixel >= 0 && pixel <= 3), "invalid DMG palette index");

// START (pure JOYP) leaves THE END: drawer out, page wipe, keyboard back in.
idleFrame(["start"], "THE END/start press");
let newStoryFrames = 1;
while (readU8(symbols.uiState) !== UI_STATE_TYPING) {
  idleFrame([], "new-story transition");
  newStoryFrames += 1;
  assert(newStoryFrames <= 240, "new-story transition did not return to typing");
}
const freshStory = captureStory();
freshStory.rows.forEach((row, index) => {
  const bgRow = STORY_FIRST_ROW + index;
  if (bgRow < 4 || bgRow > 7) {
    assert(row.trim() === "", `fresh page row ${bgRow} is not blank: ${JSON.stringify(row)}`);
  }
});
assert(readU8(symbols.storyLine) === 1 && readU8(symbols.storyCol) === 0, "story cursor did not reset");
assert(readU8(symbols.promptByteLen) === 0, "typed-byte length did not reset");
assert(keyboardInWindow(), "keyboard did not return to the window drawer");
const returnedToTyping = { frames: newStoryFrames, freshRows: freshStory.rows };

globalThis.result = {
  schema: "scifi_champion_b5_e27_interactive_acceptance.v2",
  passed: true,
  prompt: PROMPT,
  expectedPromptIds: EXPECTED_PROMPT_IDS,
  typedPromptBytes,
  promptTokenIds,
  joypPressCount,
  joypIdleFrameCount: typingIdleFrameCount,
  totalIdleFrameCount: idleFrameMCycles.length,
  idleFrameMCycles,
  rngBeforeSubmit,
  rngAfterGeneration,
  firstGeneratedId: generatedIds[0],
  generatedIds,
  warmBoundaryMCycles,
  generationBoundaryMCycles,
  boot,
  tokenize: tokenize.run,
  generationDone,
  returnedToIdle: returnedToIdle.run,
  steadyMeanSeconds,
  theEndTab,
  returnedToTyping,
  transcriptTiles: transcript.tiles,
  transcriptRows: transcript.rows,
  framebufferWidth: 160,
  framebufferHeight: 144,
  framebuffer,
};
