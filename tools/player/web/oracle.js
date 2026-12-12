// The 4 x 19 key grid and page-relative shell fields come from
// asm_impl_shell.rs, asm_impl_shell_oracle.rs and asm_impl_state.rs.
export const KEYS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .,!?-':;()\"/\n";
export const PAD = {right: 1, left: 2, up: 4, down: 8, a: 16, b: 32, select: 64, start: 128};

export function shellPage(rom) {
  // Recognize the subword shell's startup clear loop and its page argument.
  // Unknown cartridges still have the ordinary screen and controls.
  if (String.fromCharCode(...rom.slice(0x134, 0x13f)) !== "GBFSUBSHELL") return null;
  const reset = [0x06, 0xc0, 0xaf, 0x22, 0x05, 0x20, 0xfc];
  for (let i = 0x150; i < 0x190; i++) {
    if (rom[i] === 0x21 && rom[i+1] === 0 && rom[i+2] >= 0xc0 && rom[i+2] <= 0xdf &&
        reset.every((v, j) => rom[i+3+j] === v)) return rom[i+2] << 8;
  }
  return null;
}

export function press(gb, mask) {
  // Each edge must span a poll, including the release.
  for (const state of [mask, mask, 0, 0]) gb.frame(state);
}

export function enterPrompt(gb, page, text) {
  if (!page || !text.length || text.length > 20 || ![...text].every(c => KEYS.includes(c))) {
    throw new Error("Use 1–20 characters from the cartridge keyboard.");
  }
  for (const [index, char] of [...text].entries()) {
    const from = gb.read(page + 0x22);
    const to = KEYS.indexOf(char);
    const dx = to % 19 - from % 19;
    const dy = Math.floor(to / 19) - Math.floor(from / 19);
    for (let i = 0; i < Math.abs(dy); i++) press(gb, dy > 0 ? PAD.down : PAD.up);
    for (let i = 0; i < Math.abs(dx); i++) press(gb, dx > 0 ? PAD.right : PAD.left);
    press(gb, PAD.a);
    if (gb.read(page + 0x20) !== index + 1 || gb.read(page + index) !== char.charCodeAt(0)) {
      throw new Error("The cartridge did not accept the prompt. Try the handheld controls.");
    }
  }
  press(gb, PAD.start);
}

export function readStory(gb) {
  const lines = [];
  for (let row = 1; row <= 12; row++) {
    let line = "";
    for (let col = 1; col <= 18; col++) {
      const b = gb.read(0x9800 + row * 32 + col);
      line += b >= 32 && b < 127 ? String.fromCharCode(b) : " ";
    }
    lines.push(line.trimEnd());
  }
  return lines.join("\n").trimEnd();
}
