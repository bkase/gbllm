# Pocket Oracle player

Run the local cartridges in a GameRoy WebAssembly worker. The screen shows
the emulator's 160 × 144 framebuffer. Inference, tokenization, RNG and rendering
all run inside the ROM. The player discards audio and does not persist SRAM.

## Start

From the repository root, with Python 3.10+, Rust and Cargo installed, run

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.127 --locked
python3 tools/player/serve.py
```

Open [the player](http://127.0.0.1:8741/) in a browser on this host. The
server listens only on loopback. After the first build, use `--no-build` to
reuse the compiled worker. Stop the server with Ctrl+C. The Rust wrapper
has a separate lockfile so its web build can use the same GameRoy revision
as gbf-emu without the native runner's tracing overhead.

## Try a build

**Recall Fast · Orbit** uses the Refined model with a new cartridge interface.
Place its build at `student_scifi_fast_refined/Pocket-Oracle-Orbit.gb` under
the artifacts directory for it to appear first. Press any handheld button
to skip the 96-frame launch. **Run prompt** and the browser's reduced-motion
preference fast-forward the launch automatically.

The top bar counts completed prompt tokens while reading, then generated
tokens while writing. The lower bar estimates the next pass from previous
timings. It stops short of full until the model actually finishes the pass.
**Reading view** hides the handheld controls and enlarges the live screen.
Toggle it again to return. Keyboard shortcuts work in either view.

* Use **Cartridge** to switch builds. **Load ROM** and drag-and-drop open a
  local `.gb` in the browser without uploading it. The eight hex digits
  under the title identify the cartridge's SHA-256 digest.
* **Run prompt** starts a fresh copy, sends D-pad and A presses to enter up
  to 20 characters, checks the cartridge's input buffer and presses Start.
  The dice button picks another example prompt. Run the same prompt on
  different cartridges and compare the finished pages in **Run history**.
  The most recent 30 pages stay in memory until you reload or close the tab.
* **Max** runs generation as fast as the worker allows. Use **1×** for
  normal emulated speed. The menu stays at normal speed. Prompt entry is
  accelerated at every speed. Pause and reset are next to the speed control.
* Use the handheld buttons, or arrow keys to move, X for A, Z for B,
  Enter for Start and Shift for Select. At THE END, Start returns to typing.
  Keyboard shortcuts are inactive inside the prompt and cartridge picker.

## Iterate

The player checks for changes every three seconds. Save finished ROMs to
`target/player/roms/` or `artifacts/builds/`, or pass one or more
`--watch /path/to/builds` options. Each directory exposes its immediate
regular `.gb` files. For a new build, write a temporary file in that
directory and rename it when complete. For example, with the server running,

```sh
cp /path/to/finished.gb target/player/roms/next.tmp
mv target/player/roms/next.tmp target/player/roms/next.gb
```

New names appear in the picker. Replacing the active file offers **Reload**
without interrupting the current run. Files loaded via the browser picker
must be selected again to pick up changes.

The server also discovers known Recall builds in
`~/gbllm-spark/training/artifacts` (override with `--artifacts DIR`) and
the local refinement runs in `target/refast`. ROMs and compiled WASM are
local build outputs, outside source control.

Prompt automation and history target this project's current GBFSUBSHELL
keyboard and memory layout. The player locates the shell page from the
startup clear loop. It observes the UI phase and reads the 12 × 18 tile
story area used by the native verifier, including ROM line wrapping.
Unrecognized cartridges start at 1× with manual controls only.

## Verification

Run these from the repository root after building the worker.

```sh
python3 -m unittest discover -s tools/player
cargo fmt --manifest-path tools/player/Cargo.toml --check
cargo clippy --manifest-path tools/player/Cargo.toml --locked \
  --target wasm32-unknown-unknown --target-dir target/player -- -D warnings
node tools/player/check.mjs ~/gbllm-spark/training/artifacts/student_scifi_fast_refined/rom.gb
node tools/player/check.mjs ~/gbllm-spark/training/artifacts/student_scifi_fast_refined/Pocket-Oracle-Orbit.gb --orbit
```

The Node checks require Node 22.7+ and the respective ROMs. They send real
joypad input and check the 24-token dragon story, Start reset and a
20-character punctuation prompt. For browser integration, use a running
player with Refined and Original installed, and Playwright on Node's module
path. Run `node tools/player/browser-test.cjs`. Set `CHROMIUM` to override
the browser executable. This test briefly publishes a unique test cartridge
under `target/player/roms`, checks replacement while generating, and removes
it on exit.
