// Integration test against a running player with the original and refined Fast ROMs.
// Requires Playwright on Node's module path. Uses unique temporary build names.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const {randomUUID} = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");

async function main() {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM});
  const url = process.env.PLAYER_URL || "http://127.0.0.1:8741";
  const name = "browser-test-" + randomUUID();
  const incoming = path.resolve(__dirname, "../../target/player/roms", name + ".gb");
  const errors = [];
  try {
    const page = await browser.newPage({viewport: {width: 1366, height: 768}, hasTouch: true});
    page.on("pageerror", e => errors.push(e.message));
    page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
    await page.goto(url);
    const status = text => page.getByText(text, {exact: true}).waitFor({timeout: 25000});
    const click = id => page.locator("#" + id).click({timeout: 5000});
    const builds = await (await page.request.get(url + "/catalog")).json();
    const refined = builds.find(row => row.name === "Recall Fast · Refined");
    const original = builds.find(row => row.name === "Recall Fast · Original");
    assert.ok(refined && original);
    async function publish(build) {
      const res = await page.request.get(url + "/rom/" + build.id + "/" + build.sha);
      assert.ok(res.ok());
      fs.writeFileSync(incoming + ".tmp", await res.body(), {flag: "wx"});
      fs.renameSync(incoming + ".tmp", incoming);
    }

    if (builds[0].name === "Recall Fast · Orbit") {
      await status("Launching");
      await page.keyboard.press("x");
    }
    await status("Ready");
    await page.locator('[data-speed="1"]').click();
    await click("run");
    await status("Reading");
    await click("toggle");
    await status("Paused");
    const width = async () => (await page.locator("#screen").boundingBox()).width;
    const small = await width();
    await click("reader");
    assert.ok(await width() > small);
    assert.equal(await page.locator("#reader").getAttribute("aria-pressed"), "true");
    await page.waitForTimeout(300);
    assert.equal(await page.locator("#status").innerText(), "Paused");
    await page.locator('[data-speed="0"]').click();
    await click("toggle");
    await status("Finished");
    await click("reader");
    await click("history");
    assert.match(await page.locator("#stories").innerText(), /wisdom/);
    await click("close");
    await page.locator("#rom").selectOption({label: original.name});
    await status("Ready");
    await click("run");
    await status("Finished");
    await click("history");
    assert.match(await page.locator("#stories").innerText(), /Samuel/);
    await click("close");
    console.log("Speed, pause and cross-cartridge history passed");

    await click("reset");
    await status("Ready");
    await page.keyboard.press("ArrowRight");
    await page.keyboard.press("x");
    await page.locator('[data-pad="start"]').tap();
    await status("Finished");
    await click("history");
    assert.match(await page.locator("#stories pre").first().innerText(), /^B/);
    await click("close");
    console.log("Keyboard and touchscreen passed");

    await publish(refined);
    await page.locator("#rom").selectOption({label: name}, {timeout: 7500});
    await status("Ready");
    await page.locator('[data-speed="1"]').click();
    await click("run");
    await status("Reading");
    await publish(original);
    await page.locator("#update").waitFor({state: "visible", timeout: 7500});
    assert.equal(await page.locator("#status").innerText(), "Reading");
    await click("update");
    await status("Ready");
    assert.equal(await page.locator("#info").getAttribute("title"), original.sha);
    console.log("Live discovery, uninterrupted run and replacement passed");

    await page.locator("#file").setInputFiles(incoming);
    await page.locator("#title").filter({hasText: name + ".gb"}).waitFor();
    await status("Ready");
    await page.locator("#prompt").fill("no @ sign");
    assert.ok(await page.locator("#run").isDisabled());
    await click("shuffle");
    assert.ok(await page.locator("#run").isEnabled());
    for (const width of [320, 390, 620, 765, 900, 1024, 1440]) {
      await page.setViewportSize({width, height: 800});
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    }
    assert.deepEqual(errors, []);
    console.log("Local loading, input validation and responsive widths passed");
  } finally {
    await browser.close();
    for (const suffix of ["", ".tmp"]) fs.rmSync(incoming + suffix, {force: true});
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
