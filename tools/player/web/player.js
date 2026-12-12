import {KEYS, PAD, shellPage} from "./oracle.js";

const $ = id => document.getElementById(id);
const screen = $("screen").getContext("2d", {alpha: false});
const image = screen.createImageData(160, 144);
const colors = new Uint32Array(image.data.buffer);
const classic = new Uint32Array(new Uint8Array([
  183, 199, 133, 255, 134, 163, 96, 255, 66, 94, 63, 255, 28, 47, 37, 255,
]).buffer);
const orbit = new Uint32Array(new Uint8Array([
  226, 245, 246, 255, 112, 205, 216, 255, 51, 79, 110, 255, 10, 21, 39, 255,
]).buffer);
const examples = ["The ancient dragon", "The alien said", "Leo found a map", "The robot opened",
  "A spaceship landed", "Deep in the forest", "In a magic garden", "A robot named Kim"];
let active, worker, catalog = [], rom, pending, request = 0;
let speed = 0, paused = false, ready = false, shell = false, stage = 0;
const stories = [];
function status(label, state = "") {
  if ($("status").textContent === label) return;
  $("status").textContent = label;
  $("status").dataset.state = state;
}
function error(message = "") {
  $("error").hidden = !message;
  $("error").textContent = message;
}
function refresh() {
  const prompt = $("prompt").value;
  const valid = [...prompt].every(c => KEYS.includes(c));
  $("length").value = prompt.length + " / 20";
  $("run").disabled = !ready || !shell || !prompt || !valid || stage === 1 || stage === 2;
  $("toggle").disabled = !ready;
  $("reset").disabled = !rom;
  $("prompt").setCustomValidity(valid ? "" : "Use characters on the cartridge keyboard.");
  $("toggle").querySelector("use").setAttribute("href", paused ? "#play" : "#pause");
  $("toggle").title = paused ? "Resume" : "Pause";
  $("toggle").setAttribute("aria-label", $("toggle").title);
  $("update").hidden = !active || !catalog.some(r => r.id === active.id && r.sha !== active.sha);
}
function chooseOptions() {
  const list = [...catalog];
  if (active && !list.some(r => r.id === active.id)) list.unshift(active);
  $("rom").replaceChildren(...list.map(r => new Option(r.name, r.id)));
  if (active) $("rom").value = active.id;
  $("rom").disabled = !list.length;
  refresh();
}
async function scan() {
  try {
    const result = await fetch("/catalog");
    if (!result.ok) throw Error();
    const next = await result.json();
    if (JSON.stringify(next) !== JSON.stringify(catalog)) {
      catalog = next;
      chooseOptions();
      if (!active && !pending && catalog.length) load(catalog[0]);
    }
    $("live").textContent = "Builds live";
    $("live").dataset.state = "on";
  } catch {
    $("live").textContent = "Offline";
    $("live").dataset.state = "";
  }
  if (!active && !pending) status("No ROM");
  setTimeout(scan, 3000);
}
function saveStory(text) {
  stories.unshift({name: active.name, sha: active.sha, text});
  stories.length = Math.min(stories.length, 30);
  $("total").textContent = stories.length;
  $("empty").hidden = true;
  $("stories").replaceChildren(...stories.map(record => {
    const item = document.createElement("article");
    const title = document.createElement("b");
    title.textContent = record.name + " · " + record.sha.slice(0, 8);
    const body = document.createElement("pre");
    body.textContent = record.text;
    item.append(title, body);
    return item;
  }));
}
function stop() {
  ready = false;
  releaseAll();
  worker?.terminate();
  worker = null;
  document.querySelector(".handheld").classList.remove("on");
  refresh();
}
function boot(prompt = "") {
  stop();
  error();
  paused = false;
  stage = 0;
  status(prompt ? "Typing" : "Booting", "busy");
  const session = worker = new Worker("/worker.js", {type: "module"});
  const failed = message => {
    if (session !== worker) return;
    stop();
    status("Stopped");
    error(message || "Could not start the emulator. Load a compatible .gb file.");
  };
  session.onerror = e => failed(e.message);
  session.onmessage = ({data}) => {
    if (session !== worker) return;
    if (data.error) return failed(data.error);
    const palette = data.orbit ? orbit : classic;
    for (let i = 0; i < data.pixels.length; i++) {
      colors[i] = palette[data.pixels[i]];
    }
    screen.putImageData(image, 0, 0);
    if (!ready || stage !== data.stage) {
      ready = true;
      shell = data.shell;
      stage = data.stage;
      document.querySelector(".handheld").classList.add("on");
      refresh();
    }
    if (data.story) saveStory(data.story);
    if (paused) return;
    if (stage === 4) status("Launching", "busy");
    else if (stage === 1) status("Reading", "busy");
    else if (stage === 2) status("Writing · " + data.count, "busy");
    else status(stage === 3 ? "Finished" : shell ? "Ready" : "Playing", "on");
  };
  worker.postMessage({rom, speed, prompt, reducedMotion: matchMedia("(prefers-reduced-motion: reduce)").matches});
}
async function load(record, file) {
  if (!record) return;
  const id = ++request;
  pending = true;
  error();
  try {
    let buffer;
    if (file) {
      if (!/\.gb$/i.test(file.name) || file.size > 8388608) throw Error("Choose a .gb file up to 8 MiB.");
      buffer = await file.arrayBuffer();
      const hash = await crypto.subtle.digest("SHA-256", buffer);
      record.sha = Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, "0")).join("");
    } else {
      const response = await fetch("/rom/" + record.id + "/" + record.sha);
      if (!response.ok) throw Error("Build changed during loading. Choose it again.");
      buffer = await response.arrayBuffer();
    }
    if (id !== request) return;
    if (buffer.byteLength !== record.size || record.size < 32768 || record.size % 16384) {
      throw Error("The cartridge size is invalid.");
    }
    active = record;
    rom = new Uint8Array(buffer);
    if (!shellPage(rom)) setSpeed(1);
    $("title").textContent = record.name;
    $("info").textContent = (record.size < 1048576 ? record.size / 1024 + " KiB" :
      record.size / 1048576 + " MiB") + "  ·  " + record.sha.slice(0, 8);
    $("info").title = record.sha;
    chooseOptions();
    screen.clearRect(0, 0, 160, 144);
    boot();
  } catch (e) {
    if (id === request) { error(e.message); chooseOptions(); }
  } finally {
    if (id === request) pending = false;
  }
}

$("rom").onchange = () => load(catalog.find(r => r.id === $("rom").value));
$("update").onclick = () => load(catalog.find(r => r.id === active.id));
$("open").onclick = () => $("file").click();
function local(file) {
  if (file) load({id: "local", name: file.name, size: file.size}, file);
}
$("file").onchange = () => { local($("file").files[0]); $("file").value = ""; };
window.ondragover = e => { e.preventDefault(); $("drop").hidden = false; };
window.ondragleave = e => { if (!e.relatedTarget) $("drop").hidden = true; };
window.ondrop = e => { e.preventDefault(); $("drop").hidden = true; local(e.dataTransfer.files[0]); };
$("shuffle").onclick = () => {
  const options = examples.filter(s => s !== $("prompt").value);
  $("prompt").value = options[Math.floor(Math.random() * options.length)];
  error();
  refresh();
};
$("prompt").oninput = () => {
  refresh();
  error($("prompt").validationMessage);
};
$("prompt-form").onsubmit = e => {
  e.preventDefault();
  if ($("run").disabled) return;
  $("prompt").blur();
  boot($("prompt").value);
  if (matchMedia("(max-width: 860px)").matches) {
    $("screen").scrollIntoView({block: "center"});
  }
};
$("reset").onclick = () => boot();
$("toggle").onclick = () => {
  releaseAll();
  paused = !paused;
  if (paused) status("Paused");
  worker.postMessage({paused});
  refresh();
};
$("reader").onclick = () => {
  const reading = document.querySelector("main").classList.toggle("reading");
  $("reader").setAttribute("aria-pressed", reading);
  if (matchMedia("(max-width: 734px)").matches) $("screen").scrollIntoView({block: "center"});
};
$("history").onclick = () => $("runs").showModal();
$("close").onclick = () => $("runs").close();
function setSpeed(value) {
  speed = value;
  for (const button of $("speeds").children) {
    button.setAttribute("aria-pressed", Number(button.dataset.speed) === speed);
  }
  worker?.postMessage({speed});
}
for (const button of $("speeds").children) {
  button.onclick = () => setSpeed(Number(button.dataset.speed));
}
const keys = {ArrowLeft: "left", ArrowUp: "up", ArrowDown: "down", ArrowRight: "right",
  KeyX: "a", KeyZ: "b", ShiftLeft: "select", ShiftRight: "select", Enter: "start"};
const held = new Map();
function buttonsChanged() {
  const mask = [...held.values()].reduce((bits, key) => bits | PAD[key], 0);
  worker?.postMessage({buttons: mask});
  for (const button of document.querySelectorAll("[data-pad]")) {
    button.classList.toggle("pressed", Boolean(mask & PAD[button.dataset.pad]));
  }
}
function down(id, key) {
  if (!ready || paused || held.has(id)) return;
  held.set(id, key);
  buttonsChanged();
}
function up(id) {
  if (held.delete(id)) buttonsChanged();
}
function releaseAll() {
  held.clear();
  buttonsChanged();
}
for (const button of document.querySelectorAll("[data-pad]")) {
  button.onpointerdown = e => {
    if (e.button !== 0) return;
    e.preventDefault();
    button.setPointerCapture(e.pointerId);
    down(e.pointerId, button.dataset.pad);
  };
  button.onlostpointercapture = button.onpointerup = button.onpointercancel = e => up(e.pointerId);
  button.onclick = e => {
    if (!e.detail) { down("access", button.dataset.pad); up("access"); }
  };
}
window.addEventListener("keydown", event => {
  const key = keys[event.code];
  if (!key || event.ctrlKey || event.metaKey || event.altKey || $("runs").open ||
      event.target.matches("input,select") ||
      (event.code === "Enter" && event.target.matches("button:focus-visible"))) return;
  event.preventDefault();
  down(event.code, key);
});
window.addEventListener("keyup", event => up(event.code));
window.addEventListener("blur", releaseAll);
refresh();
scan();
