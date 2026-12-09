// Interactive comparison: Fig. 6's characters, each by the four methods side by side, one shared camera; tabs switch
// the character (also by URL hash, e.g. #rabbit), toggles hide the loops or the wire.
import * as THREE from "three";
import { DATA, METHODS, Panels, buildQuads, fetchBuffer, parseQuads, prepareCharacter } from "./panels.js";

const root = document.getElementById("viewer");
const tabs = root.querySelector(".viewer-tabs");
const status = root.querySelector(".viewer-status");
const showWire = root.querySelector("#viewer-wire");
const showLoops = root.querySelector("#viewer-loops");
let current = null;
const panels = new Panels(root.querySelector(".panel-stage"),
  { cellAspect: () => (current && current.size[2] > 1.2 * Math.max(current.size[0], current.size[1]) ? 1.5 : 1.15) });

function applyToggles() {
  for (const scene of panels.scenes) {
    const wire = scene.getObjectByName("wire");
    const loops = scene.getObjectByName("loops");
    if (wire) wire.visible = showWire.checked;
    if (loops) loops.visible = showLoops.checked;
  }
}

async function show(character) {
  current = character;
  for (const button of tabs.querySelectorAll("button")) button.classList.toggle("is-dark", button.dataset.key === character.key);
  status.textContent = `Loading ${character.name}…`;
  panels.lineMaterials = [];
  const groups = await Promise.all(METHODS.map(async ([method]) =>
    buildQuads(parseQuads(await fetchBuffer(`${DATA}${character.key}_${method}.bin`), character), character, panels)));
  if (current !== character) return;
  panels.show(groups);
  panels.setLabels(METHODS.map(([method, label]) => {
    const info = character.methods[method];
    return `<b class="${method === "ours" ? "ours" : ""}">${label}</b><span>${info.quads.toLocaleString()} quads · ${info.loops} closed loops</span>`;
  }));
  applyToggles();
  // three-quarter view from the front left, as in Fig. 6, a little above the middle to leave room for the labels
  panels.frame(new THREE.Vector3(0, 0, 0.04 * character.size[2]), 0.82 * character.radius, character.azimuth, 8);
  status.textContent = "Drag to rotate, scroll to zoom, right-drag to pan. Colors mark families of parallel edge loops.";
}

async function main() {
  const index = (await (await fetch(`${DATA}index.json`)).json()).map(prepareCharacter);
  for (const character of index) {
    const button = document.createElement("button");
    button.className = "button is-small is-rounded";
    button.dataset.key = character.key;
    button.textContent = character.name;
    button.addEventListener("click", () => show(character));
    tabs.appendChild(button);
  }
  showWire.addEventListener("change", applyToggles);
  showLoops.addEventListener("change", applyToggles);
  show(index.find((c) => `#${c.key}` === window.location.hash) || index[0]);
}

main();
