// Four views of one character side by side (AutoRemesher, CrossLift, ours, the artist) on one canvas, with one
// shared camera, and the quad meshes they show: the surface, a thin wire, and the closed edge loops as thick lines,
// one color per family of parallel loops. Data: data/<key>_<method>.bin (written by the repository's export script).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";

export const METHODS = [
  ["autoremesher", "AutoRemesher"],
  ["crosslift", "CrossLift"],
  ["ours", "LCQRemesh (ours)"],
  ["artist", "Artist"],
];
export const DATA = "./data/";

export class Panels {
  // `root` holds a <canvas> and a .panel-labels element; `cellAspect` gives each view's height over its width
  constructor(root, { cellAspect = () => 1.15 } = {}) {
    this.root = root;
    this.canvas = root.querySelector("canvas");
    this.labels = root.querySelector(".panel-labels");
    this.cellAspect = cellAspect;
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setScissorTest(true);
    this.camera = new THREE.PerspectiveCamera(22, 1, 0.01, 100);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.lineMaterials = [];
    this.scenes = METHODS.map(() => {
      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0xffffff);
      scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a8a, 1.6));
      const key = new THREE.DirectionalLight(0xffffff, 1.6);
      scene.add(key);
      scene.userData.key = key;
      return scene;
    });
    window.addEventListener("resize", () => this.resize());
    const loop = () => {
      requestAnimationFrame(loop);
      this.render();
    };
    loop();
  }

  columns() {
    return this.root.clientWidth < 700 ? 2 : 4;
  }

  resize() {
    const width = this.root.clientWidth;
    const cols = this.columns();
    const rows = METHODS.length / cols;
    const cell = width / cols;
    const height = Math.round(cell * this.cellAspect() * rows);
    this.canvas.style.height = `${height}px`;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = cell / (height / rows);
    this.camera.updateProjectionMatrix();
    if (this.labels) {
      this.labels.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
      this.labels.style.height = `${height}px`;
    }
    for (const material of this.lineMaterials) material.resolution.set(cell, height / rows);
  }

  // put one object per method into its scene, replacing what was there
  show(objects) {
    this.scenes.forEach((scene, i) => {
      const old = scene.getObjectByName("content");
      if (old) scene.remove(old);
      objects[i].name = "content";
      scene.add(objects[i]);
    });
    this.resize();
  }

  setLabels(html) {
    this.labels.innerHTML = html.map((h) => `<div class="panel-label">${h}</div>`).join("");
  }

  // look at `target` from (azimuth, elevation) degrees about +z (0: the front, looking along +y), `radius` in view
  frame(target, radius, azimuth, elevation) {
    const a = THREE.MathUtils.degToRad(azimuth), e = THREE.MathUtils.degToRad(elevation);
    const towards = new THREE.Vector3(Math.sin(a) * Math.cos(e), -Math.cos(a) * Math.cos(e), Math.sin(e));
    const vertical = THREE.MathUtils.degToRad(this.camera.fov / 2);
    const horizontal = Math.atan(Math.tan(vertical) * this.camera.aspect);
    const distance = radius / Math.sin(Math.min(vertical, horizontal));
    this.controls.target.copy(target);
    this.camera.position.copy(target).addScaledVector(towards, distance);
    this.camera.near = distance / 100;
    this.camera.far = distance * 10;
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }

  render() {
    this.controls.update();
    const renderer = this.renderer;
    const width = renderer.domElement.width / renderer.getPixelRatio();
    const height = renderer.domElement.height / renderer.getPixelRatio();
    const cols = this.columns();
    const rows = METHODS.length / cols;
    const cw = width / cols, ch = height / rows;
    this.scenes.forEach((scene, i) => {
      const x = (i % cols) * cw, y = height - (Math.floor(i / cols) + 1) * ch;
      renderer.setViewport(x, y, cw, ch);
      renderer.setScissor(x, y, cw, ch);
      scene.userData.key.position.copy(this.camera.position).add(new THREE.Vector3(0, 0, 0.5 * this.camera.position.length()));
      renderer.render(scene, this.camera);
    });
  }
}

// ---------------------------------------------------------------------------------------------- quad meshes
const cache = new Map();

export function fetchBuffer(url) {
  if (!cache.has(url)) cache.set(url, fetch(url).then((r) => r.arrayBuffer()));
  return cache.get(url);
}

function reader(buffer, offset) {
  return (Type, count) => {
    const array = new Type(buffer, offset, count);
    offset += count * Type.BYTES_PER_ELEMENT;
    offset += (4 - (offset % 4)) % 4;
    return array;
  };
}

// a character's mesh by one method: positions centred on the character's bounding box
export function parseQuads(buffer, character) {
  const [nv, nt, nw, nl, nf] = new Uint32Array(buffer, 0, 5);
  const take = reader(buffer, 20);
  const quantised = take(Uint16Array, nv * 3);
  const triangles = take(Uint32Array, nt * 3);
  const wire = take(Uint32Array, nw * 2);
  const loops = take(Uint32Array, nl * 2);
  const family = take(Uint16Array, nl);
  const colors = take(Uint8Array, nf * 3);
  const positions = new Float32Array(nv * 3);
  for (let i = 0; i < nv * 3; i++) {
    const axis = i % 3;
    positions[i] = character.lower[axis] + (quantised[i] / 65535) * character.size[axis] - character.centre[axis];
  }
  return { positions, triangles, wire, loops, family, colors };
}

export function prepareCharacter(character) {
  character.centre = character.lower.map((l, i) => l + character.size[i] / 2);
  character.radius = 0.5 * Math.hypot(...character.size);
  return character;
}

// the surface, the wire (`name = "wire"`) and the loops (`name = "loops"`)
export function buildQuads(data, character, panels) {
  const group = new THREE.Group();
  const surface = new THREE.BufferGeometry();
  surface.setAttribute("position", new THREE.BufferAttribute(data.positions, 3));
  surface.setIndex(new THREE.BufferAttribute(data.triangles, 1));
  surface.computeVertexNormals();
  group.add(new THREE.Mesh(surface, new THREE.MeshStandardMaterial({
    color: 0xececec, roughness: 0.75, metalness: 0.0, side: THREE.DoubleSide,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
  })));

  // a typical edge length, to lift the lines off the surface
  let total = 0;
  const samples = Math.min(2000, data.wire.length / 2);
  for (let i = 0; i < samples; i++) {
    const a = data.wire[2 * i] * 3, b = data.wire[2 * i + 1] * 3;
    total += Math.hypot(data.positions[a] - data.positions[b], data.positions[a + 1] - data.positions[b + 1],
      data.positions[a + 2] - data.positions[b + 2]);
  }
  const h = samples ? total / samples : character.radius / 100;
  const normals = surface.getAttribute("normal").array;
  const lifted = (amount) => {
    const out = new Float32Array(data.positions.length);
    for (let i = 0; i < out.length; i++) out[i] = data.positions[i] + amount * h * normals[i];
    return out;
  };

  const wireGeometry = new THREE.BufferGeometry();
  wireGeometry.setAttribute("position", new THREE.BufferAttribute(lifted(0.03), 3));
  wireGeometry.setIndex(new THREE.BufferAttribute(data.wire, 1));
  // dense meshes would turn grey under a full-strength wire: fade it with the face count
  const opacity = Math.min(1, Math.max(0.12, 9000 / Math.max(1, data.triangles.length / 2)));
  const wire = new THREE.LineSegments(wireGeometry,
    new THREE.LineBasicMaterial({ color: 0x9a9a9a, transparent: true, opacity }));
  wire.name = "wire";
  group.add(wire);

  const edges = data.loops.length / 2;
  if (edges) {
    const points = lifted(0.08);
    const segment = new Float32Array(edges * 6);
    const color = new Float32Array(edges * 6);
    // the palette is sRGB; three.js wants linear colors
    const palette = [];
    for (let f = 0; f < data.colors.length / 3; f++) {
      palette.push(new THREE.Color().setRGB(data.colors[3 * f] / 255, data.colors[3 * f + 1] / 255, data.colors[3 * f + 2] / 255,
        THREE.SRGBColorSpace));
    }
    for (let e = 0; e < edges; e++) {
      const f = data.family[e];
      const c = palette[f];
      for (let end = 0; end < 2; end++) {
        const v = data.loops[2 * e + end], o = 6 * e + 3 * end;
        segment[o] = points[3 * v]; segment[o + 1] = points[3 * v + 1]; segment[o + 2] = points[3 * v + 2];
        color[o] = c.r; color[o + 1] = c.g; color[o + 2] = c.b;
      }
    }
    const geometry = new LineSegmentsGeometry();
    geometry.setPositions(segment);
    geometry.setColors(color);
    // in pixels, so the loops stay visible zoomed out; thinner on fine meshes, where they would merge
    const material = new LineMaterial({ vertexColors: true, linewidth: Math.min(2.4, Math.max(0.9, (110 * h) / character.radius)) });
    panels.lineMaterials.push(material);
    const loops = new LineSegments2(geometry, material);
    loops.name = "loops";
    group.add(loops);
  }
  return group;
}
