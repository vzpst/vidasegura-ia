// Integração do modo várias pessoas com o aviso de queda (DOM mínimo simulado).
import test from "node:test";
import assert from "node:assert/strict";
const root = new URL("../js/", import.meta.url).href;
const elements = {};
const makeEl = id => ({
    id, hidden: true, disabled: false, checked: false, textContent: "", dataset: {}, style: { setProperty() {} },
    listeners: {}, children: [],
    addEventListener(type, fn) { this.listeners[type] = fn; },
    replaceChildren() { this.children = []; }, append(child) { this.children.push(child); },
    closest() { return null; }, setAttribute() {}, querySelector() { return makeEl("q"); }
});
globalThis.document = {
    getElementById: id => (elements[id] ??= makeEl(id)),
    createElement: () => { const e = makeEl("li"); e.innerHTML = ""; return e; }
};
globalThis.setInterval = () => 0;

const { installMultiPerson } = await import(root + "multi-person.js");
const { installPosture } = await import(root + "posture.js");
const { installVisibility } = await import(root + "visibility.js");
const { demoPose, DEMO_SCENARIOS } = await import(root + "fall-demo.js");

const rendered = [];
const app = {
    camera: { videoWidth: 640, videoHeight: 480 },
    latestFallSeverity: { level: 0, phase: "SEM_EVENTO", label: "Sem evento" },
    renderFallSeverity: result => rendered.push(result),
    acknowledgeFallSeverity: () => "primary-ack",
    registerEvent: () => {}, interruptMotionContinuity() {}, interruptFallDetection() {},
    prepareCanvas: () => null
};
installPosture(app);
installVisibility(app);
installMultiPerson(app);
elements.multiPersonToggle.checked = true;
elements.multiPersonToggle.listeners.change();

const standing = { ...demoPose(0, () => 0.5), id: 1, score: 0.8 };
let t = 0;
for (; t <= 9_000; t += 33) {
    const falling = { ...demoPose(DEMO_SCENARIOS.imovel.position(t), () => 0.5), id: 2, score: 0.8 };
    // P1 é a maior (escala 1); P2 cai.
    const selection = app.selectPeople([standing, { ...falling, keypoints: falling.keypoints.map(p => ({ ...p, x: p.x * 0.7 + 300, y: p.y * 0.7 })) }], 1e6 + t);
    app.processExtraPeople(selection, 640, 480, 1e6 + t);
}

test("queda de uma pessoa extra aparece no aviso com o número dela e 'Estou bem' encerra", () => {
    const last = rendered.at(-1);
    assert.match(last.label, /^Pessoa 2 · Nível 2/);
    assert.equal(last.alarm, "aviso");
    assert.equal(elements.peopleList.children.length, 2);
    app.acknowledgeFallSeverity();
    assert.equal(rendered.at(-1).level, 0);
});
