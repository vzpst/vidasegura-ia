import test from "node:test";
import assert from "node:assert/strict";

const load = path => import(new URL(path, import.meta.url));
const [{ createPeopleTracker, createPersonMonitor }, { installPosture }, { installVisibility }, { demoPose, DEMO_SCENARIOS }] =
    await Promise.all([load("../js/multi-person.js"), load("../js/posture.js"), load("../js/visibility.js"), load("../js/fall-demo.js")]);

const person = (id, scale = 1, dx = 0) => {
    const pose = demoPose(0, () => 0.5);
    return { id, score: 0.8, keypoints: pose.keypoints.map(point => ({ ...point, x: dx + point.x * scale, y: point.y * scale })) };
};

test("a pessoa principal é mantida mesmo quando entra alguém maior", () => {
    const tracker = createPeopleTracker();
    let selection = tracker.update([person(1, 0.6)], 0);
    assert.equal(selection.primary.id, 1);
    selection = tracker.update([person(1, 0.6), person(2, 1.0, 50)], 100);
    assert.equal(selection.primary.id, 1);
    assert.deepEqual(selection.others.map(item => item.number), [2]);
    assert.equal(selection.count, 2);
});

test("se a principal sai, a maior pessoa vira principal e a troca é sinalizada", () => {
    const tracker = createPeopleTracker();
    tracker.update([person(1, 0.6)], 0);
    tracker.update([person(1, 0.6), person(2, 1.0, 50), person(3, 0.4, 300)], 50);
    const selection = tracker.update([person(2, 1.0, 50), person(3, 0.4, 300)], 100);
    assert.equal(selection.primary.id, 2);
    assert.equal(selection.primaryChanged, true);
});

test("quem some por mais de 2 s é esquecido; poses fracas são ignoradas", () => {
    const tracker = createPeopleTracker();
    tracker.update([person(1), person(2, 0.5, 300)], 0);
    tracker.update([person(1)], 1_000);
    assert.equal(tracker.people().length, 2);
    tracker.update([person(1)], 3_500);
    assert.equal(tracker.people().length, 1);
    const weak = { ...person(9), score: 0.1 };
    assert.equal(tracker.update([person(1), weak], 3_600).count, 1);
});

test("uma pessoa extra tem análise de queda própria e independente", () => {
    const app = { camera: { videoWidth: 640, videoHeight: 480 } };
    installPosture(app);
    installVisibility(app);
    const monitor = createPersonMonitor(app);
    let result;
    for (let t = 0; t <= 9_000; t += 33) {
        result = monitor.process(demoPose(DEMO_SCENARIOS.imovel.position(t), () => 0.5), 640, 480, 1_000_000 + t);
    }
    assert.equal(result.severity.phase, "EM_ACOMPANHAMENTO");
    assert.ok(result.severity.level >= 2, `nível ${result.severity.level}`);
    const calm = createPersonMonitor(app);
    for (let t = 0; t <= 6_000; t += 33) result = calm.process(demoPose(0, () => 0.5), 640, 480, 2_000_000 + t);
    assert.equal(result.severity.level, 0);
});
