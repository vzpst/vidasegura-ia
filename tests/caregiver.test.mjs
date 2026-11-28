import test from "node:test";
import assert from "node:assert/strict";

const { caregiverMessage, randomRoom, toNtfy, fromNtfy, topicFor } = await import(new URL("../js/caregiver.js", import.meta.url));
const now = new Date(2026, 10, 28, 14, 5);
const level = (n, extra = {}) => ({ phase: "EM_ACOMPANHAMENTO", level: n, label: `Nível ${n} · Possível queda`, elapsedSinceImpactMs: 6000, ...extra });

test("avisa uma vez ao entrar em cada nível, não a cada quadro", () => {
    let state = caregiverMessage("OK", { phase: "SEM_EVENTO", level: 0 }, { now });
    assert.equal(state.message, null);
    state = caregiverMessage(state.key, level(1), { now });
    assert.equal(state.message.nivel, 1);
    assert.equal(caregiverMessage(state.key, level(1), { now }).message, null);
    state = caregiverMessage(state.key, level(2), { now });
    assert.equal(state.message.nivel, 2);
    assert.match(state.message.texto, /há 6 s/);
    assert.equal(state.message.hora, "14:05");
});

test("encerramento depois de um aviso manda 'situação normalizada'", () => {
    const after = caregiverMessage("L2:principal", { phase: "ENCERRADO", level: 1, outcome: "PESSOA_INFORMOU_ESTAR_BEM" }, { now });
    assert.equal(after.message.tipo, "encerrado");
    assert.match(after.message.texto, /Estou bem/);
    assert.equal(caregiverMessage("OK", { phase: "ENCERRADO", level: 1, outcome: "RECUPERADA" }, { now }).message, null);
});

test("identifica a pessoa no modo várias pessoas e marca simulação", () => {
    const result = caregiverMessage("OK", level(3, { label: "Pessoa 2 · Nível 3 · Possível queda: prioritária" }), { now, simulation: true });
    assert.equal(result.message.pessoa, "Pessoa 2");
    assert.equal(result.message.titulo, "Nível 3 · Possível queda: prioritária");
    assert.equal(result.message.simulacao, true);
    assert.match(result.message.texto, /imediatamente/);
});

test("código de sala tem 10 caracteres sem ambiguidades", () => {
    assert.match(randomRoom(), /^[a-z2-9]{10}$/);
    assert.equal(topicFor("abc123defg"), "vidasegura-abc123defg");
});

test("aviso vai e volta pelo formato do ntfy sem perder nada (título legível no app ntfy)", () => {
    const { message } = caregiverMessage("OK", { phase: "EM_ACOMPANHAMENTO", level: 2, label: "Pessoa 3 · Nível 2 · Possível queda: atenção",
        elapsedSinceImpactMs: 5000 }, { now, simulation: true, uid: "u1x2y3z4w5" });
    const published = toNtfy("vidasegura-sala123456", message);
    assert.equal(published.title, "[SIMULAÇÃO] Nível 2 · Possível queda: atenção");
    assert.equal(published.priority, 4);
    assert.match(published.message, /^Pessoa 3 · 14:05\n/);
    const received = fromNtfy({ id: "abc", event: "message", ...published });
    assert.deepEqual(received, message);
    const closed = fromNtfy({ event: "message", ...toNtfy("t", { uid: "u9", tipo: "encerrado", nivel: 0, titulo: "Situação normalizada",
        texto: "Encerrado: a pessoa se levantou.", pessoa: "Pessoa monitorada", hora: "14:06", simulacao: false }) });
    assert.equal(closed.tipo, "encerrado");
    assert.equal(closed.simulacao, false);
});
