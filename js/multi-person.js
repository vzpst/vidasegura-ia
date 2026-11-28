// Modo "várias pessoas" (experimental): MoveNet MultiPose com rastreamento.
//
// • A pessoa PRINCIPAL continua no fluxo original (painel, rotina, histórico).
//   Ela é mantida enquanto estiver na imagem; ao sair, a maior pessoa vira a principal.
// • Cada pessoa EXTRA ganha uma análise própria e independente: movimento, detecção
//   de queda, níveis de gravidade e atividade — as mesmas funções da principal.
// • O aviso de queda mostra sempre a situação mais grave entre todas as pessoas.

import { createMotionAnalyzer } from "./motion-analysis.js";
import { createFallDetector } from "./fall-detection.js";
import { createFallSeverityTracker } from "./fall-severity.js";
import { activityLabel, createActivityClassifier } from "./activity.js";

export const MULTI_PERSON_CONFIG = Object.freeze({
    maxPeople: 6,
    minimumPoseScore: 0.25,
    forgetAfterMs: 2_000,
    colors: ["#39c99a", "#5ab0de", "#e8a23a", "#c67bd9", "#e46a6a", "#7fc4b8"]
});

function boxArea(pose) {
    const points = (pose?.keypoints ?? []).filter(point => (point.score ?? 0) >= 0.25);
    if (points.length < 2) return 0;
    const xs = points.map(point => point.x);
    const ys = points.map(point => point.y);
    return (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));
}

/** Acompanha quem está na cena e decide a pessoa principal. Não depende do navegador. */
export function createPeopleTracker({ config = MULTI_PERSON_CONFIG, createMonitor = () => null } = {}) {
    const people = new Map();
    let primaryId = null;
    let nextNumber = 1;

    function update(poses, timestamp) {
        const valid = (poses ?? [])
            .filter(pose => (pose?.score ?? 1) >= config.minimumPoseScore)
            .slice(0, config.maxPeople);
        const seen = new Set();
        valid.forEach((pose, index) => {
            const id = pose.id ?? `sem-id-${index}`;
            seen.add(id);
            let person = people.get(id);
            if (!person) {
                person = { id, number: nextNumber++, monitor: createMonitor(), lastSeen: timestamp, pose, status: null };
                people.set(id, person);
            }
            person.pose = pose;
            person.lastSeen = timestamp;
        });
        for (const [id, person] of people) {
            if (!seen.has(id) && timestamp - person.lastSeen > config.forgetAfterMs) {
                person.monitor?.dispose?.();
                people.delete(id);
            }
        }

        const visible = [...people.values()].filter(person => seen.has(person.id));
        let primaryChanged = false;
        if (!visible.some(person => person.id === primaryId)) {
            const largest = visible.sort((a, b) => boxArea(b.pose) - boxArea(a.pose))[0] ?? null;
            primaryChanged = primaryId !== null && largest !== null;
            primaryId = largest?.id ?? null;
        }
        const primary = people.get(primaryId) ?? null;
        return {
            primary: primary && seen.has(primary.id) ? primary : null,
            others: visible.filter(person => person.id !== primaryId).sort((a, b) => a.number - b.number),
            primaryChanged,
            count: visible.length
        };
    }

    function reset() {
        for (const person of people.values()) person.monitor?.dispose?.();
        people.clear();
        primaryId = null;
        nextNumber = 1;
    }

    return { update, reset, people: () => [...people.values()] };
}

/** Análise completa e independente para uma pessoa extra. */
export function createPersonMonitor(app) {
    const motion = createMotionAnalyzer();
    const detector = createFallDetector();
    const severity = createFallSeverityTracker();
    const activity = createActivityClassifier();
    return {
        process(pose, width, height, timestamp = Date.now()) {
            const analysisResult = app.createAnalysisResult(pose, timestamp);
            const sample = motion.recordInference({ pose, analysisResult, videoWidth: width, videoHeight: height });
            const fall = detector.analyze(sample);
            const level = severity.update(fall, sample);
            const posture = analysisResult.posture.state === "INCONCLUSIVA" ? null : analysisResult.posture.state;
            const current = activity.update({ timestamp, posture, keypoints: pose.keypoints, width, height });
            return { posture: analysisResult.posture.state, severity: level, activity: activityLabel(current.id, new Date()) };
        },
        acknowledge: () => severity.acknowledge(Date.now()),
        dispose() { detector.reset(); severity.reset(); }
    };
}

export function installMultiPerson(app) {
    const toggle = document.getElementById("multiPersonToggle");
    const panel = document.getElementById("peoplePanel");
    const list = document.getElementById("peopleList");
    app.multiPersonEnabled = false;
    app.peopleTracker = createPeopleTracker({ createMonitor: () => createPersonMonitor(app) });
    let extraStatuses = [];

    toggle?.addEventListener("change", () => {
        app.multiPersonEnabled = toggle.checked;
        app.peopleTracker.reset();
        extraStatuses = [];
        if (panel) panel.hidden = !toggle.checked;
        renderPeople(null, []);
        app.registerEvent?.(toggle.checked
            ? "Modo várias pessoas ativado (MoveNet MultiPose, experimental)."
            : "Modo uma pessoa ativado (MoveNet SinglePose).");
    });

    // Bloqueia a troca de modo com a câmera ligada: o modelo é escolhido ao iniciar.
    app.syncMultiPersonToggle = () => {
        if (!toggle) return;
        const locked = Boolean(app.cameraStream || app.poseDetector);
        toggle.disabled = locked;
        toggle.closest(".multi-toggle")?.setAttribute("title", locked
            ? "Desligue a câmera para trocar o modo."
            : "Analisa até 6 pessoas ao mesmo tempo (experimental).");
        if (!app.cameraStream && panel && app.multiPersonEnabled) panel.hidden = false;
    };
    setInterval(app.syncMultiPersonToggle, 500);

    app.selectPeople = function(poses, timestamp = Date.now()) {
        const selection = app.peopleTracker.update(poses, timestamp);
        if (selection.primaryChanged) {
            // Outra pessoa passou a ser a principal: o movimento não pode ser comparado com a anterior.
            app.interruptMotionContinuity?.();
            app.interruptFallDetection?.("TROCA_DE_PESSOA_PRINCIPAL", timestamp);
        }
        return selection;
    };

    app.processExtraPeople = function(selection, width, height, timestamp = Date.now()) {
        extraStatuses = selection.others.map(person => {
            person.status = person.monitor.process(person.pose, width, height, timestamp);
            return person;
        });
        renderPeople(selection.primary, extraStatuses);
        // Reavalia o aviso considerando todas as pessoas.
        app.renderFallSeverity?.(app.latestFallSeverity);
    };

    // O aviso mostra o caso mais grave entre a principal e as extras.
    const renderOriginal = app.renderFallSeverity;
    if (renderOriginal) {
        app.renderFallSeverity = function(result) {
            const worst = extraStatuses
                .filter(person => person.status?.severity?.phase === "EM_ACOMPANHAMENTO")
                .sort((a, b) => b.status.severity.level - a.status.severity.level)[0];
            if (app.multiPersonEnabled && worst && worst.status.severity.level > (result?.level ?? 0)) {
                return renderOriginal({ ...worst.status.severity, label: `Pessoa ${worst.number} · ${worst.status.severity.label}` });
            }
            return renderOriginal(result);
        };
    }
    const acknowledgeOriginal = app.acknowledgeFallSeverity;
    if (acknowledgeOriginal) {
        app.acknowledgeFallSeverity = function() {
            const worst = extraStatuses.find(person => person.status?.severity?.level >= 1 &&
                person.status.severity.level > (app.latestFallSeverity?.level ?? 0));
            if (app.multiPersonEnabled && worst) {
                worst.status.severity = worst.monitor.acknowledge();
                app.registerEvent?.(`Pessoa ${worst.number}: aviso encerrado com “Estou bem”.`);
                return app.renderFallSeverity(app.latestFallSeverity);
            }
            return acknowledgeOriginal();
        };
    }

    function stateFor(level) {
        return level >= 3 ? "error" : level === 2 ? "attention" : level === 1 ? "processing" : "success";
    }

    function renderPeople(primary, others) {
        if (!list) return;
        list.replaceChildren();
        if (!app.multiPersonEnabled) return;
        const rows = [];
        if (primary) {
            const severity = app.latestFallSeverity;
            rows.push({ number: primary.number, role: "principal", posture: app.latestAnalysisResult?.posture?.state ?? "—",
                activity: app.latestActivity?.label ?? "—", severity });
        }
        for (const person of others) {
            rows.push({ number: person.number, role: "extra", posture: person.status?.posture ?? "—",
                activity: person.status?.activity ?? "—", severity: person.status?.severity });
        }
        if (!rows.length) {
            const empty = document.createElement("li");
            empty.className = "people-empty";
            empty.textContent = "Nenhuma pessoa na imagem.";
            list.append(empty);
            return;
        }
        for (const row of rows) {
            const item = document.createElement("li");
            item.className = "people-row";
            item.style.setProperty("--person-color", MULTI_PERSON_CONFIG.colors[(row.number - 1) % MULTI_PERSON_CONFIG.colors.length]);
            const level = row.severity?.phase === "EM_ACOMPANHAMENTO" ? row.severity.level : 0;
            item.innerHTML = '<span class="people-badge"></span><div><strong></strong><small></small></div><em></em>';
            item.querySelector(".people-badge").textContent = `P${row.number}`;
            item.querySelector("strong").textContent = `${row.posture}${row.role === "principal" ? " · principal" : ""}`;
            item.querySelector("small").textContent = row.activity;
            const fall = item.querySelector("em");
            fall.textContent = level ? `Nível ${level}` : "Sem queda";
            fall.dataset.state = stateFor(level);
            list.append(item);
        }
    }

    // Desenha os esqueletos das pessoas extras (a principal é desenhada por drawPose).
    app.drawExtraPoses = function(selection) {
        const frame = app.prepareCanvas?.();
        if (!frame) return;
        const ctx = app.poseContext;
        const connections = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];
        const toCanvas = point => ({
            x: frame.offsetX + (app.cameraFacingMode === "user" ? app.camera.videoWidth - point.x : point.x) * frame.scale,
            y: frame.offsetY + point.y * frame.scale
        });
        const label = (person, color) => {
            const nose = person.pose.keypoints[0];
            const top = person.pose.keypoints.filter(point => (point.score ?? 0) >= 0.25).sort((a, b) => a.y - b.y)[0] ?? nose;
            const at = toCanvas(top);
            ctx.font = "700 13px Manrope, sans-serif";
            ctx.fillStyle = color;
            ctx.fillText(`P${person.number}`, at.x - 10, at.y - 12);
        };
        const all = [selection.primary, ...selection.others].filter(Boolean);
        for (const person of all) {
            const color = MULTI_PERSON_CONFIG.colors[(person.number - 1) % MULTI_PERSON_CONFIG.colors.length];
            if (person !== selection.primary) {
                const points = person.pose.keypoints;
                ctx.strokeStyle = color;
                ctx.lineWidth = 3;
                ctx.lineCap = "round";
                for (const [a, b] of connections) {
                    if ((points[a]?.score ?? 0) < 0.25 || (points[b]?.score ?? 0) < 0.25) continue;
                    const p = toCanvas(points[a]);
                    const q = toCanvas(points[b]);
                    ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke();
                }
            }
            label(person, color);
        }
    };

    app.resetPeople = () => {
        app.peopleTracker.reset();
        extraStatuses = [];
        renderPeople(null, []);
    };
}
