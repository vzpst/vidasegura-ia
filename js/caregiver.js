// Aviso remoto para o cuidador (experimental).
//
// Quando a gravidade de uma possível queda muda, o app envia SÓ o texto do aviso
// (nunca imagem) por dois caminhos:
//   1. ntfy.sh — serviço público de notificações; funciona em qualquer hospedagem,
//      inclusive sites estáticos como o Netlify. O canal ("tópico") é o código da sala.
//   2. serve.py — quando o app roda pelo servidor local, o aviso também vai por ele.
// O painel do cuidador (cuidador.html) escuta os dois e ignora repetidos.

export const CAREGIVER_CONFIG = Object.freeze({
    endpoint: "./api/alertas/",
    ntfyUrl: "https://ntfy.sh/",
    topicPrefix: "vidasegura-",
    storageRoom: "vidasegura.sala"
});

const OUTCOMES = {
    RECUPERADA_LOGO_APÓS_IMPACTO: "a pessoa se levantou logo após o impacto",
    RECUPERADA: "a pessoa se levantou",
    PESSOA_INFORMOU_ESTAR_BEM: "a pessoa tocou em “Estou bem”"
};

export function randomRoom(random = Math.random, length = 10) {
    const alphabet = "abcdefghjkmnpqrstuvwxyz23456789";
    return Array.from({ length }, () => alphabet[Math.floor(random() * alphabet.length)]).join("");
}

export const topicFor = room => `${CAREGIVER_CONFIG.topicPrefix}${room}`;

function clock(date) {
    return date.toLocaleTimeString("pt-BR", { hour: "2-digit", minute: "2-digit" });
}

/**
 * Decide se a mudança de gravidade gera um aviso. Retorna { key, message|null }.
 * Avisa ao entrar em cada nível de acompanhamento e quando o evento é encerrado.
 */
export function caregiverMessage(previousKey, result, { simulation = false, now = new Date(), uid = randomRoom() } = {}) {
    if (!result) return { key: previousKey, message: null };
    const person = /^Pessoa (\d+) · /.exec(result.label ?? "")?.[1] ?? null;
    const label = (result.label ?? "").replace(/^Pessoa \d+ · /, "");
    if (result.phase === "EM_ACOMPANHAMENTO" && result.level >= 1) {
        const key = `L${result.level}:${person ?? "principal"}`;
        if (key === previousKey) return { key, message: null };
        const seconds = Number.isFinite(result.elapsedSinceImpactMs) ? Math.round(result.elapsedSinceImpactMs / 1000) : null;
        const texto = result.level >= 3
            ? "Posição baixa prolongada ou pessoa imóvel. Verifique imediatamente."
            : result.trackingLost
                ? "A pessoa saiu do campo da câmera após a possível queda e não voltou. Verifique."
                : result.level === 2
                    ? `Continua no chão${seconds !== null ? ` há ${seconds} s` : ""}. Verifique a pessoa.`
                    : "Possível queda detectada. Observando se a pessoa se levanta.";
        return { key, message: { uid, tipo: "queda", nivel: result.level, titulo: label, texto,
            pessoa: person ? `Pessoa ${person}` : "Pessoa monitorada", hora: clock(now), simulacao: simulation } };
    }
    if (result.phase === "ENCERRADO" && previousKey?.startsWith("L")) {
        const outcome = OUTCOMES[result.outcome] ?? "evento encerrado";
        return { key: `E:${result.outcome}`, message: { uid, tipo: "encerrado", nivel: 0, titulo: "Situação normalizada",
            texto: `Encerrado: ${outcome}.`, pessoa: "Pessoa monitorada", hora: clock(now), simulacao: simulation } };
    }
    if (result.phase === "SEM_EVENTO" || result.phase === "ENCERRADO") return { key: previousKey?.startsWith("L") ? previousKey : "OK", message: null };
    return { key: previousKey, message: null };
}

/** Converte o aviso para o formato de publicação JSON do ntfy (título e texto legíveis no app ntfy). */
export function toNtfy(topic, message) {
    return {
        topic,
        title: `${message.simulacao ? "[SIMULAÇÃO] " : ""}${message.titulo}`,
        message: `${message.pessoa} · ${message.hora}\n${message.texto}`,
        priority: message.nivel >= 3 ? 5 : message.nivel === 2 ? 4 : 3,
        tags: [
            message.tipo === "encerrado" ? "white_check_mark" : message.nivel >= 2 ? "rotating_light" : "warning",
            `vs-${message.tipo}`, `vs-n${message.nivel}`, ...(message.simulacao ? ["vs-sim"] : []), `vs-${message.uid}`
        ]
    };
}

/** Caminho inverso, usado pelo painel do cuidador ao receber uma mensagem do ntfy. */
export function fromNtfy(event) {
    const tags = event?.tags ?? [];
    const pick = prefix => tags.find(tag => tag.startsWith(prefix))?.slice(prefix.length);
    const [first = "", ...rest] = String(event?.message ?? "").split("\n");
    const [pessoa, hora] = first.split(" · ");
    const tipo = ["queda", "encerrado", "teste"].find(kind => tags.includes(`vs-${kind}`)) ?? "queda";
    const uid = tags.find(tag => tag.startsWith("vs-") && !["vs-queda", "vs-encerrado", "vs-teste", "vs-sim"].includes(tag) && !/^vs-n\d$/.test(tag))?.slice(3);
    return {
        uid: uid ?? event?.id,
        tipo,
        nivel: Number(pick("vs-n") ?? 0),
        titulo: String(event?.title ?? "Aviso").replace(/^\[SIMULAÇÃO\] /, ""),
        texto: rest.join("\n"),
        pessoa: pessoa || "Pessoa monitorada",
        hora: hora || "",
        simulacao: tags.includes("vs-sim")
    };
}

function storage(key, value) {
    try {
        if (value === undefined) return localStorage.getItem(key);
        localStorage.setItem(key, value);
    } catch (error) {
        return null;
    }
    return value;
}

export function installCaregiver(app) {
    const el = id => document.getElementById(id);
    let room = storage(CAREGIVER_CONFIG.storageRoom);
    if (!room || !/^[a-z0-9]{6,32}$/.test(room)) room = storage(CAREGIVER_CONFIG.storageRoom, randomRoom()) ?? randomRoom();
    let lastKey = "OK";
    let localApi = false;
    let ntfyOk = false;

    const link = () => `${location.origin}${location.pathname.replace(/[^/]*$/, "")}cuidador.html?sala=${room}`;
    const isLocal = () => ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);

    function setStatus() {
        const node = el("caregiverStatus");
        if (!node) return;
        const channels = [ntfyOk && "internet (ntfy)", localApi && "servidor local"].filter(Boolean);
        node.textContent = channels.length ? `Canal ativo: ${channels.join(" + ")}` : "Sem canal de avisos (sem internet?)";
        node.dataset.state = channels.length ? "success" : "error";
    }

    async function send(message) {
        const sent = [];
        const tasks = [
            fetch(CAREGIVER_CONFIG.ntfyUrl, { method: "POST", body: JSON.stringify(toNtfy(topicFor(room), message)), keepalive: true })
                .then(response => { ntfyOk = response.ok; if (response.ok) sent.push("ntfy"); })
                .catch(() => { ntfyOk = false; })
        ];
        if (localApi) {
            tasks.push(fetch(`${CAREGIVER_CONFIG.endpoint}${room}`, {
                method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(message), keepalive: true
            }).then(response => { if (response.ok) sent.push("servidor local"); }).catch(() => {}));
        }
        await Promise.all(tasks);
        el("caregiverLast").textContent = sent.length
            ? `Último aviso enviado às ${message.hora} (${sent.join(" + ")}): ${message.titulo}`
            : "Não foi possível enviar o último aviso: verifique a conexão com a internet.";
        setStatus();
        return sent;
    }
    app.sendCaregiverAlert = send;

    // Observa o que o cartão de gravidade mostra (já com o caso mais grave entre várias pessoas).
    const renderOriginal = app.renderFallSeverity;
    if (renderOriginal) {
        app.renderFallSeverity = function(result) {
            const simulation = Boolean(app.demoActive || app.routineSource === "simulação");
            const { key, message } = caregiverMessage(lastKey, result, { simulation });
            lastKey = key;
            if (message) {
                send(message);
                app.registerEvent?.(`Aviso enviado ao cuidador: ${message.titulo}${message.simulacao ? " (simulação)" : ""}.`);
            }
            return renderOriginal(result);
        };
    }

    function renderSettings() {
        const url = link();
        el("caregiverRoom").textContent = room;
        el("caregiverTopic").textContent = topicFor(room);
        const anchor = el("caregiverLink");
        anchor.href = url;
        anchor.textContent = url;
        el("caregiverLocalWarning").hidden = !isLocal();
        const qr = el("caregiverQr");
        qr.replaceChildren();
        if (window.QRCode) {
            new window.QRCode(qr, { text: url, width: 168, height: 168, colorDark: "#1d2b3a", colorLight: "#ffffff" });
        } else {
            qr.textContent = "QR code indisponível (sem internet para carregar a biblioteca). Use o link abaixo.";
        }
    }

    async function checkChannels() {
        const [ntfy, local] = await Promise.all([
            fetch(`${CAREGIVER_CONFIG.ntfyUrl}v1/health`, { cache: "no-store" }).then(response => response.ok).catch(() => false),
            fetch(`${CAREGIVER_CONFIG.endpoint}${room}?depois=999999999`, { cache: "no-store" })
                .then(response => response.ok && (response.headers.get("content-type") ?? "").includes("json")).catch(() => false)
        ]);
        ntfyOk = ntfy;
        localApi = local;
        setStatus();
    }

    el("caregiverTest")?.addEventListener("click", () => {
        send({ uid: randomRoom(), tipo: "teste", nivel: 2, titulo: "Aviso de teste",
            texto: "Teste do VidaSegura IA: se você está vendo isto, o aviso chegou.",
            pessoa: "Teste", hora: clock(new Date()), simulacao: true });
    });
    el("caregiverNewRoom")?.addEventListener("click", () => {
        room = storage(CAREGIVER_CONFIG.storageRoom, randomRoom()) ?? randomRoom();
        renderSettings();
        app.registerEvent?.("Novo código de sala gerado: celulares antigos deixam de receber os avisos.");
    });
    el("caregiverCopyTopic")?.addEventListener("click", () => {
        navigator.clipboard?.writeText(topicFor(room)).then(() => {
            el("caregiverLast").textContent = `Tópico “${topicFor(room)}” copiado.`;
        }).catch(() => {});
    });

    renderSettings();
    checkChannels();
}
