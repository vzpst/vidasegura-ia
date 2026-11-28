// Aviso remoto para o cuidador (experimental).
//
// Quando a gravidade de uma possível queda muda, o app envia SÓ o texto do aviso
// (nunca imagem) para o serve.py, que o repassa ao celular do cuidador aberto em
// cuidador.html. Opcionalmente, também publica no ntfy (app gratuito de
// notificações), para o aviso chegar com o celular bloqueado.

export const CAREGIVER_CONFIG = Object.freeze({
    endpoint: "./api/alertas/",
    ntfyUrl: "https://ntfy.sh/",
    storageRoom: "vidasegura.sala",
    storageNtfy: "vidasegura.ntfy"
});

const OUTCOMES = {
    RECUPERADA_LOGO_APÓS_IMPACTO: "a pessoa se levantou logo após o impacto",
    RECUPERADA: "a pessoa se levantou",
    PESSOA_INFORMOU_ESTAR_BEM: "a pessoa tocou em “Estou bem”"
};

export function randomRoom(random = Math.random) {
    const alphabet = "abcdefghjkmnpqrstuvwxyz23456789";
    return Array.from({ length: 8 }, () => alphabet[Math.floor(random() * alphabet.length)]).join("");
}

function clock(date) {
    return date.toLocaleTimeString("pt-BR", { hour: "2-digit", minute: "2-digit" });
}

/**
 * Decide se a mudança de gravidade gera um aviso. Retorna { key, message|null }.
 * Avisa ao entrar em cada nível de acompanhamento e quando o evento é encerrado.
 */
export function caregiverMessage(previousKey, result, { simulation = false, now = new Date() } = {}) {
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
        return { key, message: { tipo: "queda", nivel: result.level, titulo: label, texto,
            pessoa: person ? `Pessoa ${person}` : "Pessoa monitorada", hora: clock(now), simulacao: simulation } };
    }
    if (result.phase === "ENCERRADO" && previousKey?.startsWith("L")) {
        const outcome = OUTCOMES[result.outcome] ?? "evento encerrado";
        return { key: `E:${result.outcome}`, message: { tipo: "encerrado", nivel: 0, titulo: "Situação normalizada",
            texto: `Encerrado: ${outcome}.`, pessoa: "Pessoa monitorada", hora: clock(now), simulacao: simulation } };
    }
    if (result.phase === "SEM_EVENTO" || result.phase === "ENCERRADO") return { key: previousKey?.startsWith("L") ? previousKey : "OK", message: null };
    return { key: previousKey, message: null };
}

function storage(key, value) {
    try {
        if (value === undefined) return localStorage.getItem(key);
        if (value === null) localStorage.removeItem(key);
        else localStorage.setItem(key, value);
    } catch (error) {
        return null;
    }
    return value;
}

export function installCaregiver(app) {
    const el = id => document.getElementById(id);
    let room = storage(CAREGIVER_CONFIG.storageRoom);
    if (!room || !/^[a-z0-9]{6,32}$/.test(room)) room = storage(CAREGIVER_CONFIG.storageRoom, randomRoom()) ?? randomRoom();
    let ntfyTopic = storage(CAREGIVER_CONFIG.storageNtfy) ?? "";
    let lastKey = "OK";
    let channelOk = false;

    const link = () => `${location.origin}${location.pathname.replace(/[^/]*$/, "")}cuidador.html?sala=${room}`;
    const isLocal = () => ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);

    function setStatus(text, state) {
        const node = el("caregiverStatus");
        if (!node) return;
        node.textContent = text;
        node.dataset.state = state;
    }

    async function send(message) {
        const results = [];
        try {
            const response = await fetch(`${CAREGIVER_CONFIG.endpoint}${room}`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(message),
                keepalive: true
            });
            results.push(response.ok ? "painel" : null);
            channelOk = response.ok;
        } catch (error) {
            channelOk = false;
        }
        if (ntfyTopic) {
            try {
                const response = await fetch(CAREGIVER_CONFIG.ntfyUrl, {
                    method: "POST",
                    body: JSON.stringify({
                        topic: ntfyTopic,
                        title: `${message.simulacao ? "[SIMULAÇÃO] " : ""}${message.titulo}`,
                        message: `${message.pessoa} · ${message.hora}\n${message.texto}`,
                        priority: message.nivel >= 3 ? 5 : message.nivel === 2 ? 4 : 3,
                        tags: [message.tipo === "encerrado" ? "white_check_mark" : message.nivel >= 2 ? "rotating_light" : "warning"]
                    })
                });
                results.push(response.ok ? "ntfy" : null);
            } catch (error) {
                // Sem internet ou tópico inválido: o painel local continua funcionando.
            }
        }
        const sent = results.filter(Boolean);
        el("caregiverLast").textContent = sent.length
            ? `Último aviso enviado às ${message.hora} (${sent.join(" + ")}): ${message.titulo}`
            : "Não foi possível enviar o último aviso. Verifique se o app foi aberto pelo serve.py.";
        setStatus(channelOk ? "Canal de avisos ativo" : "Canal de avisos indisponível", channelOk ? "success" : "error");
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
        el("ntfyTopic").value = ntfyTopic;
    }

    async function checkChannel() {
        try {
            const response = await fetch(`${CAREGIVER_CONFIG.endpoint}${room}?depois=999999999`, { cache: "no-store" });
            channelOk = response.ok && (response.headers.get("content-type") ?? "").includes("json");
        } catch (error) {
            channelOk = false;
        }
        setStatus(channelOk ? "Canal de avisos ativo" : "Canal de avisos indisponível — abra o app com python serve.py",
            channelOk ? "success" : "error");
    }

    el("caregiverTest")?.addEventListener("click", () => {
        send({ tipo: "teste", nivel: 2, titulo: "Aviso de teste", texto: "Teste do VidaSegura IA: se você está vendo isto, o aviso chegou.",
            pessoa: "Teste", hora: clock(new Date()), simulacao: true });
    });
    el("caregiverNewRoom")?.addEventListener("click", () => {
        room = storage(CAREGIVER_CONFIG.storageRoom, randomRoom()) ?? randomRoom();
        renderSettings();
        app.registerEvent?.("Novo código de sala gerado: celulares antigos deixam de receber os avisos.");
    });
    el("ntfySave")?.addEventListener("click", () => {
        const value = el("ntfyTopic").value.trim();
        if (value && !/^[A-Za-z0-9_-]{6,64}$/.test(value)) {
            el("caregiverLast").textContent = "Tópico ntfy inválido: use 6 a 64 letras, números, - ou _.";
            return;
        }
        ntfyTopic = value;
        storage(CAREGIVER_CONFIG.storageNtfy, value || null);
        el("caregiverLast").textContent = value ? `Notificações ntfy ativadas no tópico “${value}”.` : "Notificações ntfy desativadas.";
    });

    renderSettings();
    checkChannel();
}
