// Ajustes de visualização da câmera, pensados principalmente para o celular:
//  • a área do vídeo assume o formato REAL da câmera (alta no celular em pé, larga no
//    notebook), então a imagem preenche tudo sem faixas pretas e sem cortar o corpo;
//  • a tela é mantida acesa enquanto a câmera monitora (se o celular apagar a tela,
//    o navegador pausa a câmera e a análise de quedas para);
//  • um aviso aparece sobre o vídeo enquanto o modelo de IA ainda está carregando.

export function videoRatio(width, height) {
    if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return null;
    return Math.round((width / height) * 10_000) / 10_000;
}

export function installCameraView(app) {
    const container = app.videoContainer;
    const video = app.camera;
    const loading = document.getElementById("modelLoading");
    let wakeLock = null;
    let wakeLockNoted = false;

    function applyRatio() {
        const ratio = app.cameraStream ? videoRatio(video.videoWidth, video.videoHeight) : null;
        if (ratio) {
            container.style.setProperty("--video-ratio", String(ratio));
            container.classList.add("has-video");
            container.dataset.orientation = ratio < 1 ? "retrato" : "paisagem";
        } else {
            container.style.removeProperty("--video-ratio");
            container.classList.remove("has-video");
            delete container.dataset.orientation;
        }
        // O canvas do esqueleto acompanha o novo tamanho no próximo quadro (prepareCanvas).
    }

    async function keepScreenOn() {
        if (!("wakeLock" in navigator) || wakeLock || document.visibilityState !== "visible") return;
        try {
            wakeLock = await navigator.wakeLock.request("screen");
            wakeLock.addEventListener("release", () => { wakeLock = null; });
            if (!wakeLockNoted) {
                wakeLockNoted = true;
                app.registerEvent?.("Tela mantida acesa enquanto a câmera monitora.");
            }
        } catch (error) {
            wakeLock = null; // bateria fraca ou navegador sem suporte: segue sem travar a tela
        }
    }

    function releaseScreen() {
        wakeLock?.release().catch(() => {});
        wakeLock = null;
    }

    function sync() {
        applyRatio();
        if (loading) loading.hidden = !(app.cameraStream && !app.poseDetector && !app.demoActive);
        if (app.cameraStream) keepScreenOn();
        else releaseScreen();
    }

    for (const eventName of ["loadedmetadata", "resize", "emptied", "playing"]) video.addEventListener(eventName, sync);
    window.addEventListener("orientationchange", () => setTimeout(sync, 300));
    // O navegador solta o bloqueio de tela quando a aba fica oculta; pede de novo ao voltar.
    document.addEventListener("visibilitychange", () => {
        if (document.visibilityState === "visible") sync();
    });
    setInterval(sync, 700);
    sync();
}
