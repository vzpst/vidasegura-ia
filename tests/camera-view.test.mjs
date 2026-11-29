import test from "node:test";
import assert from "node:assert/strict";

const { videoRatio } = await import(new URL("../js/camera-view.js", import.meta.url));

test("formato da área do vídeo segue a câmera: retrato no celular, paisagem no notebook", () => {
    assert.equal(videoRatio(480, 640), 0.75);
    assert.equal(videoRatio(1080, 1920), 0.5625);
    assert.equal(videoRatio(1280, 720), 1.7778);
    assert.equal(videoRatio(0, 480), null);
    assert.equal(videoRatio(undefined, 480), null);
});
