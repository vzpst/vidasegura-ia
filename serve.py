"""Servidor local do VidaSegura IA sem cache, com canal de avisos para o cuidador.

O `python -m http.server` deixa o navegador guardar versões antigas dos módulos
JavaScript; depois de um `git pull` a página pode continuar rodando o código
velho (ex.: o cartão de quedas preso em "NÃO AVALIADO"). Este servidor manda o
navegador sempre conferir os arquivos.

Também repassa os AVISOS DE QUEDA do computador para o celular do cuidador
(página cuidador.html). Só trafega o texto do aviso — nunca imagem ou vídeo — e
fica apenas na memória do servidor (some ao fechar).

    POST /api/alertas/<sala>              grava um aviso (JSON, até 2 KB)
    GET  /api/alertas/<sala>?depois=<id>  lista os avisos com id maior que <id>

Uso (na pasta do projeto):
    python serve.py            -> http://localhost:8765
    python serve.py 9000       -> outra porta
Para o celular acessar de fora (apresentação), use um túnel HTTPS, por exemplo:
    cloudflared tunnel --url http://localhost:8765
"""

from __future__ import annotations

import functools
import http.server
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOM_PATTERN = re.compile(r"^/api/alertas/([A-Za-z0-9]{6,32})$")
MAX_BODY = 2048
MAX_ALERTS_PER_ROOM = 100
ALLOWED_FIELDS = {"uid": str, "nivel": int, "titulo": str, "texto": str, "pessoa": str, "hora": str, "simulacao": bool, "tipo": str}


class AlertStore:
    """Avisos em memória, separados por sala (código aleatório gerado pelo app)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rooms: dict[str, list[dict]] = {}
        self._next_id = 1

    def add(self, room: str, payload: dict) -> dict:
        alert = {"id": 0, "recebido_em": time.time()}
        for field, kind in ALLOWED_FIELDS.items():
            value = payload.get(field)
            if isinstance(value, kind) and not (kind is int and isinstance(value, bool)):
                alert[field] = value[:300] if isinstance(value, str) else value
        with self._lock:
            alert["id"] = self._next_id
            self._next_id += 1
            alerts = self._rooms.setdefault(room, [])
            alerts.append(alert)
            del alerts[:-MAX_ALERTS_PER_ROOM]
        return alert

    def after(self, room: str, last_id: int) -> list[dict]:
        with self._lock:
            return [alert for alert in self._rooms.get(room, []) if alert["id"] > last_id]


STORE = AlertStore()


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json"}

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        super().end_headers()

    def _json(self, status: int, data) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (nome exigido pela biblioteca)
        url = urlparse(self.path)
        match = ROOM_PATTERN.match(url.path)
        if not match:
            return super().do_GET()
        try:
            last_id = int(parse_qs(url.query).get("depois", ["0"])[0])
        except ValueError:
            last_id = 0
        self._json(200, {"alertas": STORE.after(match.group(1), last_id), "agora": time.time()})

    def do_POST(self) -> None:  # noqa: N802
        match = ROOM_PATTERN.match(urlparse(self.path).path)
        if not match:
            return self._json(404, {"erro": "rota inexistente"})
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            return self._json(413, {"erro": "aviso vazio ou grande demais"})
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self._json(400, {"erro": "JSON inválido"})
        if not isinstance(payload, dict):
            return self._json(400, {"erro": "JSON precisa ser um objeto"})
        self._json(201, STORE.add(match.group(1), payload))

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # Não polui o terminal com as consultas periódicas do celular.
        if "/api/alertas/" in (args[0] if args else "") and "GET" in str(args[0]):
            return
        super().log_message(format, *args)


def make_server(port: int, host: str = "127.0.0.1") -> http.server.ThreadingHTTPServer:
    handler = functools.partial(NoCacheHandler, directory=str(Path(__file__).resolve().parent))
    return http.server.ThreadingHTTPServer((host, port), handler)


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    # No Docker o servidor precisa ouvir em 0.0.0.0 para o Nginx alcançá-lo pela rede do Compose.
    host = os.environ.get("VIDASEGURA_HOST", "127.0.0.1")
    with make_server(port, host) as server:
        print(f"VidaSegura IA em http://localhost:{port}  (Ctrl+C para parar)")
        server.serve_forever()


if __name__ == "__main__":
    main()
