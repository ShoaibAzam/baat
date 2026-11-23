import http.server
import importlib.util
import json
import threading
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path("scripts") / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Handler(http.server.BaseHTTPRequestHandler):
    routes = {"/ok": (200, '{"data": [1]}'), "/key": (401, '{"error": "api key missing"}'),
              "/geo": (451, '{"msg": "not available in your country"}'), "/odd": (200, '{"x": 1}'),
              "/restricted": (200, '{"msg": "service restricted in your region"}')}

    def do_GET(self):
        code, body = self.routes.get(self.path, (404, "{}"))
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def server():
    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_check_data_sources_classification(server, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    m = load("check_data_sources")
    assert m.check("GET", f"{server}/ok", None, "data")[0] == "OK"
    assert m.check("GET", f"{server}/key", None, None)[0] == "NEEDS KEY"
    assert m.check("GET", f"{server}/geo", None, None)[0] == "BLOCKED"
    assert m.check("GET", f"{server}/restricted", None, "data")[0] == "BLOCKED"
    assert m.check("GET", f"{server}/odd", None, "data")[0] == "ERROR"


def test_symbols_file():
    m = load("import_hf_klines")
    syms = m.read_symbols_file(Path("experiments/universes/fresh_v4.txt"))
    assert len(syms) == 106 and "ATOMUSDT" in syms and "BTCUSDT" not in syms and len(set(syms)) == 106
