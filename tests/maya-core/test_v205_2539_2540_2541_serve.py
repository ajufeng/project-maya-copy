# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""Regression tests for #2540 (LAN Host protection), #2539 (served model name parity), and #2541 (inventory)."""

from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import paths as maya_paths, resources, serve  # noqa: E402
from maya_app.serve.supervisor import ModelRuntimeSpec  # noqa: E402


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    body: Optional[bytes] = None,
    host_header: Optional[str] = None,
    connect_host: str = "127.0.0.1",
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection(connect_host, port, timeout=10.0)
    try:
        hdrs = dict(headers or {})
        hdrs.setdefault("Host", host_header or f"{connect_host}:{port}")
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, raw
    finally:
        conn.close()


class _StubSlotHandle:
    def __init__(self) -> None:
        self.rid = 1
        self.slot_id = 0
        self.finished = threading.Event()

    def stop(self) -> None:
        pass

    def iter_events(self, timeout: float = 30.0) -> Any:
        _ = timeout
        yield types.SimpleNamespace(kind="tok", token_id=65)
        self.finished.set()
        yield types.SimpleNamespace(
            kind="done",
            done=serve.DoneStats(
                finish="stop",
                generated=1,
                prompt_ms=1.0,
                decode_ms=1.0,
            ),
        )


class _StubEngine:
    def __init__(self, *, model_id: str = "ds4", running: bool = True) -> None:
        self._running = running
        self.info: Dict[str, Any] = {"arch": model_id}
        self.max_context = 4096
        self.parallel = 1
        self.command = ["maya-core", "--serve"]
        self.env: Dict[str, str] = {}

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> Any:
        self._running = True
        return serve.ReadyHandshake(max_context=4096, can_stop=True, can_pause=False, parallel=1, raw="READY", info={})

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok" if self._running else "unloaded",
            "running": self._running,
            "max_context": self.max_context,
            "parallel": self.parallel,
            "active_slots": 0,
        }

    def generate(self, req: Any, *, slot_timeout: float = 30.0) -> _StubSlotHandle:
        _ = (req, slot_timeout)
        return _StubSlotHandle()

    def close(self) -> None:
        self._running = False


def _make_server(
    td: str,
    *,
    host: str = "127.0.0.1",
    model_id: str = "ds4",
    api_key: Optional[str] = None,
    control_api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    api_aliases: Sequence[str] = (),
    accept_any_model_name: bool = False,
    allowed_hosts: Sequence[str] = (),
    active_config_file: Optional[str] = None,
    initial_spec: Optional[ModelRuntimeSpec] = None,
) -> serve.MayaHTTPServer:
    paths = maya_paths.resolve_paths(data_dir=Path(td) / "v2-data")
    paths.ensure_dirs()
    eng = _StubEngine(model_id=model_id, running=True)
    return serve.create_server(
        eng,
        host=host,
        port=0,
        model_id=model_id,
        enable_web_ui=True,
        api_key=api_key,
        control_api_key=control_api_key,
        configs_dir=paths.managed_configs_dir,
        settings_file=paths.settings_file,
        models_dir=paths.models_dir,
        library_file=paths.library_file,
        data_dir=paths.data_dir,
        lazy_load=False,
        require_control_session=True,
        production=False,
        model_name=model_name,
        api_aliases=api_aliases,
        accept_any_model_name=accept_any_model_name,
        allowed_hosts=allowed_hosts,
        active_config_file=active_config_file,
        initial_spec=initial_spec,
    )


class TestIssue2540LanHostHeaderProtection(unittest.TestCase):
    """Issue #2540: LAN WebUI Host handling on 0.0.0.0 / :: / LAN binds with DNS-rebinding defense."""

    def test_wildcard_bind_allows_lan_literals_mdns_hostname_and_configured_hosts_rejects_public_domains(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2540-wild-") as td:
            srv = _make_server(
                td,
                host="0.0.0.0",
                api_key=None,
                allowed_hosts=("maya.mydomain.com", "*.corp.example"),
            )
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                local_hostname = socket.gethostname().strip().rstrip(".").lower()
                allowed_cases = [
                    f"192.168.1.50:{bp}",
                    "10.0.0.15",
                    f"[fd00::1]:{bp}",
                    "[fe80::1]",
                    f"workstation.local:{bp}",
                    "maya.proxy.local",
                    f"box.lan:{bp}",
                    "maya.home.arpa",
                    f"maya.mydomain.com:{bp}",
                    "maya.mydomain.com",
                    "app.corp.example:8443",
                ]
                if local_hostname and "." not in local_hostname:
                    allowed_cases.append(f"{local_hostname}:{bp}")
                elif local_hostname:
                    allowed_cases.append(f"{local_hostname}:{bp}")
                    allowed_cases.append(f"{local_hostname.split('.', 1)[0]}:{bp}")

                for good_host in allowed_cases:
                    with self.subTest(good_host=good_host):
                        st_idx, _, _ = _http_req(bp, "GET", "/", host_header=good_host)
                        self.assertEqual(st_idx, 200, f"GET / rejected valid LAN/allowed Host {good_host!r}")
                        st_mod, _, _ = _http_req(bp, "GET", "/v1/models", host_header=good_host)
                        self.assertEqual(st_mod, 200, f"GET /v1/models rejected valid Host {good_host!r}")
                        st_opt, _, _ = _http_req(
                            bp,
                            "OPTIONS",
                            "/v1/chat/completions",
                            headers={"Origin": f"http://{good_host}"},
                            host_header=good_host,
                        )
                        self.assertEqual(st_opt, 204, f"OPTIONS rejected valid Host {good_host!r}")

                # Arbitrary untrusted public domains MUST be rejected (DNS-rebinding defense).
                untrusted_domains = (
                    f"evil.com:{bp}",
                    "evil.com",
                    f"attacker.org:{bp}",
                    f"rebind.192.168.1.50.nip.io:{bp}",
                    f"evil.example:{bp}",
                    "evilcorp.example:8443",
                    "corp.example:8443",
                    f"0.0.0.0:{bp}",
                    f"[::]:{bp}",
                )
                for bad_host in untrusted_domains:
                    with self.subTest(bad_host=bad_host):
                        for method, ep in (("GET", "/"), ("GET", "/health"), ("GET", "/v1/models"), ("OPTIONS", "/v1/chat/completions")):
                            st_bad, _, raw_bad = _http_req(bp, method, ep, host_header=bad_host)
                            self.assertEqual(st_bad, 403, f"{method} {ep} must reject untrusted Host {bad_host!r}: {raw_bad!r}")
                            self.assertIn(b"invalid Host header", raw_bad)
            finally:
                srv.stop()

    def test_wildcard_bind_with_api_key_serves_webui_on_lan_host_and_honors_allowed_hosts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2540-key-") as td:
            srv = _make_server(
                td,
                host="0.0.0.0",
                api_key="secret-v1-key",
                allowed_hosts=("webui.trusted.example",),
            )
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                # Static WebUI shell and assets load over LAN IP / .local without 'invalid Host header'
                # and NEVER inject session tokens when api_key is configured.
                for lan_host in (f"192.168.1.50:{bp}", f"popos.local:{bp}", f"[fd00::2]:{bp}"):
                    st_idx, _, raw_idx = _http_req(bp, "GET", "/", host_header=lan_host)
                    self.assertEqual(st_idx, 200, f"GET / failed on {lan_host}: {raw_idx!r}")
                    self.assertNotIn(b"maya-session-token", raw_idx)
                    st_js, _, _ = _http_req(bp, "GET", "/web/app.js", host_header=lan_host)
                    self.assertEqual(st_js, 200)

                # Untrusted public domain is still rejected on GET / even with api_key set.
                st_evil, _, raw_evil = _http_req(bp, "GET", "/", host_header=f"evil.com:{bp}")
                self.assertEqual(st_evil, 403)
                self.assertIn(b"invalid Host header", raw_evil)

                # Explicitly configured allowed_host can also mint a session with the API key.
                st_sess, _, raw_sess = _http_req(
                    bp,
                    "POST",
                    "/api/session",
                    headers={
                        "Origin": f"https://webui.trusted.example",
                        "Sec-Fetch-Site": "same-origin",
                    },
                    body=json.dumps({"api_key": "secret-v1-key"}).encode("utf-8"),
                    host_header="webui.trusted.example",
                )
                self.assertEqual(st_sess, 200, raw_sess)
            finally:
                srv.stop()

    def test_loopback_bind_remains_strict_even_with_allowed_hosts_and_env(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2540-lb-") as td:
            with mock.patch.dict(os.environ, {"MAYA_ALLOWED_HOSTS": "maya.mydomain.com,*"}):
                srv = _make_server(
                    td,
                    host="127.0.0.1",
                    api_key=None,
                    allowed_hosts=("maya.mydomain.com", "192.168.1.50"),
                )
                srv.start_background()
                try:
                    bp = int(srv.bound_port)
                    for bad_host in (
                        f"192.168.1.50:{bp}",
                        f"mybox.local:{bp}",
                        f"maya.mydomain.com:{bp}",
                        f"evil.com:{bp}",
                        "127.0.0.1",
                    ):
                        st, _, raw = _http_req(bp, "GET", "/", host_header=bad_host)
                        self.assertEqual(st, 403, f"loopback bind must reject {bad_host!r}")
                        self.assertIn(b"invalid Host header", raw)

                    st_ok, _, _ = _http_req(bp, "GET", "/", host_header=f"127.0.0.1:{bp}")
                    self.assertEqual(st_ok, 200)
                finally:
                    srv.stop()

    def test_env_allowed_hosts_allows_configured_domain_on_wildcard_bind(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2540-env-") as td:
            with mock.patch.dict(os.environ, {"MAYA_ALLOWED_HOSTS": "proxy.example.net, *.home.example.org"}):
                srv = _make_server(td, host="0.0.0.0", api_key=None)
                srv.start_background()
                try:
                    bp = int(srv.bound_port)
                    st1, _, _ = _http_req(bp, "GET", "/", host_header="proxy.example.net")
                    self.assertEqual(st1, 200)
                    st2, _, _ = _http_req(bp, "GET", "/", host_header="ai.home.example.org:8443")
                    self.assertEqual(st2, 200)
                    st3, _, _ = _http_req(bp, "GET", "/", host_header="other.example.org")
                    self.assertEqual(st3, 403)
                finally:
                    srv.stop()


class TestIssue2539ServedModelNameAndAliasParity(unittest.TestCase):
    """Issue #2539: v1.2.48 served model_name, standard v1 slugs, api_aliases, and accept_any_model_name."""

    def test_standard_v1_slugs_accepted_for_matching_family_and_rejected_for_other_families(self) -> None:
        cases = (
            ("ds4", ("deepseek-v4.1-flash", "deepseek-v4.1-flash-1214", "DeepSeek-V4.1-Flash"), ("qwen4-35b-a3b", "glm-5.3-flash", "unknown-x")),
            ("qwen4moe", ("qwen4-35b-a3b", "qwen4-35b", "qwen4moe"), ("deepseek-v4.1-flash", "ik2", "mistral-5-nano")),
            ("glm53", ("glm-5.3-flash", "glm53-flash", "glm5.3-flash"), ("glm-5.3-744b", "ds4", "hy4-flash")),
            ("hy4", ("hy4-flash", "hy4.1-flash", "hy41-flash"), ("qwen4moe", "inkling-2-mini", "ds4")),
            ("ik2", ("inkling-2-mini", "inkling2-mini", "ik2"), ("inkling-2-small", "ik2-small", "ds4")),
            ("nemochonk", ("mistral-5-nano", "mistral5-nano", "nemochonk-nano-95b"), ("qwen4-35b-a3b", "ds4", "hy4.1-flash")),
        )
        for family, good_slugs, bad_slugs in cases:
            with self.subTest(family=family), tempfile.TemporaryDirectory(prefix=f"maya-2539-{family}-") as td:
                srv = _make_server(td, host="127.0.0.1", model_id=family)
                srv.start_background()
                try:
                    bp = int(srv.bound_port)
                    # Default GET /v1/models keeps canonical ID first without extra unconfigured entries.
                    st_m, _, raw_m = _http_req(bp, "GET", "/v1/models")
                    self.assertEqual(st_m, 200)
                    mdoc = json.loads(raw_m.decode("utf-8"))
                    self.assertEqual([row["id"] for row in mdoc["data"]], [family])

                    for slug in good_slugs:
                        body = json.dumps({
                            "model": slug,
                            "messages": [{"role": "user", "content": "hi"}],
                            "stream": False,
                        }).encode("utf-8")
                        st_ok, _, raw_ok = _http_req(bp, "POST", "/v1/chat/completions", body=body)
                        self.assertEqual(st_ok, 200, f"{family} should accept slug {slug!r}: {raw_ok!r}")

                    for bad in bad_slugs:
                        body = json.dumps({
                            "model": bad,
                            "messages": [{"role": "user", "content": "hi"}],
                            "stream": False,
                        }).encode("utf-8")
                        st_bad, _, raw_bad = _http_req(bp, "POST", "/v1/chat/completions", body=body)
                        self.assertEqual(st_bad, 400, f"{family} must reject mismatched model {bad!r}: {raw_bad!r}")
                finally:
                    srv.stop()

    def test_per_config_api_aliases_model_name_config_stem_and_display_slug_across_all_endpoints(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2539-cfg-") as td:
            paths = maya_paths.resolve_paths(data_dir=Path(td) / "v2-data")
            paths.ensure_dirs()
            cfg_name = "maya-ds4-prod.json"
            cfg_doc = {
                "schema_version": 1,
                "model_id": "ds4",
                "model_name": "deepseek-v4.1-flash-1214",
                "display_name": "DeepSeek V4.1 Flash Prod",
                "api_aliases": ["router-ds4", "team-deepseek"],
            }
            (paths.managed_configs_dir / cfg_name).write_text(json.dumps(cfg_doc), encoding="utf-8")
            eng = _StubEngine(model_id="ds4", running=True)
            srv = serve.create_server(
                eng,
                host="127.0.0.1",
                port=0,
                model_id="ds4",
                enable_web_ui=True,
                configs_dir=paths.managed_configs_dir,
                settings_file=paths.settings_file,
                models_dir=paths.models_dir,
                library_file=paths.library_file,
                data_dir=paths.data_dir,
                lazy_load=False,
                require_control_session=True,
                production=False,
                active_config_file=cfg_name,
            )
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                # GET /v1/models surfaces canonical ID first, then model_name and api_aliases.
                st_m, _, raw_m = _http_req(bp, "GET", "/v1/models")
                self.assertEqual(st_m, 200)
                ids = [row["id"] for row in json.loads(raw_m.decode("utf-8"))["data"]]
                self.assertEqual(ids[0], "ds4")
                self.assertEqual(ids, ["ds4", "deepseek-v4.1-flash-1214", "router-ds4", "team-deepseek"])

                accepted_names = (
                    "ds4",
                    "default",
                    "deepseek-v4.1-flash-1214",
                    "router-ds4",
                    "team-deepseek",
                    "maya-ds4-prod",
                    "ds4-prod",
                    "deepseek-v4.1-flash-prod",
                )
                for req_name in accepted_names:
                    with self.subTest(req_name=req_name):
                        # OpenAI /v1/chat/completions
                        st_chat, _, raw_chat = _http_req(
                            bp,
                            "POST",
                            "/v1/chat/completions",
                            body=json.dumps({
                                "model": req_name,
                                "messages": [{"role": "user", "content": "hi"}],
                                "stream": False,
                            }).encode("utf-8"),
                        )
                        self.assertEqual(st_chat, 200, raw_chat)
                        # OpenAI /v1/responses
                        st_resp, _, raw_resp = _http_req(
                            bp,
                            "POST",
                            "/v1/responses",
                            body=json.dumps({
                                "model": req_name,
                                "input": "hi",
                                "stream": False,
                            }).encode("utf-8"),
                        )
                        self.assertEqual(st_resp, 200, raw_resp)
                        # Anthropic /v1/messages
                        st_anth, _, raw_anth = _http_req(
                            bp,
                            "POST",
                            "/v1/messages",
                            body=json.dumps({
                                "model": req_name,
                                "max_tokens": 16,
                                "messages": [{"role": "user", "content": "hi"}],
                                "stream": False,
                            }).encode("utf-8"),
                        )
                        self.assertEqual(st_anth, 200, raw_anth)

                # Unrelated model is still rejected with 400 when accept_any_model_name is False.
                st_bad, _, _ = _http_req(
                    bp,
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({
                        "model": "some-other-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                    }).encode("utf-8"),
                )
                self.assertEqual(st_bad, 400)
            finally:
                srv.stop()

    def test_cli_model_name_flag_in_spec_command_and_accept_any_model_name_opt_in(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2539-any-") as td:
            spec = ModelRuntimeSpec(
                model_id="qwen4moe",
                model_path="/models/qwen4.gguf",
                command=("maya-core", "--serve", "--model-name", "my-v1-qwen4"),
                config={"model_id": "qwen4moe", "server": {"accept_any_model_name": True}},
            )
            srv = _make_server(
                td,
                host="127.0.0.1",
                model_id="qwen4moe",
                initial_spec=spec,
            )
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                st_m, _, raw_m = _http_req(bp, "GET", "/v1/models")
                self.assertEqual(st_m, 200)
                ids = [row["id"] for row in json.loads(raw_m.decode("utf-8"))["data"]]
                self.assertEqual(ids, ["qwen4moe", "my-v1-qwen4"])

                # With accept_any_model_name=True, arbitrary client-pinned model strings succeed.
                for pinned in ("gpt-4o", "custom-router-model", "my-v1-qwen4"):
                    st_ok, _, raw_ok = _http_req(
                        bp,
                        "POST",
                        "/v1/chat/completions",
                        body=json.dumps({
                            "model": pinned,
                            "messages": [{"role": "user", "content": "hi"}],
                            "stream": False,
                        }).encode("utf-8"),
                    )
                    self.assertEqual(st_ok, 200, raw_ok)
                    doc = json.loads(raw_ok.decode("utf-8"))
                    self.assertEqual(doc["model"], pinned)

                # Control characters are still rejected even with accept_any_model_name=True.
                st_ctrl, _, _ = _http_req(
                    bp,
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({
                        "model": "bad\r\nmodel",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                    }).encode("utf-8"),
                )
                self.assertEqual(st_ctrl, 400)
            finally:
                srv.stop()


class TestPR2541InventoryCheck(unittest.TestCase):
    """Sanity check for PR #2541 required inventory entries."""

    def test_required_inventory_includes_calibration_and_preview_assets(self) -> None:
        self.assertIn("install/calibration.py", resources.REQUIRED_APP_PYTHON_MODULES)
        self.assertIn("preview-frame.html", resources.REQUIRED_WEB_RESOURCES)
        self.assertIn("preview-frame.js", resources.REQUIRED_WEB_RESOURCES)


if __name__ == "__main__":
    unittest.main()
