# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Tests for the TCP + Unix domain socket serving transport.

These run a real uvicorn server in a background thread and speak real HTTP
over both listeners, because the thing worth testing is precisely that a
socket gets bound, served and cleaned up. A mock would assert nothing.

HTTP over the Unix socket is spoken by hand: ``requests`` has no Unix-socket
transport, and these requests need nothing beyond a status line and a body.
"""

import asyncio
import errno
import json
import os
import socket
import stat
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import requests
from fastapi import FastAPI, HTTPException

from pace.server import transport
from pace.server.utils import engine_uds_path
from pace.server.utils import _check_uds_endpoint


def _close_bound_uds(path: str, sock: socket.socket, lock_fd: int) -> None:
    sock.close()
    transport.release_uds_bind_lock(lock_fd)
    for candidate in (path, transport._uds_bind_lock_path(path)):
        try:
            os.unlink(candidate)
        except FileNotFoundError:
            pass


def uds_request(sock_path, method, route, body=None, timeout=10):
    """Perform one HTTP/1.1 request over a Unix socket.

    Returns:
        ``(status_code, parsed_body)``, where the body is JSON-decoded when
        possible and left as text otherwise.
    """
    if body is None:
        payload = b""
        headers = ""
    else:
        payload = json.dumps(body).encode()
        headers = (
            "Content-Type: application/json\r\n" f"Content-Length: {len(payload)}\r\n"
        )

    request = (
        f"{method} {route} HTTP/1.1\r\n"
        "Host: localhost\r\n"
        f"{headers}"
        "Connection: close\r\n"
        "\r\n"
    ).encode() + payload

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(sock_path)
        client.sendall(request)
        raw = b""
        while True:
            chunk = client.recv(65536)
            if not chunk:
                break
            raw += chunk

    head, _, raw_body = raw.partition(b"\r\n\r\n")
    status = int(head.split(b"\r\n")[0].split()[1])
    text = raw_body.decode()
    try:
        return status, json.loads(text)
    except ValueError:
        return status, text


def _uds_alive(sock_path, route="/"):
    """True once the socket answers HTTP at all.

    Any status counts, including 404: the question here is whether the server
    is listening and serving, not whether a particular route exists. That
    matters because these tests point ServerThread at several different apps.
    """
    try:
        uds_request(sock_path, "GET", route, timeout=2)
        return True
    except OSError:
        return False


class ServerThread:
    """Runs ``transport.serve`` in a background thread for the duration of a test.

    uvicorn only installs signal handlers on the main thread, so serving from
    a worker thread is safe.
    """

    def __init__(self, app, host=None, port=None, uds=None):
        self.app = app
        self.host = host
        self.port = port
        self.uds = uds
        self.thread = None
        self.error = None
        self.server = None

    def _run(self):
        try:
            transport.serve(
                self.app,
                host=self.host,
                port=self.port,
                uds=self.uds,
                log_config=None,
                on_server=self._capture_server,
            )
        except BaseException as exc:  # surfaced by the test on failure to start
            self.error = exc

    def _capture_server(self, server):
        self.server = server

    def __enter__(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        deadline = time.time() + 30
        while time.time() < deadline:
            if self.error is not None:
                raise AssertionError(f"server failed to start: {self.error!r}")
            if self.uds and _uds_alive(self.uds):
                return self
            if self.uds is None and self.port and self._tcp_alive():
                return self
            time.sleep(0.05)
        raise AssertionError("server did not become ready in time")

    def _tcp_alive(self):
        try:
            requests.get(f"http://127.0.0.1:{self.port}/", timeout=2)
            return True
        except requests.exceptions.RequestException:
            return False

    def __exit__(self, *exc_info):
        # transport.serve owns the loop, so stopping it from out here means
        # setting the same flag uvicorn's own signal handler sets.
        if self.server is not None:
            self.server.should_exit = True
        self.thread.join(timeout=30)
        assert not self.thread.is_alive(), "server thread did not shut down"
        return False


def _temp_dir(test_case) -> str:
    """A temp directory removed when the test finishes.

    Sockets are bound inside these, and a bare ``mkdtemp`` leaves one
    directory behind per test per run, which piles up across CI shards.
    """
    tmpdir = tempfile.TemporaryDirectory(prefix="pace-uds-test-")
    test_case.addCleanup(tmpdir.cleanup)
    return tmpdir.name


@contextmanager
def _resident_encoder():
    """Bind a stub encoder executor so the engine endpoints serve.

    Yields the stub; set ``embed_many``/``classify_many``/``classify_tokens_many``
    return values on it to script the engine's answers.
    """
    from pace.server.engine import server as engine
    from pace.server.engine.encoder_executor import EncoderExecutor

    class _StubEncoder(EncoderExecutor):
        def __init__(self):
            self.name = self.key = "test/stub-encoder"
            self.embed_many = MagicMock()
            self.classify_many = MagicMock()
            self.classify_tokens_many = MagicMock()

    stub = _StubEncoder()
    previous = engine.get_executor()
    engine.set_executor(stub)
    try:
        yield stub
    finally:
        engine.set_executor(previous)


def make_app():
    app = FastAPI()

    @app.get("/ping")
    def ping():
        return {"ok": True}

    @app.post("/echo")
    def echo(payload: dict):
        return {"seen": payload}

    return app


class StaleSocketTests(unittest.TestCase):
    """Stale-socket removal is what lets a server restart after a crash."""

    def setUp(self):
        self.tmp = _temp_dir(self)

    def test_absent_path_is_not_an_error(self):
        missing = os.path.join(self.tmp, "nope.sock")
        self.assertFalse(transport._remove_stale_socket_under_lock(missing))

    def test_removes_a_leftover_socket(self):
        path = os.path.join(self.tmp, "stale.sock")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(path)
        sock.close()
        self.assertTrue(os.path.exists(path))

        self.assertTrue(transport._remove_stale_socket_under_lock(path))
        self.assertFalse(os.path.exists(path))

    def test_refuses_to_delete_a_live_servers_socket(self):
        """Two servers pointed at one path must not silently trade places.

        ``bind()`` already refuses a live pathname with EADDRINUSE, so removing
        the file unconditionally would replace a clean startup failure with a
        takeover: the first server keeps running but nothing can reach it.
        """
        path = os.path.join(self.tmp, "live.sock")
        live = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.addCleanup(live.close)
        live.bind(path)
        live.listen(8)

        with self.assertRaises(OSError) as caught:
            transport._remove_stale_socket_under_lock(path)

        self.assertEqual(caught.exception.errno, errno.EADDRINUSE)
        self.assertTrue(os.path.exists(path), "the live socket file was deleted")

        # Still reachable, i.e. the listener was left intact rather than merely
        # the file name surviving.
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.addCleanup(probe.close)
        probe.settimeout(1)
        probe.connect(path)

    def test_binding_over_a_live_socket_leaves_it_alone(self):
        """The failed-bind cleanup path must not delete the live owner's file."""
        path = os.path.join(self.tmp, "owned.sock")
        live = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.addCleanup(live.close)
        live.bind(path)
        live.listen(8)

        with self.assertRaises(OSError):
            transport.bind_uds_socket(path)

        self.assertTrue(os.path.exists(path), "the live socket file was deleted")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.addCleanup(probe.close)
        probe.settimeout(1)
        probe.connect(path)

    def test_refuses_to_delete_a_regular_file(self):
        """A mistyped --uds path must not destroy whatever it points at."""
        path = os.path.join(self.tmp, "important.txt")
        with open(path, "w") as handle:
            handle.write("do not delete me")

        with self.assertRaises(ValueError):
            transport._remove_stale_socket_under_lock(path)

        with open(path) as handle:
            self.assertEqual(handle.read(), "do not delete me")

    def test_binding_over_a_stale_socket_succeeds(self):
        path = os.path.join(self.tmp, "reused.sock")
        first = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        first.bind(path)
        first.close()

        sock, lock_fd = transport.bind_uds_socket(path)
        try:
            self.assertTrue(stat.S_ISSOCK(os.stat(path).st_mode))
        finally:
            _close_bound_uds(path, sock, lock_fd)

    def test_second_bind_while_lock_held_fails(self):
        path = os.path.join(self.tmp, "locked.sock")
        sock, lock_fd = transport.bind_uds_socket(path)
        try:
            with self.assertRaises(OSError) as caught:
                transport.bind_uds_socket(path)
            self.assertEqual(caught.exception.errno, errno.EADDRINUSE)
        finally:
            _close_bound_uds(path, sock, lock_fd)


class BindTests(unittest.TestCase):
    def setUp(self):
        self.tmp = _temp_dir(self)

    def test_socket_is_not_world_writable(self):
        """uvicorn's own default is 0o666; a socket that accepts inference
        requests should not be writable by every user on the box."""
        path = os.path.join(self.tmp, "perm.sock")
        sock, lock_fd = transport.bind_uds_socket(path)
        try:
            mode = stat.S_IMODE(os.stat(path).st_mode)
            self.assertEqual(mode, transport.DEFAULT_UDS_PERMISSIONS)
            self.assertEqual(mode & stat.S_IWOTH, 0, "socket is world-writable")
        finally:
            _close_bound_uds(path, sock, lock_fd)

    def test_permissions_are_overridable(self):
        path = os.path.join(self.tmp, "perm2.sock")
        sock, lock_fd = transport.bind_uds_socket(path, permissions=0o600)
        try:
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        finally:
            _close_bound_uds(path, sock, lock_fd)

    def test_missing_parent_directory_is_created(self):
        path = os.path.join(self.tmp, "nested", "dir", "engine.sock")
        sock, lock_fd = transport.bind_uds_socket(path)
        try:
            self.assertTrue(os.path.exists(path))
        finally:
            _close_bound_uds(path, sock, lock_fd)

    def test_tcp_socket_declares_its_protocol(self):
        """asyncio disables Nagle only when it sees ``proto == IPPROTO_TCP``.

        A socket built without that argument gets ``proto == 0``, so asyncio
        leaves Nagle on and every response pays a delayed-ACK penalty that
        dominates request latency until this is set.
        """
        socks = transport.bind_tcp_socket("127.0.0.1", _free_port())
        try:
            self.assertEqual(len(socks), 1)
            self.assertEqual(socks[0].proto, socket.IPPROTO_TCP)
        finally:
            for sock in socks:
                sock.close()

    def test_tcp_socket_disables_nagle(self):
        """Set on the listener because accepted connections inherit it."""
        socks = transport.bind_tcp_socket("127.0.0.1", _free_port())
        try:
            self.assertEqual(len(socks), 1)
            self.assertTrue(
                socks[0].getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY),
                "TCP_NODELAY is not set on the listening socket",
            )
        finally:
            for sock in socks:
                sock.close()

    def test_accepted_connections_inherit_nagle_off(self):
        """The listener's options are only useful if connections inherit them."""
        port = _free_port()
        listeners = transport.bind_tcp_socket("127.0.0.1", port)
        self.assertEqual(len(listeners), 1)
        listener = listeners[0]
        client = None
        accepted = None
        try:
            client = socket.create_connection(("127.0.0.1", port))
            accepted, _ = listener.accept()
            self.assertEqual(accepted.proto, socket.IPPROTO_TCP)
            self.assertTrue(
                accepted.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY),
                "accepted connection has Nagle enabled",
            )
        finally:
            for candidate in (accepted, client, listener):
                if candidate is not None:
                    candidate.close()

    def test_every_resolved_address_is_kept(self):
        port = _free_port()
        infos = list(socket.getaddrinfo("127.0.0.1", port, type=socket.SOCK_STREAM))
        try:
            # Only expect ::1 if it can actually be bound: the literal resolves
            # on IPv4-only runners but bind_tcp_socket skips it there.
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
                probe.bind(("::1", 0))
            infos.append(socket.getaddrinfo("::1", port, type=socket.SOCK_STREAM)[0])
        except OSError:
            pass
        with patch("pace.server.transport.socket.getaddrinfo", return_value=infos):
            socks = transport.bind_tcp_socket("localhost", port)
        try:
            self.assertEqual(len(socks), len(infos))
        finally:
            for sock in socks:
                sock.close()

    def test_duplicate_resolver_entry_binds_once(self):
        port = _free_port()
        entry = socket.getaddrinfo("127.0.0.1", port, type=socket.SOCK_STREAM)[0]
        with patch(
            "pace.server.transport.socket.getaddrinfo", return_value=[entry, entry]
        ):
            socks = transport.bind_tcp_socket("127.0.0.1", port)
        try:
            self.assertEqual(len(socks), 1)
        finally:
            for sock in socks:
                sock.close()

    def test_occupied_address_closes_listeners_already_opened(self):
        port = _free_port()
        held = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(held.close)
        held.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        held.bind(("127.0.0.1", port))
        held.listen(1)
        occupied = socket.getaddrinfo("127.0.0.1", port, type=socket.SOCK_STREAM)[0]
        other = socket.getaddrinfo("127.0.0.2", port, type=socket.SOCK_STREAM)[0]
        with patch(
            "pace.server.transport.socket.getaddrinfo", return_value=[other, occupied]
        ):
            with self.assertRaises(OSError) as caught:
                transport.bind_tcp_socket("localhost", port)
        self.assertEqual(caught.exception.errno, errno.EADDRINUSE)
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(probe.close)
        probe.bind(("127.0.0.2", port))

    def test_unsupported_address_family_is_skipped(self):
        port = _free_port()
        real_socket = socket.socket

        def fake_socket(family, typ, proto=0):
            if family == socket.AF_INET6:
                raise OSError(errno.EAFNOSUPPORT, os.strerror(errno.EAFNOSUPPORT))
            return real_socket(family, typ, proto)

        with patch("pace.server.transport.socket.socket", side_effect=fake_socket):
            socks = transport.bind_tcp_socket("localhost", port)
        try:
            self.assertTrue(socks)
            self.assertTrue(all(sock.family == socket.AF_INET for sock in socks))
        finally:
            for sock in socks:
                sock.close()


class ServeTests(unittest.TestCase):
    """End-to-end: both listeners serve the same app."""

    def setUp(self):
        self.tmp = _temp_dir(self)
        self.uds = os.path.join(self.tmp, "engine.sock")

    def test_uds_only(self):
        with ServerThread(make_app(), uds=self.uds):
            status, body = uds_request(self.uds, "GET", "/ping")
            self.assertEqual(status, 200)
            self.assertEqual(body, {"ok": True})

    def test_post_with_a_body_over_uds(self):
        with ServerThread(make_app(), uds=self.uds):
            status, body = uds_request(
                self.uds, "POST", "/echo", body={"hello": "world"}
            )
            self.assertEqual(status, 200)
            self.assertEqual(body, {"seen": {"hello": "world"}})

    def test_tcp_and_uds_serve_the_same_app_simultaneously(self):
        """Enabling the socket must not take the HTTP endpoint away."""
        port = _free_port()
        with ServerThread(make_app(), host="127.0.0.1", port=port, uds=self.uds):
            uds_status, uds_body = uds_request(self.uds, "GET", "/ping")
            tcp = requests.get(f"http://127.0.0.1:{port}/ping", timeout=10)

            self.assertEqual(uds_status, 200)
            self.assertEqual(tcp.status_code, 200)
            self.assertEqual(uds_body, tcp.json())

    def test_socket_file_is_removed_on_shutdown(self):
        """uvicorn leaves the file behind; the next start would hit EADDRINUSE."""
        with ServerThread(make_app(), uds=self.uds):
            self.assertTrue(os.path.exists(self.uds))
        self.assertFalse(
            os.path.exists(self.uds),
            "socket file outlived the server; a restart would fail to bind",
        )

    def test_failed_uds_bind_releases_the_tcp_listener(self):
        """A bad socket path must not strand the listener bound before it.

        TCP is bound first, so a UDS failure (here a path that is a regular
        file, i.e. a mistyped --server_uds) left the port held with nothing to
        close it. Note this is asserted on the descriptor rather than by
        probing the port: nobody closed the leaked listener, but dropping the
        traceback frees the frame holding it and the interpreter then closes it
        on collection, so a port probe reports a free port either way.
        """
        bad_uds = os.path.join(self.tmp, "regular-file")
        with open(bad_uds, "w") as handle:
            handle.write("not a socket")

        bound = []
        real_bind = transport.bind_tcp_socket

        def recording_bind(*args, **kwargs):
            socks = real_bind(*args, **kwargs)
            bound.extend(socks)
            return socks

        with patch.object(transport, "bind_tcp_socket", recording_bind):
            with self.assertRaises(ValueError):
                asyncio.run(
                    transport._serve_with_uds(
                        app=make_app(),
                        host="127.0.0.1",
                        port=_free_port(),
                        uds=bad_uds,
                        log_config=None,
                        uds_permissions=transport.DEFAULT_UDS_PERMISSIONS,
                    )
                )

        self.assertEqual(len(bound), 1, "the TCP listener was never bound")
        self.addCleanup(bound[0].close)
        self.assertEqual(
            bound[0].fileno(),
            -1,
            "TCP listener outlived the failed UDS bind, holding its port",
        )

        # The mistyped path is still refused, never deleted.
        self.assertTrue(os.path.exists(bad_uds))


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = _temp_dir(self)
        self.uds = os.path.join(self.tmp, "engine.sock")

    def test_missing_socket_is_not_ready(self):
        self.assertFalse(_check_uds_endpoint(self.uds, "ping"))

    def test_live_socket_is_ready(self):
        with ServerThread(make_app(), uds=self.uds):
            self.assertTrue(_check_uds_endpoint(self.uds, "ping"))

    def test_non_200_is_not_ready(self):
        with ServerThread(make_app(), uds=self.uds):
            self.assertFalse(_check_uds_endpoint(self.uds, "no_such_route"))

    def test_endpoint_with_a_leading_slash_is_accepted(self):
        """Both "ping" and "/ping" must reach the same route, rather than the
        second one being sent as a request line with a doubled slash.
        """
        with ServerThread(make_app(), uds=self.uds):
            self.assertTrue(_check_uds_endpoint(self.uds, "/ping"))

    def test_stale_socket_file_is_not_ready(self):
        """A leftover file must not be mistaken for a live server."""
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(self.uds)
        sock.close()
        self.assertTrue(os.path.exists(self.uds))
        self.assertFalse(_check_uds_endpoint(self.uds, "ping"))


class EngineUdsPathTests(unittest.TestCase):
    def test_disabled_when_no_base_path(self):
        self.assertIsNone(engine_uds_path(None, 0))
        self.assertIsNone(engine_uds_path("", 0))

    def test_one_socket_per_instance(self):
        self.assertEqual(engine_uds_path("/run/pace.sock", 0), "/run/pace.sock.0")
        self.assertEqual(engine_uds_path("/run/pace.sock", 3), "/run/pace.sock.3")

    def test_paths_are_distinct_per_instance(self):
        paths = {engine_uds_path("/run/pace.sock", i) for i in range(4)}
        self.assertEqual(len(paths), 4)


class LauncherWiringTests(unittest.TestCase):
    """The flags the launcher passes down must be accepted by the subprocesses.

    The launcher spawns the engine and the router as subprocesses and hands
    them these flags on the command line, so a flag defined on one side but
    not the other fails at startup rather than at import. These tests pin that
    contract from both ends.
    """

    def test_engine_parser_accepts_uds(self):
        """The launcher spawns the engine with --uds."""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-m", "pace.server.engine.frontend", "--help"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertIn("--uds", result.stdout)

    def test_router_parser_accepts_both_socket_flags(self):
        """The launcher spawns the router with --router_uds and --server_uds."""
        from pace.server.router.frontend import parse_router_arguments

        with patch(
            "sys.argv",
            [
                "frontend",
                "--router_uds",
                "/run/router.sock",
                "--server_uds",
                "/run/engine.sock",
            ],
        ):
            args = parse_router_arguments()

        self.assertEqual(args.router_uds, "/run/router.sock")
        self.assertEqual(args.server_uds, "/run/engine.sock")

    def test_socket_flags_default_to_none(self):
        """Absent flags must mean 'TCP only', not an empty path."""
        from pace.server.router.frontend import parse_router_arguments

        with patch("sys.argv", ["frontend"]):
            args = parse_router_arguments()

        self.assertIsNone(args.router_uds)
        self.assertIsNone(args.server_uds)


class RouterClientTests(unittest.TestCase):
    """Engine addresses are ``http://host:port`` or ``unix:<socket>``."""

    def test_instance_url_follows_its_transport(self):
        from pace.server.utils import engine_instance_url

        self.assertEqual(
            engine_instance_url("10.0.0.1", 8000, None, 0),
            "http://10.0.0.1:8000",
        )
        self.assertEqual(
            engine_instance_url("10.0.0.1", 8000, "/run/e.sock", 1),
            "unix:/run/e.sock.1",
        )

    def test_request_url_uses_placeholder_host_for_uds(self):
        from pace.server.router.utils import engine_request_url, engine_uds

        self.assertEqual(
            engine_request_url("http://10.0.0.1:8000", "/classify"),
            "http://10.0.0.1:8000/classify",
        )
        self.assertEqual(
            engine_request_url("unix:/run/e.sock.0", "/classify"),
            "http://localhost/classify",
        )
        self.assertIsNone(engine_uds("http://10.0.0.1:8000"))
        self.assertEqual(engine_uds("unix:/run/e.sock.0"), "/run/e.sock.0")


def _stub_engine_app(served_encoders=None, config_status=200):
    """Engine stand-in for the router's startup and request hops."""
    app = FastAPI()

    @app.get("/ping")
    def ping():
        return {"ok": True}

    @app.post("/config_server")
    def config_server(payload: dict):
        if config_status != 200:
            raise HTTPException(status_code=config_status, detail="rejected")
        return {"status": "Server configured successfully"}

    @app.get("/encoder_models")
    def encoder_models():
        return {
            "models": [{"key": m.lower(), "name": m} for m in served_encoders or []]
        }

    @app.post("/classify")
    def classify(payload: dict):
        return {"status": "success", "result": {"echo": payload}}

    return app


class RouterOverUdsTests(unittest.IsolatedAsyncioTestCase):
    """Full loop: router helpers -> Unix socket -> engine app."""

    async def test_engine_session_reaches_a_uds_engine(self):
        from pace.server.router.utils import engine_request_url, engine_session

        uds = os.path.join(_temp_dir(self), "engine.sock")
        address = f"unix:{uds}"

        with ServerThread(_stub_engine_app(), uds=uds):
            async with engine_session(address) as client:
                async with client.post(
                    engine_request_url(address, "/classify"), json={"input": [1, 2]}
                ) as response:
                    self.assertEqual(response.status, 200)
                    body = await response.json()

        self.assertEqual(body["result"]["echo"], {"input": [1, 2]})


class RouterStartupTests(unittest.IsolatedAsyncioTestCase):
    """The router configures each instance over its transport and refuses to
    start when an encoder engine is not serving its model."""

    def setUp(self):
        self.tmp = _temp_dir(self)

    def _uds_url(self, i: int) -> str:
        return f"unix:{os.path.join(self.tmp, f'e.sock.{i}')}"

    def _uds_path(self, i: int) -> str:
        return os.path.join(self.tmp, f"e.sock.{i}")

    async def test_encoder_instance_serving_its_model_registers_a_client(self):
        from unittest.mock import Mock, patch

        from pace.server.router import encoder_runtime
        from pace.server.router.frontend import configure_engines

        uds = self._uds_path(0)
        url = self._uds_url(0)
        model = "Org/PII"
        tok = Mock()
        tok.encode = Mock(return_value=[1, 2, 3])
        with (
            ServerThread(_stub_engine_app(["Org/PII"]), uds=uds),
            patch(
                "pace.server.router.encoder_runtime.load_tokenizer",
                return_value=tok,
            ),
        ):
            await configure_engines(
                [url],
                {"modelId": model, "dataType": "bf16"},
                model,
                is_encoder=True,
            )
        self.addAsyncCleanup(encoder_runtime.close_encoder_backends)
        self.assertIsNotNone(encoder_runtime.runtime.primary_client)
        self.assertEqual(encoder_runtime.runtime.primary_client.engine_url, url)

    async def test_encoder_instance_missing_from_encoder_models_aborts(self):
        from pace.server.router.frontend import configure_engines

        uds = self._uds_path(0)
        model = "Org/PII"
        with ServerThread(_stub_engine_app([]), uds=uds):
            with self.assertRaisesRegex(RuntimeError, "does not serve encoder"):
                await configure_engines(
                    [self._uds_url(0)],
                    {"modelId": model, "dataType": "bf16"},
                    model,
                    is_encoder=True,
                )

    async def test_rejected_encoder_config_aborts(self):
        from pace.server.router.frontend import configure_engines

        uds = self._uds_path(0)
        model = "Org/PII"
        with ServerThread(_stub_engine_app(["Org/PII"], config_status=409), uds=uds):
            with self.assertRaisesRegex(RuntimeError, "rejected its config"):
                await configure_engines(
                    [self._uds_url(0)],
                    {"modelId": model, "dataType": "bf16"},
                    model,
                    is_encoder=True,
                )

    async def test_failed_decode_instance_only_warns(self):
        from pace.server.router import encoder_runtime
        from pace.server.router.frontend import configure_engines

        uds = self._uds_path(0)
        with ServerThread(_stub_engine_app(config_status=500), uds=uds):
            await configure_engines(
                [self._uds_url(0)],
                {"modelId": "org/llama", "dataType": "bf16"},
                "org/llama",
                is_encoder=False,
            )
        self.assertIsNone(encoder_runtime.runtime.primary_client)

    def test_router_builds_uds_urls_from_socket_base(self):
        from pace.server.router.frontend import (
            parse_router_arguments,
            resolve_engine_urls,
        )

        argv = [
            "frontend",
            "--server_host",
            "127.0.0.1",
            "--server_port",
            "9000",
            "--server_uds",
            "/run/e.sock",
            "--model",
            "org/llama",
            "--num_engine_instances",
            "2",
        ]
        with patch("sys.argv", argv):
            urls = resolve_engine_urls(parse_router_arguments())
        self.assertEqual(urls, ["unix:/run/e.sock.0", "unix:/run/e.sock.1"])


class EncoderEndpointsOverUdsTests(unittest.TestCase):
    """WS0 item 4 acceptance: the three encoder endpoints work over a socket.

    Serves the real engine app with the executor patched, so this exercises the
    actual routes rather than a stand-in app.
    """

    def setUp(self):
        self.tmp = _temp_dir(self)
        self.uds = os.path.join(self.tmp, "engine.sock")

    def test_all_three_encoder_endpoints_over_uds(self):
        from pace.server.engine.frontend import app

        embed_result = {"data": [{"embedding": [0.1, 0.2]}]}
        classify_result = {"data": [{"label": "safe", "score": 0.99}]}
        tokens_result = {"data": [{"entities": [{"label": "PII", "start": 0}]}]}

        with ServerThread(app, uds=self.uds), _resident_encoder() as enc:
            enc.embed_many.return_value = [embed_result]
            enc.classify_many.return_value = [classify_result]
            enc.classify_tokens_many.return_value = [tokens_result]
            for path, expected in (
                ("/embeddings", embed_result),
                ("/classify", classify_result),
                ("/classify_tokens", tokens_result),
            ):
                status, body = uds_request(
                    self.uds, "POST", path, body={"input": [1, 2, 3]}
                )
                self.assertEqual(status, 200, body)
                self.assertEqual(body["result"], expected)

    def test_unknown_model_still_maps_to_404_over_uds(self):
        """Error mapping must not depend on the transport."""
        from pace.server.engine.frontend import app

        with ServerThread(app, uds=self.uds), _resident_encoder():
            status, _ = uds_request(
                self.uds,
                "POST",
                "/classify",
                body={"input": [1, 2], "model": "nope"},
            )
        self.assertEqual(status, 404)


class RunAppXorTests(unittest.TestCase):
    """run_app serves UDS-only when uds is set, TCP-only otherwise."""

    def setUp(self):
        self.tmp = _temp_dir(self)
        self.uds = os.path.join(self.tmp, "xor.sock")

    def test_run_app_uds_only(self):
        with ServerThread(make_app(), uds=self.uds):
            status, body = uds_request(self.uds, "GET", "/ping")
            self.assertEqual(status, 200)

    def test_run_app_tcp_only(self):
        port = _free_port()
        with ServerThread(make_app(), host="127.0.0.1", port=port):
            tcp = requests.get(f"http://127.0.0.1:{port}/ping", timeout=10)
            self.assertEqual(tcp.status_code, 200)


class EngineInstanceUrlTests(unittest.TestCase):
    """Multi-instance URLs from host/port or UDS base."""

    def test_tcp_ports_increment(self):
        from pace.server.utils import build_engine_instance_urls

        urls = build_engine_instance_urls("0.0.0.0", 8000, None, 2)
        self.assertEqual(urls, ["http://0.0.0.0:8000", "http://0.0.0.0:8001"])

    def test_three_tcp_instances(self):
        from pace.server.utils import build_engine_instance_urls

        urls = build_engine_instance_urls("0.0.0.0", 8000, None, 3)
        self.assertEqual(
            urls,
            ["http://0.0.0.0:8000", "http://0.0.0.0:8001", "http://0.0.0.0:8002"],
        )

    def test_uds_instances(self):
        from pace.server.utils import build_engine_instance_urls

        urls = build_engine_instance_urls("0.0.0.0", 8000, "/run/pace.sock", 2)
        self.assertEqual(urls, ["unix:/run/pace.sock.0", "unix:/run/pace.sock.1"])


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


if __name__ == "__main__":
    unittest.main()
