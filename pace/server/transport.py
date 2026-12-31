# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Listening transports for the PACE FastAPI servers.

Public entrypoint
~~~~~~~~~~~~~~~~~

``run_app`` implements XOR listen: when a UDS path is given the server listens
*only* on the Unix socket (no TCP); otherwise it listens on TCP.  Engine and
router ``main()`` both call ``run_app``.

``serve`` is the lower-level primitive that can bind TCP and UDS side by side
and is still used directly by tests and the soak harness.

UDS details
~~~~~~~~~~~

* uvicorn does not remove the socket file on shutdown, and ``bind()`` fails
  with ``EADDRINUSE`` when the path already exists, so a restart after an
  unclean exit would fail. Stale sockets are cleaned up before binding, but
  only once a liveness probe has shown that nothing is still serving them.
* uvicorn chmods sockets it creates itself to ``0o666``, i.e. writable by every
  user on the box. Since a request to these endpoints is an inference request,
  the socket is created here with ``0o660`` instead.
"""

import asyncio
import errno
import fcntl
import os
import socket
import stat
from typing import Callable, List, Optional, Tuple

import uvicorn

from pace.utils.logging import PACE_INFO, PACE_WARNING

# Narrower than uvicorn's 0o666: writing to this socket submits inference.
DEFAULT_UDS_PERMISSIONS = 0o660

# "This address cannot be used here", not "something else owns it".
_SKIPPABLE_BIND_ERRNOS = (
    errno.EAFNOSUPPORT,
    errno.EPROTONOSUPPORT,
    errno.EADDRNOTAVAIL,
)

DEFAULT_BACKLOG = 2048

# A local connect completes in-kernel or is refused, so this only absorbs
# scheduling delay, never application latency.
LIVENESS_PROBE_TIMEOUT = 0.5


def _uds_bind_lock_path(path: str) -> str:
    return f"{path}.bind.lock"


def acquire_uds_bind_lock(path: str) -> int:
    """Exclusive, non-blocking lock serializing bind/stale cleanup on ``path``."""
    lock_path = _uds_bind_lock_path(path)
    parent = os.path.dirname(os.path.abspath(lock_path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, DEFAULT_UDS_PERMISSIONS)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as err:
        os.close(lock_fd)
        raise OSError(
            errno.EADDRINUSE,
            f"another process is already binding or serving {path!r}. "
            "Stop that server, or choose a different --uds path.",
        ) from err
    return lock_fd


def release_uds_bind_lock(lock_fd: Optional[int]) -> None:
    if lock_fd is None:
        return
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
    finally:
        os.close(lock_fd)


def _socket_is_live(path: str) -> bool:
    """Whether something is currently accepting connections on ``path``.

    ``ECONNREFUSED`` is the single answer that proves nothing is listening: the
    path exists but has no peer to accept. Every other outcome means we could
    not tell -- a socket owned by another user answers ``EACCES`` under the
    ``0o660`` permissions used here, and a server whose backlog is full may not
    answer in time -- and an unknown answer has to count as live, because the
    cost of guessing wrong is unlinking a socket that is still serving.
    """
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(LIVENESS_PROBE_TIMEOUT)
        probe.connect(path)
    except (ConnectionRefusedError, FileNotFoundError):
        return False
    except OSError:
        return True
    finally:
        probe.close()
    return True


def _remove_stale_socket_under_lock(path: str) -> bool:
    """Remove ``path`` if it is a leftover socket file.

    uvicorn leaves the socket file behind when it exits, and binding to an
    existing path fails, so a server restarting after an unclean shutdown would
    not come back up without this.

    Refuses to unlink anything that is not a socket, so that a mistyped path
    pointing at a real file cannot destroy it, and refuses to unlink a socket
    that is still being served. That second check is what keeps the existence of
    the socket file meaningful: ``bind()`` reports ``EADDRINUSE`` for a live
    path, which is the only thing stopping a second server from taking over the
    pathname and leaving the first one running but unreachable. Removing the
    file unconditionally would throw that protection away.

    Returns:
        True if a stale socket was removed.

    Raises:
        ValueError: if ``path`` exists and is not a socket.
        OSError: ``EADDRINUSE`` if a server is still listening on ``path``.
    """
    if not os.path.lexists(path):
        return False

    mode = os.lstat(path).st_mode
    if not stat.S_ISSOCK(mode):
        raise ValueError(
            f"refusing to remove {path!r}: it exists and is not a socket. "
            "Choose a different --uds path."
        )

    if _socket_is_live(path):
        raise OSError(
            errno.EADDRINUSE,
            f"refusing to remove {path!r}: a server is still listening on it. "
            "Stop that server, or choose a different --uds path.",
        )

    try:
        os.unlink(path)
    except FileNotFoundError:
        # Something else cleaned up in the window since the lstat above.
        return False

    PACE_WARNING(f"Removed stale socket file {path} left over from a previous run.")
    return True


def _reject_non_socket_uds_path(path: str) -> None:
    if not os.path.lexists(path):
        return
    mode = os.lstat(path).st_mode
    if not stat.S_ISSOCK(mode):
        raise ValueError(
            f"refusing to bind {path!r}: it exists and is not a socket. "
            "Choose a different --uds path."
        )


def _bind_uds_socket_locked(
    path: str,
    permissions: int,
    backlog: int,
) -> socket.socket:
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)

    _reject_non_socket_uds_path(path)

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        try:
            sock.bind(path)
        except OSError as err:
            if err.errno != errno.EADDRINUSE:
                raise
            if _socket_is_live(path):
                raise OSError(
                    errno.EADDRINUSE,
                    f"refusing to bind {path!r}: a server is still listening on it. "
                    "Stop that server, or choose a different --uds path.",
                ) from err
            _remove_stale_socket_under_lock(path)
            sock.bind(path)
    except BaseException:
        sock.close()
        raise

    try:
        os.chmod(path, permissions)
        sock.listen(backlog)
    except BaseException:
        sock.close()
        if os.path.lexists(path) and stat.S_ISSOCK(os.lstat(path).st_mode):
            os.unlink(path)
        raise

    # Keep the fd open across exec so a uvicorn worker can inherit the listener.
    sock.set_inheritable(True)
    return sock


def bind_uds_socket(
    path: str,
    permissions: int = DEFAULT_UDS_PERMISSIONS,
    backlog: int = DEFAULT_BACKLOG,
    lock_fd: Optional[int] = None,
) -> Tuple[socket.socket, int]:
    """Create, bind and listen on a Unix domain socket at ``path``.

    The parent directory is created if missing. Permissions are applied after
    bind, because the socket file does not exist until then.

    Returns the listening socket and a lock file descriptor that must stay
    open until shutdown; pass the descriptor back to :func:`release_uds_bind_lock`.
    """
    owns_lock = lock_fd is None
    if owns_lock:
        lock_fd = acquire_uds_bind_lock(path)
    try:
        sock = _bind_uds_socket_locked(path, permissions, backlog)
    except BaseException:
        if owns_lock:
            release_uds_bind_lock(lock_fd)
        raise
    return sock, lock_fd


class UnixListener:
    """A bound Unix-socket listener that owns its path, lock fd and socket.

    Binding a UDS listener produces three resources that have to be torn down
    together: the socket, the socket file on disk, and the bind lock. Keeping
    them in one object means ``__enter__`` binds all three and ``__exit__``
    releases them in the right order, instead of threading a lock fd and a
    path through the caller and unwinding them by hand in every exit path.
    """

    def __init__(
        self,
        path: str,
        permissions: int = DEFAULT_UDS_PERMISSIONS,
        backlog: int = DEFAULT_BACKLOG,
    ) -> None:
        self.path = path
        self.permissions = permissions
        self.backlog = backlog
        self.sock: Optional[socket.socket] = None
        self._lock_fd: Optional[int] = None

    def __enter__(self) -> socket.socket:
        self.sock, self._lock_fd = bind_uds_socket(
            self.path, self.permissions, self.backlog
        )
        return self.sock

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        if os.path.lexists(self.path):
            try:
                if stat.S_ISSOCK(os.lstat(self.path).st_mode):
                    os.unlink(self.path)
            except OSError as exc:
                PACE_WARNING(f"Could not remove socket file {self.path}: {exc}")
        release_uds_bind_lock(self._lock_fd)
        self._lock_fd = None


def _same_endpoint(sock: socket.socket, sockaddr) -> bool:
    try:
        bound_name = sock.getsockname()
    except OSError:
        return False
    return bound_name[0] == sockaddr[0] and int(bound_name[1]) == int(sockaddr[1])


def bind_tcp_socket(
    host: str,
    port: int,
    backlog: int = DEFAULT_BACKLOG,
) -> List[socket.socket]:
    """Bind every address ``host`` resolves to and return the listeners.

    Two options here are load bearing, and both concern Nagle's algorithm.

    ``IPPROTO_TCP`` has to be passed explicitly. Without it the socket gets
    ``proto == 0``, accepted connections inherit that 0, and asyncio only
    disables Nagle when it sees ``proto == IPPROTO_TCP`` -- so every response
    written as separate header and body chunks waits on the peer's delayed
    ACK, adding a large per-request delay relative to the request itself.
    ``TCP_NODELAY`` is then set on the listener too,
    because accepted sockets inherit it, so the guarantee no longer depends on
    what asyncio infers.

    uvicorn's own ``Config.bind_socket`` omits both, but it only reaches that
    code on its ``--fd``/``--uds`` paths; the default path lets asyncio create
    the listener, and asyncio fills in the proto from ``getaddrinfo``. Since
    passing a pre-bound socket is exactly what ``serve`` does, the difference
    matters here.
    """
    # One host can resolve to several addresses; bind them all, not just the
    # first, so ``localhost`` keeps both ``::1`` and ``127.0.0.1``.
    bound: List[socket.socket] = []
    last_err: Optional[OSError] = None
    for family, socktype, proto, _canonname, sockaddr in socket.getaddrinfo(
        host,
        port,
        type=socket.SOCK_STREAM,
        flags=socket.AI_PASSIVE,
    ):
        if socktype != socket.SOCK_STREAM:
            continue
        ipproto = proto if proto else socket.IPPROTO_TCP
        try:
            sock = socket.socket(family, socktype, ipproto)
        except OSError as exc:
            if exc.errno in _SKIPPABLE_BIND_ERRNOS:
                last_err = exc
                continue
            _close_listeners(bound)
            raise
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if ipproto == socket.IPPROTO_TCP:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            sock.bind(sockaddr)
            sock.listen(backlog)
        except OSError as exc:
            sock.close()
            # A duplicate getaddrinfo entry colliding with a listener we just
            # opened is fine to skip; a real occupant is a startup failure.
            if exc.errno == errno.EADDRINUSE and any(
                _same_endpoint(existing, sockaddr) for existing in bound
            ):
                continue
            if exc.errno in _SKIPPABLE_BIND_ERRNOS:
                last_err = exc
                continue
            _close_listeners(bound)
            raise
        sock.set_inheritable(True)
        bound.append(sock)
    if bound:
        return bound
    if last_err is not None:
        raise last_err
    raise OSError(f"Could not bind TCP socket for {host}:{port}")


def _close_listeners(sockets: List[socket.socket]) -> None:
    """Close every listener, ignoring sockets that are already gone."""
    for sock in sockets:
        try:
            sock.close()
        except OSError:
            pass


def run_app(
    app,
    *,
    host: Optional[str] = None,
    port: Optional[int] = None,
    uds: Optional[str] = None,
    log_config=None,
    uds_permissions: int = DEFAULT_UDS_PERMISSIONS,
    on_server: Optional[Callable[["uvicorn.Server"], None]] = None,
) -> None:
    """Single entrypoint: XOR listen on UDS (when set) or TCP (otherwise).

    When ``uds`` is set the server listens *only* on the Unix socket -- no
    TCP listener is opened.  When ``uds`` is not set, TCP is used.
    """
    if uds:
        serve(
            app,
            uds=uds,
            log_config=log_config,
            uds_permissions=uds_permissions,
            on_server=on_server,
        )
    else:
        serve(
            app,
            host=host or "0.0.0.0",
            port=port,
            log_config=log_config,
            uds_permissions=uds_permissions,
            on_server=on_server,
        )


def serve(
    app,
    *,
    uds: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    log_config=None,
    uds_permissions: int = DEFAULT_UDS_PERMISSIONS,
    on_server: Optional[Callable[["uvicorn.Server"], None]] = None,
) -> None:
    """Serve ``app`` on a Unix socket and/or a TCP listener under one server.

    Blocks until the server exits. Pass ``uds`` for a Unix socket (with the
    extra work it needs -- stale-file cleanup, permissions), ``host``/``port``
    for TCP, or both to bind them side by side; at least one must be given.

    Args:
        app: the ASGI application.
        uds: filesystem path for the Unix domain socket, or None for TCP-only.
        host: TCP bind address. Omit together with ``port`` to serve on the
            Unix socket only.
        port: TCP bind port.
        log_config: passed through to uvicorn.
        uds_permissions: mode applied to the socket file.
        on_server: called with the ``uvicorn.Server`` just before it starts,
            which is the only way to reach it from outside the loop this
            function owns; setting ``server.should_exit`` asks it to stop.
    """
    if uds is None and port is None:
        raise ValueError("serve requires a uds path or a TCP port")
    asyncio.run(
        _serve_with_uds(
            app,
            host=host,
            port=port,
            uds=uds,
            log_config=log_config,
            uds_permissions=uds_permissions,
            on_server=on_server,
        )
    )


async def _serve_with_uds(
    app,
    host: Optional[str],
    port: Optional[int],
    uds: Optional[str],
    log_config,
    uds_permissions: int,
    on_server: Optional[Callable[["uvicorn.Server"], None]] = None,
) -> None:
    """Bind the configured listeners and run them under one uvicorn server."""
    tcp_sockets: List[socket.socket] = []
    try:
        if port is not None:
            tcp_sockets.extend(bind_tcp_socket(host or "0.0.0.0", port))
            PACE_INFO(f"Serving on http://{host or '0.0.0.0'}:{port}")

        # TODO(post-release): move this TCP-only path into a serve() method and
        # keep _serve_with_uds UDS-only.
        if uds is None:
            await _run_server(app, tcp_sockets, log_config, on_server)
            return

        # If the UDS bind fails, the outer finally closes the already-bound TCP
        # listener so a retry won't hit EADDRINUSE; UnixListener unwinds its own
        # socket, file and lock.
        with UnixListener(uds, permissions=uds_permissions) as uds_sock:
            PACE_INFO(f"Serving on unix socket {uds} (mode {oct(uds_permissions)})")
            await _run_server(app, tcp_sockets + [uds_sock], log_config, on_server)
    finally:
        _close_listeners(tcp_sockets)


async def _run_server(app, sockets, log_config, on_server) -> None:
    """Run one uvicorn server over the given pre-bound listeners.

    ``create_server(sock=...)`` is family-agnostic, so an AF_UNIX listener is
    served just like the TCP ones.
    """
    config = uvicorn.Config(app, log_config=log_config)
    server = uvicorn.Server(config)
    if on_server is not None:
        on_server(server)
    await server.serve(sockets=sockets)
