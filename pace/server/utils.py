# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portion of this file consists of AI-generated code.
# ******************************************************************************

from __future__ import annotations

from typing import List, Optional

import os
import socket
import time

import requests

UDS_ENGINE_PREFIX = "unix:"


def engine_uds_path(base: Optional[str], instance_id: int) -> Optional[str]:
    """Socket path for one engine instance, or None if sockets are disabled."""
    if not base:
        return None
    return f"{base}.{instance_id}"


def engine_instance_url(
    host: str,
    base_port: int,
    uds_base: Optional[str],
    instance_id: int,
) -> str:
    """Router-side address for engine instance *instance_id*."""
    uds = engine_uds_path(uds_base, instance_id)
    if uds:
        return f"{UDS_ENGINE_PREFIX}{uds}"
    return f"http://{host}:{base_port + instance_id}"


def build_engine_instance_urls(
    host: str,
    base_port: int,
    uds_base: Optional[str],
    num_instances: int,
) -> List[str]:
    """Build per-instance engine URLs from host/port or a UDS base path."""
    if num_instances < 1:
        raise ValueError("num_instances must be >= 1")
    return [
        engine_instance_url(host, base_port, uds_base, i) for i in range(num_instances)
    ]


def wait_for_server_ready(configs, timeout=1000, initial_delay=0.5):
    """
    Poll server health endpoints until all are ready or timeout is reached.

    Args:
        configs: List of dicts with 'host', 'port', 'endpoint' or single dict.
            A config may also carry 'uds', in which case readiness is probed
            over that Unix socket instead of over TCP.
        timeout: Maximum wait time in seconds
        initial_delay: Initial delay between checks

    Returns:
        bool: True if all servers ready, False if timeout
    """
    if isinstance(configs, dict):
        configs = [configs]

    for config in configs:
        config.setdefault("endpoint", "get_health")

    start_time = time.time()
    delay = initial_delay

    while time.time() - start_time < timeout:
        if all(_check_endpoint(config) for config in configs):
            return True
        time.sleep(delay)
        delay = min(delay * 1.5, 2.0)

    return False


def _check_endpoint(config):
    """Check if single endpoint is ready."""
    if config.get("uds"):
        return _check_uds_endpoint(config["uds"], config["endpoint"])
    url = f"http://{config['host']}:{config['port']}/{config['endpoint']}"
    try:
        return requests.get(url, timeout=2).status_code == 200
    except requests.exceptions.RequestException:
        return False


def _check_uds_endpoint(path, endpoint, timeout=2):
    """Check readiness over a Unix domain socket.

    Probing the socket rather than the port means a socket that failed to bind
    is caught at startup, instead of on the first request that tries to use it.

    ``requests`` has no Unix-socket transport and only the status line matters
    here, so this speaks the little HTTP/1.1 it needs directly.
    """
    if not os.path.exists(path):
        return False

    # Callers pass the endpoint without a leading slash, but accept both forms
    # rather than sending a request line with a doubled slash.
    endpoint = endpoint.lstrip("/")

    request = (
        f"GET /{endpoint} HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Connection: close\r\n\r\n"
    ).encode()

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(path)
            sock.sendall(request)
            status_line = b""
            while b"\r\n" not in status_line:
                chunk = sock.recv(256)
                if not chunk:
                    break
                status_line += chunk
    except OSError:
        return False

    return status_line.split(b"\r\n")[0].endswith(b"200 OK")
