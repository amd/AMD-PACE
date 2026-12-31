# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Least-in-flight HTTP forwarder for several identical pace-server replicas.

vLLM-SR's remote embedding backend takes a single endpoint. Run two (or more)
pace-server replicas of the embedding model on separate cores and point vLLM-SR
at this forwarder: every request goes to the replica with the fewest requests in
flight. ``GET /_stats`` returns per-replica request counts.

Usage::

    python pace_embed_balancer.py <listen_port> <replica_router_port> [<replica_router_port> ...]
"""

import sys

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

LISTEN = int(sys.argv[1])
BACKENDS = [f"http://127.0.0.1:{p}" for p in sys.argv[2:]]
inflight = [0] * len(BACKENDS)
total = [0] * len(BACKENDS)


async def handle(req):
    if req.path == "/_stats":
        return web.json_response({"total": total, "inflight": inflight})
    i = min(range(len(BACKENDS)), key=lambda k: (inflight[k], total[k]))
    inflight[i] += 1
    total[i] += 1
    try:
        body = await req.read()
        headers = {"Content-Type": req.headers.get("Content-Type", "application/json")}
        async with req.app["session"].request(
            req.method, BACKENDS[i] + req.path_qs, data=body, headers=headers
        ) as r:
            return web.Response(
                body=await r.read(), status=r.status, content_type=r.content_type
            )
    finally:
        inflight[i] -= 1


async def on_startup(app):
    app["session"] = ClientSession(
        connector=TCPConnector(limit=0), timeout=ClientTimeout(total=300)
    )


async def on_cleanup(app):
    await app["session"].close()


if __name__ == "__main__":
    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle)
    web.run_app(app, host="127.0.0.1", port=LISTEN, print=None)
