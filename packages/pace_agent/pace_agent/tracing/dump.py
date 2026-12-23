# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Load a PACE Agent trajectory from a DuckDB trace dump."""

from __future__ import annotations

import json
import os


def find_dump(path):
    """Return a DuckDB dump path, or None.

    Accepts a ``.duckdb`` file or a run directory containing ``otel_traces.duckdb``.
    """
    if not path:
        return None
    path = os.path.abspath(path)
    if os.path.isfile(path) and path.endswith(".duckdb"):
        return path
    cand = os.path.join(path, "otel_traces.duckdb")
    if os.path.isfile(cand):
        return cand
    return None


def dump_out_dir(path):
    """Directory to write optimize artifacts for a dump path."""
    path = os.path.abspath(path)
    if os.path.isfile(path) and path.endswith(".duckdb"):
        return os.path.dirname(path) or "."
    return path


def _has_table(con, name):
    try:
        con.execute(f'SELECT 1 FROM "{name}" LIMIT 0')
        return True
    except Exception:  # noqa: BLE001 - table missing
        return False


def _raise_if_run_failed(con, path):
    """Refuse a dump whose profile run recorded nothing because every model call failed."""
    from pace_agent.errors import TraceNotReplayable

    if not _has_table(con, "traces"):
        return
    total, failed, error_class, preview = con.execute(
        "SELECT COUNT(*), COUNT(*) FILTER (WHERE success = 0), "
        "ANY_VALUE(error_class) FILTER (WHERE success = 0), "
        "ANY_VALUE(response_preview) FILTER (WHERE success = 0) FROM traces"
    ).fetchone()
    if not total or failed < total:
        return
    try:
        message = json.loads(preview or "{}").get("error")
    except (TypeError, ValueError, AttributeError):
        message = None
    reason = ": ".join(part for part in (error_class, message) if part) or "failed"
    raise TraceNotReplayable(
        f"{path}: the profile run recorded no trajectory; all {total} model call(s) "
        f"failed ({reason}). Check the LLM endpoint in the run config and profile again"
    )


def _has_column(con, table, column):
    if not _has_table(con, table):
        return False
    return any(
        r[1] == column for r in con.execute(f"PRAGMA table_info('{table}')").fetchall()
    )


def _blob(value):
    return bytes(value) if isinstance(value, (bytearray, memoryview)) else value


def _trace_responses(con):
    if not _has_column(con, "traces", "snapshot_json"):
        return
    cursor = con.execute(
        "SELECT snapshot_json FROM traces ORDER BY started_at_ms NULLS LAST"
    )
    while rows := cursor.fetchmany(128):
        for (snapshot,) in rows:
            if not snapshot:
                continue
            try:
                response = json.loads(snapshot).get("response")
            except (TypeError, ValueError, AttributeError):
                continue
            if response is not None:
                yield response


def dump_has_trajectory(path):
    """Distinguish a replay recording (including older dumps) from diagnostics only."""
    try:
        import duckdb
    except ImportError:
        return False
    try:
        with duckdb.connect(path, read_only=True) as con:
            for table in ("run_meta", "pace_ops", "page_snapshots"):
                if (
                    _has_table(con, table)
                    and con.execute(f'SELECT 1 FROM "{table}" LIMIT 1').fetchone()
                ):
                    return True
            return next(_trace_responses(con), None) is not None
    except duckdb.Error:
        # Discovery skips broken/missing tapes; direct loads still explain the error.
        return False


def _recorded_run(con, tools, snapshots):
    """The exact recorded ``Trajectory`` of a dump written with its run state (model turns,
    requests, buckets and meta), or None for an older or foreign dump."""
    from pace_agent.replay import codec
    from pace_agent.replay.trajectory import Trajectory

    if not _has_column(con, "run_meta", "state"):
        return None
    row = con.execute(
        "SELECT e2e, llm_time, state FROM run_meta WHERE state IS NOT NULL LIMIT 1"
    ).fetchone()
    if not row:
        return None
    e2e, llm_time, blob = row
    state = codec.loads(_blob(blob))
    tape, requests = [], []
    if _has_table(con, "pace_llm"):
        for response, request in con.execute(
            "SELECT response, request FROM pace_llm ORDER BY seq"
        ).fetchall():
            tape.append(codec.loads(_blob(response)))
            if request is not None:
                requests.append(codec.loads(_blob(request)))
    meta = dict(state.get("meta") or {})
    if state.get("snapshots") is not None:
        meta["snapshots"] = list(state["snapshots"])
    elif state.get("has_snapshots") or snapshots:
        meta["snapshots"] = snapshots
    meta.setdefault("source", "otel_traces.duckdb")
    return Trajectory(
        tools=tools,
        llm_tape=tape,
        llm_time=float(llm_time or 0.0),
        e2e=float(e2e or 0.0),
        shim_buckets=state.get("shim_buckets") or {},
        run_metrics=state.get("run_metrics") or {},
        meta=meta,
        llm_requests=requests if state.get("has_requests") else [],
    )


def trajectory_from_duckdb(path):
    """Rebuild a ``Trajectory`` from ``pace_ops`` / snapshots / traces in ``path``."""
    import duckdb

    from pace_agent.replay import codec
    from pace_agent.replay.trajectory import ToolCall, Trajectory

    con = duckdb.connect(path, read_only=True)
    try:
        tools = []
        if _has_table(con, "pace_ops"):
            rows = con.execute(
                "SELECT seq, op, bucket, io_pattern, naive_time_s, payload "
                "FROM pace_ops ORDER BY seq"
            ).fetchall()
            for _seq, op, bucket, io_pattern, naive_time, payload in rows:
                blob = payload
                if isinstance(blob, bytearray):
                    blob = bytes(blob)
                decoded = (
                    codec.loads(blob)
                    if blob
                    else {"args": (), "kw": {}, "output": None}
                )
                args = decoded.get("args") or ()
                if not isinstance(args, tuple):
                    args = tuple(args)
                tools.append(
                    ToolCall(
                        op,
                        bucket or "",
                        bool(io_pattern),
                        args,
                        decoded.get("kw") or {},
                        decoded.get("output"),
                        float(naive_time or 0.0),
                    )
                )

        snapshots = []
        if _has_table(con, "page_snapshots"):
            snapshots = [
                html
                for (_seq, html) in con.execute(
                    "SELECT seq, html FROM page_snapshots ORDER BY seq"
                ).fetchall()
            ]

        recorded = _recorded_run(con, tools, snapshots)
        if recorded is not None:
            return recorded

        llm_tape = list(_trace_responses(con))
        llm_time = 0.0
        if _has_table(con, "traces"):
            dur = con.execute(
                "SELECT SUM(duration_ms) FROM traces WHERE duration_ms IS NOT NULL"
            ).fetchone()
            if dur and dur[0]:
                llm_time = float(dur[0]) / 1000.0

        meta = {}
        e2e = 0.0
        row = None
        if _has_table(con, "run_meta"):
            row = con.execute(
                "SELECT e2e, llm_time, agent, replay_mode, meta_json FROM run_meta LIMIT 1"
            ).fetchone()
            if row:
                e2e = float(row[0] or 0.0)
                if row[1]:
                    llm_time = float(row[1])
                extra = {}
                if row[4]:
                    try:
                        extra = json.loads(row[4])
                    except (TypeError, ValueError):
                        extra = {}
                meta = dict(extra)
                if row[2]:
                    meta.setdefault("agent", row[2])
                if row[3]:
                    meta.setdefault("replay_mode", row[3])
        if not (row or tools or snapshots):
            _raise_if_run_failed(con, path)
        if snapshots:
            meta["snapshots"] = snapshots
            meta["replay_mode"] = "browser-snapshot"
        elif tools:
            meta["replay_mode"] = "otel-dump"
        else:
            meta["replay_mode"] = "llm-only"
        meta.setdefault("source", "otel_traces.duckdb")
        if not e2e:
            e2e = llm_time + sum(t.naive_time for t in tools)
        return Trajectory(
            tools=tools,
            llm_tape=llm_tape,
            llm_time=llm_time,
            e2e=e2e,
            meta=meta,
        )
    finally:
        con.close()
