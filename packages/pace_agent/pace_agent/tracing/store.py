# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""DuckDB sink for PACE Agent traces.

LLM turns land in ``traces``; tool hops in ``tool_calls`` / ``tool_results``.
The ``traces`` / ``tool_calls`` / ``tool_results`` / ``observations`` rows are derived from
the run's OpenTelemetry spans by the OTel exporter — not the wider HTTP-capture schema (TTFT,
stream probes, …). ``pace_llm`` / ``pace_ops`` / ``page_snapshots`` / ``run_meta`` hold the
replay recording, which is not trace data and is written directly.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import shutil
import stat
import tempfile
import threading
from contextlib import nullcontext
from datetime import datetime, timezone

# the live run (characterization sample) the model and tool calls being dumped belong to
_LIVE_RUN = contextvars.ContextVar("pace_agent_otel_live_run", default=None)


@contextlib.contextmanager
def live_run(index, agent=None):
    """Tag the spans started inside, and the ``traces`` / ``tool_calls`` / ``tool_results``
    rows dumped from them, with live run ``index``: which run of a characterization they
    came from. With ``agent``, the run is also an ``invoke_agent`` span of its own."""
    from pace_agent.otel import RUN_ATTR, agent_span

    token = _LIVE_RUN.set(index)
    try:
        with agent_span(agent, **{RUN_ATTR: index}) if agent else nullcontext() as span:
            yield span
    finally:
        _LIVE_RUN.reset(token)


def current_live_run():
    """The characterization run id set by :func:`live_run`, or None outside one."""
    return _LIVE_RUN.get()


def _tagged(row):
    run = _LIVE_RUN.get()
    if run is None or row.get("pace_run") is not None:
        return row
    return {**row, "pace_run": run}


_SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS traces (
      trace_id VARCHAR,
      request_id VARCHAR,
      api_family VARCHAR,
      endpoint_id VARCHAR,
      provider_key VARCHAR,
      request_method VARCHAR,
      request_path VARCHAR,
      capture_mode VARCHAR,
      state VARCHAR,
      started_at VARCHAR,
      started_at_ms BIGINT,
      last_updated_at VARCHAR,
      last_updated_at_ms BIGINT,
      completed_at VARCHAR,
      completed_at_ms BIGINT,
      duration_ms BIGINT,
      status_code INTEGER,
      success INTEGER,
      error_class VARCHAR,
      session_id VARCHAR,
      session_source VARCHAR,
      request_model VARCHAR,
      response_model VARCHAR,
      model VARCHAR,
      component VARCHAR,
      request_stream INTEGER,
      request_messages_count INTEGER,
      request_input_count INTEGER,
      input_tokens INTEGER,
      cached_input_tokens INTEGER,
      uncached_input_tokens INTEGER,
      output_tokens INTEGER,
      total_tokens INTEGER,
      response_id VARCHAR,
      request_preview VARCHAR,
      response_preview VARCHAR,
      request_tools_count INTEGER,
      request_tool_names VARCHAR,
      request_has_tool_result INTEGER,
      request_tool_result_count INTEGER,
      request_body_bytes INTEGER,
      response_tool_calls_count INTEGER,
      response_tool_names_called VARCHAR,
      response_stop_reason VARCHAR,
      response_has_tool_calls INTEGER,
      response_body_bytes INTEGER,
      tags_json VARCHAR,
      snapshot_json VARCHAR,
      pace_run INTEGER
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tool_calls (
      tool_call_key VARCHAR,
      trace_id VARCHAR,
      session_id VARCHAR,
      api_family VARCHAR,
      endpoint_id VARCHAR,
      provider_key VARCHAR,
      model VARCHAR,
      tool_call_id VARCHAR,
      tool_name VARCHAR,
      tool_type VARCHAR,
      source_api_shape VARCHAR,
      call_started_at VARCHAR,
      call_started_at_ms BIGINT,
      call_completed_at VARCHAR,
      call_completed_at_ms BIGINT,
      call_arguments_bytes INTEGER,
      call_payload_bytes INTEGER,
      pace_run INTEGER
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tool_results (
      tool_result_key VARCHAR,
      trace_id VARCHAR,
      session_id VARCHAR,
      api_family VARCHAR,
      endpoint_id VARCHAR,
      provider_key VARCHAR,
      model VARCHAR,
      tool_call_id VARCHAR,
      tool_name VARCHAR,
      tool_type VARCHAR,
      source_api_shape VARCHAR,
      result_received_at VARCHAR,
      result_received_at_ms BIGINT,
      result_forwarded_at VARCHAR,
      result_forwarded_at_ms BIGINT,
      result_content_bytes INTEGER,
      result_payload_bytes INTEGER,
      pace_run INTEGER
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS observations (
      observation_id BIGINT,
      trace_id VARCHAR,
      event_type VARCHAR,
      ts VARCHAR,
      event_name VARCHAR,
      payload_json VARCHAR
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS pace_ops (
      seq INTEGER,
      session_id VARCHAR,
      op VARCHAR,
      bucket VARCHAR,
      io_pattern INTEGER,
      naive_time_s DOUBLE,
      payload BLOB
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS page_snapshots (
      seq INTEGER,
      html VARCHAR
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS pace_llm (
      seq INTEGER,
      session_id VARCHAR,
      kind VARCHAR,
      latency_s DOUBLE,
      prompt_tokens INTEGER,
      completion_tokens INTEGER,
      response BLOB,
      request BLOB
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS run_meta (
      session_id VARCHAR,
      e2e DOUBLE,
      llm_time DOUBLE,
      agent VARCHAR,
      replay_mode VARCHAR,
      meta_json VARCHAR,
      state BLOB,
      trace_json VARCHAR
    )
    """,
]


def _import_duckdb():
    try:
        import duckdb  # noqa: WPS433
    except ImportError as e:
        raise ImportError(
            "DuckDB is required to dump traces. "
            "Install it with: pip install 'pace-agent[otel]'"
        ) from e
    return duckdb


def dumps(obj, *, limit=None):
    """JSON-encode ``obj``; truncate to ``limit`` characters when set."""
    try:
        text = json.dumps(obj, default=str, ensure_ascii=False)
    except TypeError:
        text = json.dumps(str(obj), ensure_ascii=False)
    if limit is not None and len(text) > limit:
        return text[:limit] + f"...({len(text)} chars)"
    return text


def iso_now(dt=None):
    dt = dt or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def epoch_ms(dt=None):
    dt = dt or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _dump_identity(path):
    """Do not replace an active (or recoverable) database or a non-regular file."""
    from pace_agent.errors import ConfigError

    if os.path.lexists(path + ".wal"):
        raise ConfigError(f"trace dump has an existing DuckDB journal: {path}.wal")
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ConfigError(f"trace dump destination is not a regular file: {path}")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


class DuckDBTraceStore:
    """Trace database for one run."""

    def __init__(self, path, *, fresh=False):
        duckdb = _import_duckdb()
        from pace_agent.errors import ConfigError

        self.path = path
        self._destination = os.path.abspath(path)
        self._lock = threading.Lock()
        self._previous = _dump_identity(self._destination)
        self.replacing = self._previous is not None
        if self.replacing and fresh:
            # A user-supplied path may point at some other database. Only replace
            # a PACE Agent dump, never an arbitrary file.
            try:
                with duckdb.connect(self._destination, read_only=True) as con:
                    tables = {name for (name,) in con.execute("SHOW TABLES").fetchall()}
            except duckdb.Error:
                tables = set()
            if not {"traces", "pace_ops", "run_meta"} <= tables:
                raise ConfigError(f"refusing to replace non-PACE Agent dump: {path}")
        directory = os.path.dirname(self._destination)
        os.makedirs(directory, exist_ok=True)
        # DuckDB controls the journal and spill files' permissions. Keep them in
        # a private directory and publish only the closed, checkpointed database.
        self._workspace = tempfile.TemporaryDirectory(
            dir=directory, prefix=".pace-otel-"
        )
        self.staging_dir = self._workspace.name
        self._staged = os.path.join(self.staging_dir, "trace.duckdb")
        self._con = None
        # rows wait here and are written in one transaction at close: a commit per row is
        # what made tracing slow the traced thread
        self._pending = []
        self._on_close = []
        try:
            if self.replacing and not fresh:
                shutil.copyfile(self._destination, self._staged)
            self._con = duckdb.connect(self._staged)
            os.chmod(self._staged, 0o600)
            for stmt in _SCHEMA:
                self._con.execute(stmt)
            row = self._con.execute(
                "SELECT COALESCE(MAX(observation_id), 0) FROM observations"
            ).fetchone()
            self._obs_id = int(row[0] or 0)
            self._columns = {
                t: {
                    r[1]
                    for r in self._con.execute(f"PRAGMA table_info('{t}')").fetchall()
                }
                for t in (
                    "traces",
                    "tool_calls",
                    "tool_results",
                    "observations",
                    "pace_ops",
                    "pace_llm",
                    "page_snapshots",
                    "run_meta",
                )
            }
        except BaseException:
            self.close(publish=False)
            raise

    def on_close(self, fn):
        """Call ``fn()`` when the store closes, before its rows are written."""
        self._on_close.append(fn)

    def close(self, *, publish=True):
        hooks, self._on_close = self._on_close, []
        for fn in hooks:
            fn()
        with self._lock:
            try:
                if self._con is None:
                    return
                con = self._con
                self._con = None
                if publish:
                    try:
                        self._write_pending(con)
                        con.execute("CHECKPOINT")
                    finally:
                        con.close()
                    if _dump_identity(self._destination) != self._previous:
                        raise OSError(f"trace dump changed during capture: {self.path}")
                    os.replace(self._staged, self._destination)
                else:
                    con.close()
            finally:
                self._workspace.cleanup()

    def insert_trace(self, row):
        self._insert("traces", _tagged(row))

    def insert_tool_call(self, row):
        self._insert("tool_calls", _tagged(row))

    def insert_tool_result(self, row):
        self._insert("tool_results", _tagged(row))

    def insert_pace_op(self, row):
        self._insert("pace_ops", row)

    def insert_pace_llm(self, row):
        self._insert("pace_llm", row)

    def insert_page_snapshot(self, seq, html):
        self._insert(
            "page_snapshots", {"seq": seq, "html": html if html is not None else ""}
        )

    def insert_run_meta(self, row):
        self._insert("run_meta", row)

    def insert_observation(self, *, trace_id, event_type, event_name, payload, ts=None):
        with self._lock:
            self._obs_id += 1
            oid = self._obs_id
        self._insert(
            "observations",
            {
                "observation_id": oid,
                "trace_id": trace_id,
                "event_type": event_type,
                "ts": ts or iso_now(),
                "event_name": event_name,
                "payload_json": dumps(payload, limit=512_000),
            },
        )

    def _insert(self, table, row):
        known = self._columns.get(table)
        cols = tuple(c for c in row if known is None or c in known)
        if not cols:
            return
        with self._lock:
            self._pending.append((table, cols, [row[c] for c in cols]))

    def _write_pending(self, con):
        """Write the queued rows in one transaction; if one is rejected, write them one by
        one so only that row is lost."""
        pending, self._pending = self._pending, []
        if not pending:
            return
        batches = {}
        for table, cols, values in pending:
            batches.setdefault((table, cols), []).append(values)
        try:
            con.execute("BEGIN TRANSACTION")
            for (table, cols), rows in batches.items():
                con.executemany(_insert_sql(table, cols), rows)
            con.execute("COMMIT")
        except Exception:  # noqa: BLE001
            con.execute("ROLLBACK")
            for table, cols, values in pending:
                try:
                    con.execute(_insert_sql(table, cols), values)
                except Exception:  # noqa: BLE001
                    continue


def _insert_sql(table, cols):
    placeholders = ", ".join(["?"] * len(cols))
    return f'INSERT INTO "{table}" ({", ".join(cols)}) VALUES ({placeholders})'


class NullTraceStore:
    """OTLP-only runs still wrap the LLM; they just skip the local DuckDB dump."""

    path = None

    def close(self):
        return None

    def on_close(self, fn):
        return None

    def insert_trace(self, row):
        return None

    def insert_tool_call(self, row):
        return None

    def insert_tool_result(self, row):
        return None

    def insert_pace_op(self, row):
        return None

    def insert_pace_llm(self, row):
        return None

    def insert_page_snapshot(self, seq, html):
        return None

    def insert_run_meta(self, row):
        return None

    def insert_observation(self, *, trace_id, event_type, event_name, payload, ts=None):
        return None
