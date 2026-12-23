# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest

from pace_agent.cli import main

try:
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )
except ImportError:
    ExportTraceServiceRequest = None


TRACE_ID = "01" * 16
PARENT_ID = "02" * 8
SPAN_ID = "03" * 8


def _attribute(key, value):
    return {"key": key, "value": {"stringValue": value}}


def _recording():
    return (
        json.dumps(
            {
                "resourceSpans": [
                    {
                        "resource": {
                            "attributes": [_attribute("service.name", "pace-agent")]
                        },
                        "scopeSpans": [
                            {
                                "scope": {"name": "pace-agent"},
                                "spans": [
                                    {
                                        "traceId": TRACE_ID,
                                        "spanId": SPAN_ID,
                                        "parentSpanId": PARENT_ID,
                                        "name": "execute_tool example",
                                        "startTimeUnixNano": "1000",
                                        "endTimeUnixNano": "2000",
                                        "links": [
                                            {"traceId": TRACE_ID, "spanId": PARENT_ID}
                                        ],
                                        "attributes": [
                                            _attribute("gen_ai.tool.name", "example"),
                                            _attribute(
                                                "gen_ai.tool.call.arguments",
                                                "private argument",
                                            ),
                                            _attribute(
                                                "agentscope.function.output",
                                                "private output",
                                            ),
                                        ],
                                        "status": {
                                            "code": 2,
                                            "message": "private error",
                                        },
                                        "events": [
                                            {"name": "exception"},
                                            {"name": "retry"},
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        )
        + "\n"
    )


@unittest.skipIf(
    ExportTraceServiceRequest is None, "OpenTelemetry protobuf is not installed"
)
class TestStudioImport(unittest.TestCase):
    def setUp(self):
        requests = self.requests = []
        statuses = self.statuses = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                requests.append((self.path, self.headers["Content-Type"], body))
                self.send_response(statuses.pop(0) if statuses else 200)
                self.end_headers()

            def log_message(self, fmt, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_import(self, source, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = main(["studio-import", str(source), "--url", self.url, *args])
        return rc, out.getvalue(), err.getvalue()

    def spans_sent(self):
        spans = []
        for path, content_type, body in self.requests:
            self.assertEqual(path, "/v1/traces")
            self.assertEqual(content_type, "application/x-protobuf")
            request = ExportTraceServiceRequest.FromString(body)
            (resource,) = request.resource_spans
            self.assertEqual(
                resource.resource.attributes[0].value.string_value, "pace-agent"
            )
            (scope,) = resource.scope_spans
            self.assertEqual(scope.scope.name, "pace-agent")
            spans.extend(scope.spans)
        return spans

    def test_import_multi_task_preserves_trace_identity_and_filters_content(self):
        for name in ("query_0", "query_1"):
            task = self.root / name
            task.mkdir()
            (task / "otel_traces.jsonl").write_text(_recording(), encoding="utf-8")
        (self.root / "ignored.jsonl").write_text(_recording(), encoding="utf-8")

        rc, out, err = self.run_import(self.root)

        self.assertEqual(rc, 0, err)
        self.assertIn("Sent 2 spans from 2 trace file(s)", out)
        for span in self.spans_sent():
            self.assertEqual(span.trace_id.hex(), TRACE_ID)
            self.assertEqual(span.span_id.hex(), SPAN_ID)
            self.assertEqual(span.parent_span_id.hex(), PARENT_ID)
            self.assertEqual(span.links[0].span_id.hex(), PARENT_ID)
            self.assertEqual(span.end_time_unix_nano - span.start_time_unix_nano, 1000)
            self.assertEqual(
                [attr.key for attr in span.attributes], ["gen_ai.tool.name"]
            )
            self.assertEqual(span.status.code, 2)
            self.assertEqual(span.status.message, "")
            self.assertEqual([event.name for event in span.events], ["retry"])

    def test_explicit_file_and_content_opt_in(self):
        path = self.root / "custom.otel.jsonl"
        recording = _recording()
        path.write_text(recording, encoding="utf-8")
        self.url += "/v1/traces/"
        rc, _, err = self.run_import(path, "--include-content")

        self.assertEqual(rc, 0, err)
        (span,) = self.spans_sent()
        self.assertEqual(span.status.message, "private error")
        self.assertEqual(span.attributes[1].value.string_value, "private argument")
        self.assertEqual(span.attributes[2].value.string_value, "private output")
        attrs = {attr.key: attr.value for attr in span.attributes}
        self.assertEqual(
            attrs["agentscope.function.input"].string_value, "private argument"
        )
        self.assertEqual(
            attrs["agentscope.function.output"].string_value, "private output"
        )
        self.assertEqual(span.events[0].name, "exception")
        self.assertEqual(path.read_text(encoding="utf-8"), recording)

    def test_import_can_fill_legacy_root_status_from_matching_profile_result(self):
        source = self.root / "otel_traces.jsonl"
        result = self.root / "result.json"
        for completed, agent, existing, expected in (
            (True, "example", 0, 1),
            (False, "example", 0, 2),
            (True, "other-agent", 0, 0),
            (True, "example", 2, 2),
            (None, "example", 0, 0),
        ):
            with self.subTest(completed=completed, agent=agent, existing=existing):
                self.requests.clear()
                doc = json.loads(_recording())
                spans = doc["resourceSpans"][0]["scopeSpans"][0]["spans"]
                spans[0]["attributes"].append(_attribute("gen_ai.tool.call.result", ""))
                spans[0]["attributes"] = [
                    attr
                    for attr in spans[0]["attributes"]
                    if attr["key"] != "agentscope.function.output"
                ]
                spans.append(
                    {
                        **spans[0],
                        "spanId": PARENT_ID,
                        "parentSpanId": "",
                        "name": "invoke_agent example",
                        "status": {"code": existing},
                        "attributes": [
                            _attribute("gen_ai.operation.name", "invoke_agent"),
                            _attribute("pace.agent.path", "example"),
                        ],
                    }
                )
                recording = json.dumps(doc)
                source.write_text(recording, encoding="utf-8")
                result.write_text(
                    json.dumps(
                        {
                            "cmd": "profile",
                            "agent": agent,
                            "completed": completed,
                            "answer": "example answer" if completed else None,
                        }
                    ),
                    encoding="utf-8",
                )

                rc, _, err = self.run_import(self.root, "--task-status")

                self.assertEqual(rc, 0, err)
                child, root = self.spans_sent()
                self.assertEqual(child.status.code, 2)
                self.assertEqual(root.status.code, expected)
                attrs = {attr.key: attr.value for attr in root.attributes}
                if expected != existing:
                    self.assertEqual(
                        attrs["pace.task.outcome"].string_value,
                        "completed" if completed else "incomplete",
                    )
                    if not completed:
                        self.assertEqual(
                            attrs["error.type"].string_value, "task_incomplete"
                        )
                else:
                    self.assertNotIn("pace.task.outcome", attrs)
                self.assertNotIn("gen_ai.output.messages", attrs)
                self.assertEqual(source.read_text(encoding="utf-8"), recording)

                self.requests.clear()
                rc, _, err = self.run_import(self.root, "--include-content")
                self.assertEqual(rc, 0, err)
                child, root = self.spans_sent()
                child_attrs = {attr.key: attr.value for attr in child.attributes}
                self.assertEqual(
                    child_attrs["agentscope.function.output"].string_value, '""'
                )
                root_attrs = {attr.key: attr.value for attr in root.attributes}
                self.assertEqual(root.status.code, existing)
                if completed and agent == "example":
                    reply = json.loads(
                        root_attrs["gen_ai.output.messages"].string_value
                    )
                    self.assertEqual(reply[0]["parts"][0]["content"], "example answer")
                else:
                    self.assertNotIn("gen_ai.output.messages", root_attrs)

    def test_reports_partial_failure_from_studio(self):
        file = self.root / "otel_traces.jsonl"
        file.write_text(_recording() * 3, encoding="utf-8")
        self.statuses[:] = [200, 413]

        rc, out, err = self.run_import(self.root)

        self.assertEqual(rc, 1)
        self.assertEqual(out, "")
        self.assertIn(
            "otel_traces.jsonl:2: Studio returned HTTP 413 (1 spans sent)", err
        )
        self.assertEqual(len(self.requests), 2)

    def test_missing_empty_and_malformed_inputs_report_errors(self):
        for content, message in (
            (None, "no otel_traces.jsonl"),
            ("\n", "no spans"),
            ("{private invalid input}", ":1: Studio import failed: invalid OTLP JSON"),
        ):
            with self.subTest(message=message):
                if content is not None:
                    (self.root / "otel_traces.jsonl").write_text(
                        content, encoding="utf-8"
                    )
                rc, _, err = self.run_import(self.root)
                self.assertEqual(rc, 1)
                self.assertIn(message, err)
                self.assertNotIn("private invalid input", err)
        self.assertEqual(self.requests, [])
