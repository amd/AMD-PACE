# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Send a saved PACE OTLP JSONL recording to AgentScope Studio without replay."""

import base64
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pace_agent.tracing.session import OTEL_FILE
from pace_agent.errors import PaceAgentError
from pace_agent.otel import (
    TASK_INCOMPLETE,
    TASK_OUTCOME_ATTR,
    map_otlp_json_ids,
    task_output_messages,
    viewer_attributes,
    viewer_keeps_event,
)

DEFAULT_STUDIO_URL = "http://127.0.0.1:3000"


def _trace_files(source):
    source = Path(source)
    if source.is_file():
        return [source]
    return [
        path
        for path in (source / OTEL_FILE, *sorted(source.glob(f"query_*/{OTEL_FILE}")))
        if path.is_file()
    ]


def _traces_endpoint(url):
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or parts.query
        or parts.fragment
    ):
        raise ValueError("use a Studio HTTP(S) base URL or /v1/traces endpoint")
    path = parts.path.rstrip("/")
    if not path.endswith("/v1/traces"):
        path += "/v1/traces"
    return urlunsplit(parts._replace(path=path))


def _filter_attributes(message, include_content):
    """Apply the viewer content policy to a protobuf message's ``attributes``."""
    from opentelemetry.proto.common.v1.common_pb2 import AnyValue

    attrs = {}
    for attr in message.attributes:
        attrs[attr.key] = AnyValue()
        attrs[attr.key].CopyFrom(attr.value)
    kept = viewer_attributes(
        attrs,
        include_content,
        empty=AnyValue(string_value=""),
        quoted=AnyValue(string_value='""'),
    )
    if list(kept) == list(attrs):
        return
    del message.attributes[:]
    for key, value in kept.items():
        message.attributes.add(key=key).value.CopyFrom(value)


def _saved_profile_result(trace_path, *, strict):
    path = trace_path.with_name("result.json")
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        if strict:
            raise PaceAgentError(f"cannot read profile outcome from {path}") from exc
        return None
    if (
        isinstance(result, dict)
        and result.get("cmd") == "profile"
        and not result.get("error")
        and isinstance(result.get("agent"), str)
    ):
        return result
    return None


def _apply_saved_result(span, result, *, task_status, include_content):
    if result is None or span.parent_span_id:
        return
    attrs = {attr.key: attr.value for attr in span.attributes}
    operation = attrs.get("gen_ai.operation.name")
    agent_path = attrs.get("pace.agent.path")
    if (
        operation is None
        or operation.string_value != "invoke_agent"
        or agent_path is None
        or agent_path.string_value != result["agent"]
    ):
        return
    completed = result.get("completed")
    if (
        task_status
        and isinstance(completed, bool)
        and span.status.code == span.status.STATUS_CODE_UNSET
    ):
        span.attributes.add(key=TASK_OUTCOME_ATTR).value.string_value = (
            "completed" if completed else "incomplete"
        )
        if completed:
            span.status.code = span.status.STATUS_CODE_OK
        else:
            span.attributes.add(key="error.type").value.string_value = TASK_INCOMPLETE
            span.status.code = span.status.STATUS_CODE_ERROR
    if include_content and "gen_ai.output.messages" not in attrs:
        messages = task_output_messages(result.get("answer"))
        if messages is not None:
            span.attributes.add(key="gen_ai.output.messages").value.string_value = (
                json.dumps(messages, ensure_ascii=False)
            )


def _decode_request(
    line, request_type, parse_dict, include_content, result, task_status
):
    doc = json.loads(line)
    map_otlp_json_ids(
        doc, lambda value: base64.b64encode(bytes.fromhex(value)).decode("ascii")
    )
    request = parse_dict(doc, request_type())
    count = 0
    for resource in request.resource_spans:
        _filter_attributes(resource.resource, include_content)
        for scope in resource.scope_spans:
            _filter_attributes(scope.scope, include_content)
            for span in scope.spans:
                if (
                    len(span.trace_id) != 16
                    or not any(span.trace_id)
                    or len(span.span_id) != 8
                    or not any(span.span_id)
                    or (span.parent_span_id and len(span.parent_span_id) != 8)
                ):
                    raise ValueError("invalid OTLP span identifiers")
                count += 1
                _apply_saved_result(
                    span,
                    result,
                    task_status=task_status,
                    include_content=include_content,
                )
                if not include_content:
                    span.status.ClearField("message")
                _filter_attributes(span, include_content)
                for link in span.links:
                    _filter_attributes(link, include_content)
                for i in reversed(range(len(span.events))):
                    event = span.events[i]
                    keys = {attr.key for attr in event.attributes}
                    if viewer_keeps_event(event.name, keys, include_content):
                        _filter_attributes(event, include_content)
                    else:
                        del span.events[i]
    return request, count


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def import_traces(
    source, url=DEFAULT_STUDIO_URL, *, include_content=False, task_status=False
):
    """Upload PACE trace files to Studio. Return the number of spans and files sent."""
    paths = _trace_files(source)
    if not paths:
        raise PaceAgentError(f"no {OTEL_FILE} found in {source}")
    try:
        from google.protobuf.json_format import ParseDict, ParseError
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
            ExportTraceServiceRequest,
        )
    except ImportError as exc:
        raise PaceAgentError(
            "Studio import needs pip install 'pace-agent[otel]'"
        ) from exc

    try:
        endpoint = _traces_endpoint(url)
    except ValueError as exc:
        raise PaceAgentError(f"invalid Studio URL: {exc}") from exc

    opener = build_opener(_NoRedirect())
    sent = files = 0
    for path in paths:
        line_number = 0
        file_sent = False
        result = (
            _saved_profile_result(path, strict=task_status)
            if task_status or include_content
            else None
        )
        try:
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    payload, count = _decode_request(
                        line,
                        ExportTraceServiceRequest,
                        ParseDict,
                        include_content,
                        result,
                        task_status,
                    )
                    if not count:
                        continue
                    # Studio 1.0.9 may return 200 for standard OTLP JSON without
                    # ingesting it. Its protobuf decoder reads the fields correctly.
                    req = Request(
                        endpoint,
                        data=payload.SerializeToString(),
                        headers={"Content-Type": "application/x-protobuf"},
                        method="POST",
                    )
                    with opener.open(req, timeout=10):
                        pass
                    sent += count
                    file_sent = True
        except HTTPError as exc:
            exc.close()
            raise PaceAgentError(
                f"{path}:{line_number}: Studio returned HTTP {exc.code} ({sent} spans sent)"
            ) from exc
        except (
            URLError,
            OSError,
            ParseError,
            AttributeError,
            TypeError,
            ValueError,
        ) as exc:
            # Do not echo parse errors; they can quote the recording's payload.
            detail = (
                "invalid OTLP JSON"
                if isinstance(exc, (ParseError, AttributeError, TypeError, ValueError))
                else type(exc).__name__
            )
            raise PaceAgentError(
                f"{path}:{line_number}: Studio import failed: {detail} ({sent} spans sent)"
            ) from exc
        files += int(file_sent)
    if not sent:
        raise PaceAgentError(f"no spans found in {source}")
    return sent, files
