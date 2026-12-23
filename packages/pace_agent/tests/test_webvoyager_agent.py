# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Browser-gated WebVoyager suite.

Groups three concerns, each in its own TestCase, all sharing the same browser gate and
temp-page helper and all skipping cleanly when no Chrome is available:

  * TestWebvoyagerAgent      -- agent + browser primitives (flags, vision, observe replay,
                                a stubbed live run, click/read, screenshot).
  * TestWebvoyagerActOpsAB   -- the PACE Agent tool ops applied *externally* to a captured
                                accessibility tree + rendered HTML; optimized == naive.
  * TestWebvoyagerOpsE2E     -- the real agent drives the ops itself; the recorded tool
                                calls are parity-checked (optimized == naive) end to end.
  * TestWebvoyagerLiveLLME2E -- opt-in: a REAL LLM (real API calls) drives the real agent
                                over a real browser to complete a task; skipped by default.
"""

import contextlib
import getpass
import json
import os
import shutil
import socket
import tempfile
import unittest
import urllib.parse
import urllib.request
import warnings
from unittest import mock

from pace_agent.bench.workloads.browser import (
    BrowserUnavailable,
    SeleniumBrowser,
    _browser_flags,
)
from pace_agent.capture import CaptureContext
from pace_agent.registry import get_tool
from pace_agent.replay import Recorder

WIRED_OPS = {"dedup", "html_parse", "json_serialize", "json_deserialize"}

_WEBVOYAGER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "pace_agent",
    "benchmarks",
    "webvoyager",
    "adapter.py",
)

_NAV = ["Home", "Products", "Deals", "Cart", "Sign in", "Support", "About"]


class StubLLM:
    """Offline LLM double with every attribute the WebVoyager agent + Recorder read:
    token-accounting lists (agent) and record_into/replay_from (Recorder tape)."""

    def __init__(self, replies):
        self._replies = list(replies)
        self._i = 0
        self._tape = None
        self._recording = False
        self.calls = []
        self.prompt_tokens = []
        self.completion_tokens = []
        self.cached_tokens = []
        self.reasoning_tokens = []

    def record_into(self, tape):
        self._tape, self._recording = tape, True

    def replay_from(self, tape):
        self._tape, self._recording = list(tape), False

    def complete(self, msgs):
        self.calls.append(0.0)
        r = self._replies[min(self._i, len(self._replies) - 1)]
        self._i += 1
        if self._recording and self._tape is not None:
            self._tape.append(r)
        return r


class TestWebvoyagerTrace(unittest.TestCase):
    def test_observe_spans_are_children_of_the_live_attempt(self):
        try:
            import duckdb  # noqa: F401
            from opentelemetry.sdk import trace  # noqa: F401
        except ImportError:
            self.skipTest("the otel extra is not installed")
        from pace_agent.tracing.store import live_run
        from pace_agent.tracing.session import tracing_run
        from pace_agent.config import RunConfig
        from pace_agent.benchmarks.webvoyager import adapter as webvoyager
        from pace_agent.otel import agent_span

        br = mock.Mock()
        br.observe_ax.return_value = ("[1] heading Example Domain", {})
        br.driver.current_url = "https://example.com/"
        br.driver.page_source = "<h1>Example Domain</h1>"
        llm = StubLLM(["Action: Scroll [WINDOW]; down", "ANSWER: Example Domain"])
        cfg = RunConfig(otel={"duckdb": True, "otlp_endpoint": False})

        with tempfile.TemporaryDirectory() as out:
            with (
                mock.patch.object(webvoyager, "open_browser", return_value=br),
                tracing_run(cfg, out),
                agent_span("webvoyager"),
                live_run(1, agent="webvoyager"),
            ):
                result = webvoyager.WebVoyagerAdapter().run(
                    llm, {"capture_snapshots": False}
                )
            with open(os.path.join(out, "otel_traces.jsonl")) as f:
                spans = [
                    span
                    for line in f
                    for resource in json.loads(line)["resourceSpans"]
                    for scope in resource["scopeSpans"]
                    for span in scope["spans"]
                ]

        self.assertEqual(result["answer"], "Example Domain")
        self.assertEqual(br.observe_ax.call_count, 2)
        attempt = next(
            s
            for s in spans
            if s["name"] == "invoke_agent webvoyager" and s.get("parentSpanId")
        )
        observes = [s for s in spans if s["name"] == "observe"]
        self.assertEqual(len(observes), 2)
        for span in observes:
            self.assertEqual(span["traceId"], attempt["traceId"])
            self.assertEqual(span["parentSpanId"], attempt["spanId"])
            attrs = {a["key"]: a["value"] for a in span["attributes"]}
            self.assertEqual(attrs["pace_agent.run"], {"intValue": "1"})
            self.assertEqual(attrs["pace.node.name"], {"stringValue": "observe"})
            self.assertNotIn("gen_ai.tool.name", attrs)


def _realistic_page(n_elements=120):
    """A realistic page: recurring nav/menu (so dedup has exact-duplicate lines to drop) +
    n interactive elements with visible text + filler paragraphs -- enough nodes that the
    accessibility tree does real work."""
    nav = "".join(f"<a href='#'>{x}</a>" for x in _NAV)
    header = f"<header><nav>{nav}</nav></header>" * 3
    rows = "".join(
        f"<div class='row'><span>Laptop model {i} - 16GB RAM, ${1000 + i}.{i % 100:02d}</span>"
        f"<a href='/item/{i}'>view item {i}</a>"
        f"<button data-id='{i}'>add {i} to cart</button>"
        f"<input type='text' aria-label='qty {i}' value='1'></div>"
        for i in range(n_elements)
    )
    filler = "".join(
        f"<p>Product paragraph {i} with a fair amount of descriptive text about specs.</p>"
        for i in range(40)
    )
    return (
        "<html><body>"
        + header
        + "<h1>Laptop search results</h1><div class='list'>"
        + rows
        + "</div>"
        + filler
        + "<footer><nav>"
        + nav
        + "</nav></footer></body></html>"
    )


def _norm(text):
    return " ".join(text.split())


_BROWSER_OK = None


def _require_browser():
    global _BROWSER_OK
    if _BROWSER_OK is None:
        try:
            SeleniumBrowser().quit()
            _BROWSER_OK = True
        except BrowserUnavailable:
            _BROWSER_OK = False
    if not _BROWSER_OK:
        raise unittest.SkipTest("no working browser")


def _live_endpoint():
    return os.environ.get("PACE_AGENT_LIVE_LLM_ENDPOINT", "http://localhost:8000")


def _endpoint_reachable(endpoint):
    """Protocol-agnostic host reachability: a TCP connect to the endpoint host:port. Avoids
    guessing the models route (vLLM `/v1/models` vs the gateway `/models`) or needing auth.
    """
    u = urllib.parse.urlparse(endpoint)
    host = u.hostname
    port = u.port or (443 if u.scheme == "https" else 80)
    if not host:
        return False
    try:
        with socket.create_connection((host, port), timeout=4):
            return True
    except OSError:
        return False


def _require_live_llm():
    """Opt-in gate for the live-LLM E2E: needs PACE_AGENT_LIVE_LLM=1 AND a reachable endpoint.
    Returns the endpoint base URL."""
    if not os.environ.get("PACE_AGENT_LIVE_LLM"):
        raise unittest.SkipTest("live-LLM E2E is opt-in; set PACE_AGENT_LIVE_LLM=1")
    endpoint = _live_endpoint()
    if not _endpoint_reachable(endpoint):
        raise unittest.SkipTest(f"no LLM endpoint reachable at {endpoint}")
    return endpoint


def _live_headers(api_key):
    """Optional gateway-auth header carrying the key, named by PACE_AGENT_LIVE_LLM_SUB_HEADER
    (e.g. AMD's `Ocp-Apim-Subscription-Key`), plus a `user` tag some gateways require.
    """
    name = os.environ.get("PACE_AGENT_LIVE_LLM_SUB_HEADER")
    if not name or not api_key or api_key == "none":
        return None
    try:
        who = getpass.getuser()
    except Exception:
        who = os.environ.get("USER", "pace_agent")
    return {name: api_key, "user": who}


def _served_model(endpoint, headers=None):
    """The model id to drive: PACE_AGENT_LIVE_LLM_MODEL if set, else the first id the endpoint
    advertises (tries `/v1/models` then `/models` so it works for vLLM and the gateway).
    """
    m = os.environ.get("PACE_AGENT_LIVE_LLM_MODEL")
    if m:
        return m
    base = endpoint.rstrip("/")
    for url in (base + "/v1/models", base + "/models"):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=5) as r:
                data = json.load(r)
            ids = [row.get("id") for row in data.get("data", []) if row.get("id")]
            if ids:
                return ids[0]
        except Exception:
            continue
    return None


class _BrowserPageTest(unittest.TestCase):
    """Shared temp-page helper: write `html` to a temp file and return its file:// URL."""

    def _page(self, html, name="page.html"):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, name)
        with open(path, "w") as f:
            f.write(html)
        return f"file://{path}"


class TestParseActionBlankType(unittest.TestCase):
    """A `Type [n];` with no text used to crash the parser (IndexError on an empty line list),
    failing the whole task at step 0. It is now reported as unparsed, so the step warns.
    """

    def test_blank_type_text_is_unparsed_not_a_crash(self):
        from pace_agent.benchmarks.webvoyager.adapter import _parse_action

        for text in ("Action: Type [5]; \n", "Action: Type [5];   ", "Type 5;\n\n  \n"):
            self.assertEqual(_parse_action(text), ("stop", None), repr(text))

    def test_typed_text_still_parses(self):
        from pace_agent.benchmarks.webvoyager.adapter import _parse_action

        self.assertEqual(
            _parse_action("Action: Type [5]; hello"), ("type", ("5", "hello"))
        )
        self.assertEqual(_parse_action("Action: Type [5]; [ ]"), ("type", ("5", " ")))


class TestParseActionFormats(unittest.TestCase):
    """The parser accepts every action format the system prompt specifies. A scroll written as
    the prompt asks, ``Scroll [WINDOW]; [down]``, used to be rejected as unparsed."""

    def test_prompt_formats_parse(self):
        from pace_agent.benchmarks.webvoyager.adapter import _parse_action

        cases = {
            "Action: Click [2337]": ("click", "2337"),
            "Action: Type [5]; [Emily Midkiff]": ("type", ("5", "Emily Midkiff")),
            "Action: Scroll [WINDOW]; [down]": ("scroll", ("WINDOW", "down")),
            "Action: Scroll [WINDOW]; [up]": ("scroll", ("WINDOW", "up")),
            "Action: Scroll [1]; [down]": ("scroll", ("1", "down")),
            "Action: Scroll [WINDOW]; down": ("scroll", ("WINDOW", "down")),
            "Action: Scroll [50]; down": ("scroll", ("50", "down")),
            "Action: Scroll 1 up": ("scroll", ("1", "up")),
            "Action: Wait": ("wait", None),
            "Action: GoBack": ("goback", None),
            "Action: Google": ("google", None),
            "Action: ANSWER; [fluffy]": ("answer", "[fluffy]"),
        }
        for text, expected in cases.items():
            self.assertEqual(_parse_action(text), expected, text)

    def test_the_thought_before_the_action_does_not_leak_in(self):
        from pace_agent.benchmarks.webvoyager.adapter import _parse_action

        text = (
            "Thought: Let me scroll down to see the abstract.\n\n"
            "Action: Scroll [WINDOW]; [down]"
        )
        self.assertEqual(_parse_action(text), ("scroll", ("WINDOW", "down")))


class TestWebvoyagerAgent(_BrowserPageTest):
    def test_headless_flag_is_configurable_without_dropping_anti_bot_flags(self):
        visible = _browser_flags(False)
        headless = _browser_flags(True)
        self.assertNotIn("--headless=new", visible)
        self.assertIn("--headless=new", headless)
        for flags in (visible, headless):
            self.assertIn("--disable-blink-features=AutomationControlled", flags)
            self.assertTrue(any(flag.startswith("--user-agent=") for flag in flags))

    def test_vision_is_config_driven(self):
        # vision is an explicit backend capability flag (default off), not model-name guessing
        from pace_agent.llm.client import LLMClient

        self.assertIs(
            LLMClient.from_config({"model": "openai/gpt-oss-20b"}).vision, False
        )
        c = LLMClient.from_config({"model": "Claude-Sonnet-4.5", "vision": True})
        self.assertIs(c.vision, True)
        # default image format is OpenAI image_url
        self.assertEqual(c.image_content("QUJD")["type"], "image_url")
        # anthropic image block only when image_format="anthropic"
        a = LLMClient.from_config(
            {"model": "Claude-Sonnet-5", "vision": True, "image_format": "anthropic"}
        )
        blk = a.image_content("QUJD")
        self.assertEqual(blk["type"], "image")
        self.assertEqual(blk["source"]["data"], "QUJD")

    def test_replay_observe_html_snapshots(self):
        _require_browser()
        from pace_agent.replay.browser_snapshot import replay_observe

        html = (
            "<html><body>"
            + "".join(f"<a href='#'>l{i}</a><button>b{i}</button>" for i in range(60))
            + "</body></html>"
        )
        r = replay_observe([html, html], reps=2)
        self.assertEqual(r["n_snapshots"], 2)
        self.assertGreaterEqual(r["observe_naive_ms"]["n"], 2)
        self.assertGreaterEqual(r["observe_pace_ms"]["n"], 2)
        self.assertTrue(r["observe_speedup"] and r["observe_speedup"] > 1)

    def test_webvoyager_live_stub(self):
        _require_browser()
        from pace_agent.benchmarks.webvoyager import adapter as webvoyager

        page = self._page(
            "<html><body><h1>Example Domain</h1></body></html>", "example.html"
        )
        r = webvoyager.WebVoyagerAdapter().run(
            StubLLM(["ANSWER: Example Domain"]),
            {"query": "heading?", "start_url": page, "max_iter": 4},
        )
        self.assertTrue(r["reached_answer"])
        self.assertEqual(r["iterations"], 1)
        self.assertEqual(r["llm_calls"], 1)
        self.assertEqual(r["answer"], "Example Domain")
        self.assertEqual(r["modality"], "text")
        self.assertIn("median", r["per_node"]["observe"])

    def test_browser_actions_are_traced_tool_calls(self):
        _require_browser()
        try:
            import duckdb
        except ImportError:
            self.skipTest("duckdb is not installed")
        from pace_agent.tracing.session import tracing_run
        from pace_agent.benchmarks.webvoyager import adapter as webvoyager

        page = self._page(
            "<html><body><h1>Example Domain</h1></body></html>", "example.html"
        )
        out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, out)

        class Cfg:
            otel = {"duckdb": True}

        llm = StubLLM(
            ["Thought: look.\nAction: Scroll [WINDOW]; down", "ANSWER: Example Domain"]
        )
        with tracing_run(Cfg(), out):
            r = webvoyager.WebVoyagerAdapter().run(
                llm, {"query": "heading?", "start_url": page, "max_iter": 4}
            )
        self.assertTrue(r["reached_answer"])
        con = duckdb.connect(os.path.join(out, "otel_traces.duckdb"), read_only=True)
        calls = con.execute(
            "SELECT tool_name, tool_type FROM tool_calls WHERE tool_type = 'function'"
        ).fetchall()
        args = json.loads(
            json.loads(
                con.execute(
                    "SELECT payload_json FROM observations WHERE event_name = 'scroll'"
                ).fetchone()[0]
            )["arguments"]
        )
        con.close()
        # the model's ANSWER is its last model turn, not a browser action
        self.assertEqual(calls, [("scroll", "function")])
        self.assertEqual(args, {"arg": ["WINDOW", "down"], "url": page})

    def test_browser_click_and_read(self):
        _require_browser()
        br = SeleniumBrowser()
        try:
            page = self._page(
                "<html><body><button>Go</button><a href='#'>Link</a></body></html>",
                "clicktest.html",
            )
            br.navigate(page)
            self.assertGreaterEqual(len(br.observe("naive")), 1)
            self.assertIs(br.click(0), True)
            self.assertIn("Go", br.read_text())
        finally:
            br.quit()

    def test_observe_vision_screenshot(self):
        _require_browser()
        br = SeleniumBrowser()
        try:
            page = self._page(
                "<html><body><button>Go</button><a href='#'>L</a></body></html>",
                "vis.html",
            )
            br.navigate(page)
            v = br.observe_vision()
            self.assertTrue(v["elements"])
            self.assertIsInstance(v["screenshot_b64"], str)
            self.assertGreater(len(v["screenshot_b64"]), 100)
        finally:
            br.quit()


class TestWebvoyagerActOpsAB(_BrowserPageTest):
    """The PACE Agent `optimized` tiers (html_parse / dedup / json round-trip) agree with the
    naive reference on real browser output. Parity only -- timing lives in the bench
    harness, not the test suite."""

    def test_act_tool_ops_parity_on_real_browser_output(self):
        _require_browser()
        url = self._page(_realistic_page(120))
        br = SeleniumBrowser(headless=True)
        try:
            br.navigate(url)
            br.await_ready()
            tree, _info = br.observe_ax("naive")
            html = br.driver.page_source
        finally:
            br.quit()

        self.assertTrue(tree, "empty accessibility tree")
        lines = tree.splitlines()
        step = {"step": 1, "action": "scroll", "n": len(lines), "obs": lines[:50]}

        hp = get_tool("html_parse")
        dd = get_tool("dedup")
        js = get_tool("json_serialize")
        jd = get_tool("json_deserialize")

        # dedup: exact, order-preserving parity on the real accessibility-tree lines
        self.assertEqual(dd.dispatch("naive", lines), dd.dispatch("optimized", lines))

        # json round-trip: both tiers preserve the real step record; optimized == naive
        self.assertEqual(jd.dispatch("optimized", js.dispatch("optimized", step)), step)
        self.assertEqual(jd.dispatch("naive", js.dispatch("naive", step)), step)

        # html_parse: whitespace-normalized text parity on the real rendered HTML
        self.assertEqual(
            _norm(hp.dispatch("naive", html)), _norm(hp.dispatch("optimized", html))
        )


class TestWebvoyagerOpsE2E(_BrowserPageTest):
    """The real WebVoyager agent drives the ops itself: record the tool calls it makes over
    a frozen page, then assert it drove every wired op AND that optimized == naive on those
    real recorded inputs (a genuine end-to-end parity check, not a synthetic fixture).
    """

    def test_agent_drives_ops_and_optimized_matches_naive(self):
        _require_browser()
        from pace_agent.profile.profiler import import_agent

        agent = import_agent(_WEBVOYAGER)
        url = self._page(_realistic_page())
        # answer on the first step -> one observe + one act, exercising every wired op once
        stub = StubLLM(["Thought: found it.\nAction: ANSWER; Laptop search results"])
        traj = Recorder().record(
            agent,
            stub,
            _WEBVOYAGER,
            task={
                "query": "What is the page heading?",
                "start_url": url,
                "max_iter": 2,
                "capture_snapshots": True,
            },
            ctx=CaptureContext(),
        )

        recorded = {o.op for o in traj.tools}
        self.assertLessEqual(
            WIRED_OPS,
            recorded,
            f"agent did not drive all wired ops; recorded={sorted(recorded)}",
        )

        # parity of optimized vs naive on the REAL browser-derived inputs the agent produced
        for call in traj.tools:
            if call.op in WIRED_OPS:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ok = get_tool(call.op).parity(
                        call.args, call.kw, reference="naive", candidate="optimized"
                    )
                self.assertTrue(ok, f"{call.op}: optimized != naive on real input")


class TestWebvoyagerBrowserE2EReplay(_BrowserPageTest):
    """`optimize --replay` on a recorded browser run replays the whole agent offline over its
    recorded page snapshots, the naive path with the naive observe and the optimized path with
    the pace observe, and measures both end-to-end times instead of projecting them."""

    _REPLIES = [
        "Thought: look further.\nAction: Scroll [WINDOW]; [down]",
        "Thought: found it.\nAction: ANSWER; Laptop search results",
    ]

    def setUp(self):
        _require_browser()
        from unittest import mock

        patcher = mock.patch("pace_agent.replay.browser_snapshot.SETTLE_S", 0.1)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _recorded_run(self, replies=None):
        from pace_agent.profile.profiler import import_agent
        from pace_agent.rundir import RunDir

        traj = Recorder().record(
            import_agent(_WEBVOYAGER),
            StubLLM(replies or self._REPLIES),
            _WEBVOYAGER,
            task={
                "query": "What is the page heading?",
                "start_url": self._page(_realistic_page(60)),
                "max_iter": 4,
                "capture_snapshots": True,
            },
            ctx=CaptureContext(),
        )
        traj.meta["replay_mode"] = "browser-snapshot"
        traj.meta["snapshots"] = traj.meta["result"]["snapshots"]
        # pages live on the one snapshots key, not on the step records
        self.assertFalse(any("html" in s for s in traj.meta["result"]["per_step"]))
        self.assertEqual(len(traj.meta["snapshots"]), 2)
        run_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, run_dir)
        traj.save(run_dir)
        RunDir(run_dir).write_result({"cmd": "profile"})
        return run_dir, traj

    def test_both_paths_are_replayed_and_measured_end_to_end(self):
        from pace_agent.optimize import optimize

        run_dir, _ = self._recorded_run()
        r = optimize(run_dir, num_runs=1, replay="both")
        self.assertEqual(r["replay_mode"], "browser-e2e")
        self.assertTrue(r["valid"], r.get("invalid_reason"))
        self.assertEqual(
            r["e2e_source"], {"reference": "measured", "candidate": "measured"}
        )
        self.assertEqual(r["replay_contract"]["paths"], ["naive", "optimized"])
        self.assertEqual(r["n_snapshots"], 2)
        self.assertEqual([p["step"] for p in r["per_step"]], [1, 2])
        self.assertGreater(r["e2e"]["reference"]["median"], 0)
        self.assertGreater(r["e2e"]["candidate"]["median"], 0)
        self.assertIn("e2e_projected_candidate", r)
        self.assertIn("not_replayed_s", r["live_equivalent"])
        with open(os.path.join(run_dir, "report.md")) as f:
            self.assertIn("end-to-end browser replay", f.read())

    def test_each_path_observes_with_its_own_implementation(self):
        from unittest import mock

        from pace_agent.optimize import optimize

        run_dir, _ = self._recorded_run()
        real = SeleniumBrowser.observe_ax
        seen = []

        def spy(br, impl="naive"):
            seen.append(impl)
            return real(br, impl)

        fixed = {"naive_ms": 10.0, "pace_ms": 1.0, "parity": True}
        with (
            mock.patch.object(SeleniumBrowser, "observe_ax", spy),
            mock.patch("pace_agent.replay.browser_replay._isolate", return_value=fixed),
        ):
            for path, impl, source in (
                ("naive", "naive", {"reference": "measured", "candidate": "projected"}),
                (
                    "optimized",
                    "pace",
                    {"reference": "projected", "candidate": "measured"},
                ),
            ):
                seen.clear()
                r = optimize(run_dir, num_runs=1, replay=path)
                self.assertEqual(seen, [impl, impl], path)
                self.assertEqual(r["e2e_source"], source, path)

    def test_a_missing_page_snapshot_is_a_divergence_not_a_speedup(self):
        from pace_agent.optimize import optimize
        from pace_agent.replay import Trajectory

        run_dir, traj = self._recorded_run()
        traj.meta["snapshots"] = traj.meta["snapshots"][:1]
        traj.save(run_dir)
        self.assertEqual(len(Trajectory.load(run_dir).meta["snapshots"]), 1)
        r = optimize(run_dir, num_runs=1, replay="optimized")
        self.assertFalse(r["valid"])
        self.assertIsNone(r["e2e_speedup"])
        self.assertNotIn("e2e", r)
        self.assertIn("1 page snapshot", r["replay_contract"]["divergence"])

    def test_covered_ops_are_timed_and_parity_checked(self):
        from pace_agent.optimize import optimize

        run_dir, _ = self._recorded_run()
        r = optimize(run_dir, num_runs=1, replay="both")
        self.assertTrue(r["valid"], r.get("invalid_reason"))
        self.assertTrue(r["op_parity_all"])
        self.assertTrue(r["ops"])
        for name, o in r["ops"].items():
            self.assertTrue(o["parity"], name)
            self.assertGreaterEqual(o["calls"], 1, name)
        # the projection counts the covered ops as well as the observe
        self.assertAlmostEqual(
            r["e2e"]["recoverable_s"],
            r["e2e"]["recoverable_observe_s"] + r["e2e"]["recoverable_ops_s"],
        )

    def test_a_candidate_op_that_changes_output_invalidates_the_run(self):
        from unittest import mock

        from pace_agent.optimize import optimize

        run_dir, _ = self._recorded_run()
        with contextlib.ExitStack() as stack:
            for name in WIRED_OPS:
                stack.enter_context(
                    mock.patch.object(get_tool(name), "parity", return_value=False)
                )
            r = optimize(run_dir, num_runs=1, replay="both")
        self.assertFalse(r["valid"])
        self.assertFalse(r["op_parity_all"])
        self.assertIn("op ", r["invalid_reason"])
        # no speedup is claimed for output that differs
        self.assertIsNone(r["e2e_speedup"])
        self.assertIsNone(r["e2e"]["speedup"])
        self.assertIsNone(r["e2e"]["pct_faster"])
        self.assertIsNone(r["live_equivalent"]["pct_faster"])
        with open(os.path.join(run_dir, "report.md")) as f:
            self.assertIn("INVALID", f.read())

    def test_a_wait_action_is_not_slept_in_the_replay(self):
        from unittest import mock

        from pace_agent.optimize import optimize

        replies = [
            "Thought: let it load.\nAction: Wait",
            "Thought: found it.\nAction: ANSWER; Laptop search results",
        ]
        with mock.patch.object(SeleniumBrowser, "wait") as live_wait:
            run_dir, _ = self._recorded_run(replies)
            self.assertTrue(live_wait.called)  # the live run waited
            live_wait.reset_mock()
            r = optimize(run_dir, num_runs=1, replay="both")
        self.assertTrue(r["valid"], r.get("invalid_reason"))
        live_wait.assert_not_called()

    def test_without_replay_only_the_observe_ab_runs(self):
        from pace_agent.optimize import optimize

        run_dir, _ = self._recorded_run()
        r = optimize(run_dir, num_runs=1)
        self.assertEqual(r["replay_mode"], "browser-snapshot")


class TestWebvoyagerLiveLLME2E(_BrowserPageTest):
    """Opt-in, genuine end-to-end run: a REAL LLM (real API calls) drives the real
    WebVoyager agent over a real headless browser to complete a task, while the non-LLM
    PACE Agent tool ops run on the real browser output -- and optimized == naive is asserted on
    those live-driven inputs. Prints a human-readable readout (model/backend, answer, flow,
    token metrics, ops + per-op parity). Triple-gated (PACE_AGENT_LIVE_LLM=1 + a reachable
    endpoint + a working browser); skipped by default so CI never depends on a live model.

    Config via env (all optional except the gate):
      PACE_AGENT_LIVE_LLM=1            opt in
      PACE_AGENT_LIVE_LLM_ENDPOINT    default http://localhost:8000
      PACE_AGENT_LIVE_LLM_MODEL       else auto-discovered from /v1/models or /models
      PACE_AGENT_LIVE_LLM_API_KEY     default "none" (local vLLM); the key for a gateway
      PACE_AGENT_LIVE_LLM_SUB_HEADER  gateway auth header carrying the key (e.g.
                                 Ocp-Apim-Subscription-Key)
      PACE_AGENT_LIVE_LLM_FORMAT      "openai" (default) or "anthropic" (native Messages API)

    The API key is read ONLY from the environment (PACE_AGENT_LIVE_LLM_API_KEY) — it is never
    hard-coded here or committed. Each person supplies their own key via `export`.
    """

    def test_real_llm_drives_agent_and_completes_task(self):
        _require_browser()
        endpoint = _require_live_llm()
        from pace_agent.llm.client import LLMClient
        from pace_agent.profile.profiler import import_agent

        api_key = os.environ.get("PACE_AGENT_LIVE_LLM_API_KEY", "none")
        headers = _live_headers(api_key)
        model = _served_model(endpoint, headers)
        self.assertTrue(
            model, "no model id (set PACE_AGENT_LIVE_LLM_MODEL or expose /models)"
        )

        client = LLMClient(
            endpoint=endpoint,
            model=model,
            api_key=api_key,
            temperature=0.0,
            seed=0,
            max_tokens=1024,
            headers=headers,
        )
        # "anthropic" routes to the native Messages API (also auto-detected for claude* ids).
        client.image_format = os.environ.get("PACE_AGENT_LIVE_LLM_FORMAT", "openai")

        heading = "Laptop search results"
        url = self._page(_realistic_page(20))
        agent = import_agent(_WEBVOYAGER)
        traj = Recorder().record(
            agent,
            client,
            _WEBVOYAGER,
            task={
                "query": "What is the main page heading? It is the large H1 text at the top.",
                "start_url": url,
                "max_iter": 4,
                "capture_snapshots": True,
            },
            ctx=CaptureContext(),
        )
        result = traj.meta["result"]
        recorded = {c.op for c in traj.tools}

        # opt-in test: print the run's evidence, which a green pass would otherwise hide.
        backend = client._api.kind if client._api else "?"
        print("\nMODEL      :", model, "| backend:", backend)
        print("ANSWER     :", result["answer"])
        print(
            "FLOW       : reached_answer=%s iterations=%s llm_calls=%s"
            % (result["reached_answer"], result["iterations"], result["llm_calls"])
        )
        print("METRICS    :", client.metrics())
        print("OPS DRIVEN :", sorted(recorded))
        print("WIRED OK   :", WIRED_OPS <= recorded, "(need:", sorted(WIRED_OPS), ")")

        self.assertGreaterEqual(len(client.calls), 1, "no live LLM calls were made")
        self.assertTrue(
            traj.llm_tape and any(s and s.strip() for s in traj.llm_tape),
            "empty LLM tape",
        )
        self.assertLessEqual(
            WIRED_OPS,
            recorded,
            f"agent did not drive all wired ops; recorded={sorted(recorded)}",
        )

        # the heading in the answer proves the model actually read the page, not just replied.
        self.assertTrue(result["reached_answer"], f"agent never answered: {result}")
        self.assertIn(heading.lower(), str(result["answer"]).lower())

        # optimized == naive on the REAL, live-driven inputs: a live analogue of
        # TestWebvoyagerOpsE2E's parity check (which drives a deterministic stub LLM).
        for call in traj.tools:
            if call.op in WIRED_OPS:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ok = get_tool(call.op).parity(
                        call.args, call.kw, reference="naive", candidate="optimized"
                    )
                print(f"  parity {call.op:16s}: optimized == naive -> {ok}")
                self.assertTrue(
                    ok, f"{call.op}: optimized != naive on live-driven input"
                )


if __name__ == "__main__":
    unittest.main()
