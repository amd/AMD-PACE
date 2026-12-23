# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import json
import os

from pace_agent.rundir import RunDir
from pace_agent.sandbox import describe


def _ms(x):
    return f"{x * 1e3:.2f} ms" if isinstance(x, (int, float)) else "-"


def _c(d, key, prec=2):
    """A numeric table cell, or '-' when the value is absent (e.g. tail percentiles under a
    small sample) — so small-sample fields don't render as a misleading 0.00."""
    v = d.get(key)
    return f"{v:.{prec}f}" if isinstance(v, (int, float)) else "-"


def _text(value, width, dash="-"):
    """A cell holding text PACE Agent did not write — a query, a model answer, a gold answer. A pipe
    would split the row and a newline would tear it in half, so both are neutralized."""
    if value is None:
        return dash
    text = str(value)[:width]
    for ch in ("\r\n", "\r", "\n"):
        text = text.replace(ch, " ")
    return text.replace("|", "\\|").strip() or dash


def _render_multi(L, res, opt=None):
    """One aggregate report for a multi-task profile run: workload totals, the optimize E2E
    projection + breakdown (when present), and a compact per-query table."""
    agg = res.get("aggregate") or {}
    L += [
        "",
        "## Workload aggregate",
        "",
        f"- queries: {agg.get('n_queries')}  ·  total E2E: {agg.get('e2e_median_total_s', 0):.0f} s",
        f"- llm calls: {agg.get('total_llm_calls')}  ·  nodes traversed: {agg.get('total_nodes_traversed')}",
        f"- context tokens: {agg.get('total_context_tokens')} "
        f"(cached {agg.get('total_cached_tokens')})  ·  output: {agg.get('total_output_tokens')}",
        f"- non-model CPU: {agg.get('total_non_model_cpu_s', 0):.0f} s",
    ]
    if agg.get("answered") is not None:
        L.append(
            f"- answered: {agg['answered']}/{agg.get('n_queries')}  ·  "
            f"errors: {agg.get('n_errors', 0)}"
        )
    sc = agg.get("scoring")
    if sc:
        L.append(
            f"- auto-match: strict {agg.get('auto_match_strict')}/{agg.get('n_scored')}  ·  "
            f"loose {agg.get('auto_match_loose')}/{agg.get('n_scored')} of the graded tasks"
            + (
                f"  ·  {agg['n_unscored']} task(s) carry no expected answer"
                if agg.get("n_unscored")
                else ""
            )
        )
        if not agg.get("pass_k"):
            L.append(
                "- both are normalized string/number heuristics, not a benchmark's official metric: "
                "strict is a floor (a right answer in a sentence fails it), loose is a ceiling "
                "(containment over-credits). Read the answers before quoting accuracy."
            )
    hats = agg.get("pass_k")
    if hats:
        shown = ", ".join(
            f"pass^{k}={float(hats[k]):.3f}" for k in sorted(hats, key=lambda s: int(s))
        )
        L.append(
            f"- pass^k: {shown} (chance that k independent trials of a task all succeed; "
            "success is the strict reward, averaged over tasks)"
        )
    if agg.get("observe_speedup_median"):
        L.append(
            f"- in-run observe A/B: {agg['observe_speedup_median']:.1f}x median "
            "(projection onto E2E comes from `pace-agent replay`)"
        )
    ch = agg.get("characterization")
    if ch:
        L += [
            "",
            "### Path characterization",
            "",
            f"- {ch['n_tasks']} task(s) characterized over {ch['live_runs_total']} "
            f"live run(s) · median modal share {ch['modal_share_median']:.0%} · "
            f"median normalized entropy {ch['normalized_entropy_median']:.2f}",
        ]
        # omitted rather than empty, so an older run dir renders short, not broken
        for label, key in (
            ("verdict", "verdict"),
            ("path", "stability"),
            ("work", "work_stability"),
        ):
            if ch.get(key):
                L.append(
                    f"- {label}: " + ", ".join(f"{k} {v}" for k, v in ch[key].items())
                )
        L.append(
            f"- **{ch['n_recorded_outliers']} task(s) recorded a trajectory that is "
            "still an outlier in its own sample** — their measurements describe an "
            "atypical run"
            if ch["n_recorded_outliers"]
            else "- no task recorded an outlying trajectory"
        )
    oa = (opt or {}).get("aggregate") or {}
    oe = oa.get("e2e") or {}
    if oe and opt.get("mode") == "baseline":
        L += [
            "",
            f"## {_BASELINE_TITLE}",
            "",
            f"- replayed E2E: {oe.get('reference_total_s', 0):.3f}s over "
            f"{oa.get('n_scored')}/{oa.get('n_tasks')} task(s), "
            f"{oa.get('n_failed', 0)} failed"
            + (
                f", {oa['n_no_browser']} with nothing to replay"
                if oa.get("n_no_browser")
                else ""
            ),
        ]
        if not oa.get("valid", True):
            L.append(f"- **INVALID: {oa.get('invalid_reason')}**")
    elif oe and opt.get("mode") == "browser-e2e":
        live, src = oa.get("live_equivalent") or {}, oa.get("e2e_source") or {}
        L += [
            "",
            "## Optimize — end-to-end browser replay (naive observe vs pace observe)",
            "",
            f"- replayed E2E: naive {oe.get('reference_total_s', 0):.1f}s "
            f"({src.get('reference')}) -> pace {oe.get('candidate_total_s', 0):.1f}s "
            f"({src.get('candidate')})",
            (
                f"- **E2E speedup: {oe['speedup']}x ({oe.get('pct_faster')}% faster), "
                f"per-task median {oe.get('speedup_median')}x**"
                if oe.get("speedup") is not None and oa.get("valid", True)
                else "- **E2E speedup: not claimed** (the run is not valid)"
            ),
            f"- live-equivalent E2E: {live.get('reference_total_s', 0):.0f}s -> "
            f"{live.get('candidate_total_s', 0):.0f}s"
            + (
                f" ({live['pct_faster']}% faster)"
                if live.get("pct_faster") is not None
                else ""
            ),
            f"- {oa.get('n_scored')}/{oa.get('n_tasks')} valid tasks, "
            f"{oa.get('n_parity_fail', 0)} parity-fail, {oa.get('n_failed', 0)} "
            f"diverged/error"
            + (
                f", {oa['n_no_browser']} without browser (nothing to replay)"
                if oa.get("n_no_browser")
                else ""
            )
            + f" / {oa.get('total_snapshots')} pages",
        ]
        if not oa.get("valid", True):
            L.append(
                f"- **INVALID: {oa.get('invalid_reason')}** — speedup not claimed for the run."
            )
    elif oe:
        L += [
            "",
            "## Optimize — observe A/B + end-to-end projection",
            "",
            f"- observe: naive {oa.get('observe_naive_ms_median', 0):.1f} -> "
            f"pace {oa.get('observe_pace_ms_median', 0):.1f} ms/observe "
            f"({oa.get('observe_speedup_median')}x median, "
            f"{oa.get('n_scored', oa.get('n_tasks'))}/{oa.get('n_tasks')} valid tasks, "
            f"{oa.get('n_parity_fail', 0)} parity-fail, {oa.get('n_failed', 0)} error"
            + (
                f", {oa['n_no_browser']} without browser (nothing to optimize)"
                if oa.get("n_no_browser")
                else ""
            )
            + f" / {oa.get('total_snapshots')} snapshots)",
            f"- **E2E: {oe.get('reference_total_s', 0):.0f}s -> "
            f"{oe.get('candidate_total_s', 0):.0f}s "
            f"({oe.get('speedup')}x, {oe.get('pct_faster')}% faster)**",
        ]
        if not oa.get("valid", True):
            L.append(
                f"- **INVALID: {oa.get('invalid_reason')}** — speedup not claimed for the run."
            )
        L += ["", "| component | seconds |", "|---|---|"]
        for k, v in (oe.get("breakdown_total_s") or {}).items():
            L.append(f"| {k} | {v} |")
    graded = bool(sc)
    L += [
        "",
        "## Per-query",
        "",
        "| query | answer |"
        + (" expected | strict | loose |" if graded else "")
        + " done | steps | E2E (s) | llm calls |",
        "|---|---|" + ("---|---|---|" if graded else "") + "---|---|---|---|",
    ]
    for q in res.get("per_query") or []:
        row = f"| {_text(q.get('query'), 40)} | {_text(q.get('answer'), 30)} "
        if graded:
            row += (
                f"| {_text(q.get('gold'), 30)} | {q.get('match_strict')} "
                f"| {q.get('match_loose')} "
            )
        L.append(
            row + f"| {q.get('completed')} | {q.get('steps')} "
            f"| {q.get('e2e_median', 0):.1f} | {q.get('llm_calls')} |"
        )
    failed = [q for q in res.get("per_query") or [] if q.get("error")]
    if failed:
        L += ["", "## Failures", ""]
        L += [
            f"- `{_text(q.get('query'), 60)}`: {_text(q['error'], 200)}" for q in failed
        ]


# The headline; each line must survive being quoted on its own.
_VERDICT_NOTE = {
    "representative": "the live runs agreed on both what they did and what it cost, so "
    "the recorded trajectory stands for the model-task pair",
    "wide": "the recorded run is the most central one available, but the sample around it "
    "is broad — treat its absolute numbers as one point in a wide range",
    "no-majority": "the live runs never converged on a path, so no single recording is "
    "typical; the measurements below describe one of several behaviours",
    "unrepresentative": "**the recorded run is itself an outlier in its own sample** — "
    "the measurements below describe an atypical run",
    "unsampled": "characterization did not run (a single live run), so representativeness is "
    "asserted rather than measured",
}


def _read_characterization(run_dir):
    """The full record, or None: a legacy or single-run profile has only the summary."""
    try:
        with open(os.path.join(run_dir, "characterization.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _render_characterization(L, res, run_dir):
    """What the replayed trajectory was chosen out of, above the measurements it qualifies."""
    c = res.get("characterization")
    if not c:
        return
    L += [
        "",
        "## Path characterization",
        "",
        f"- sampled {c.get('n_runs')} of {c.get('n_requested')} live run(s)"
        + (f", {c['n_failed']} failed" if c.get("n_failed") else "")
        + f" · {c.get('n_distinct_paths')} distinct path(s)",
    ]
    if c.get("verdict"):
        L.append(f"- **{c['verdict']}** — {_VERDICT_NOTE.get(c['verdict'], '')}")
    L += [
        f"- path: **{c.get('stability', '?')}**",
        f"- work: **{c.get('work_stability', '?')}**",
    ]
    if c.get("path_is_uninformative"):
        # without this, a reader reads "deterministic" as the strongest possible result
        L.append(
            "- every run took the same path, so the path axis does not discriminate "
            "between these runs (an agent with a fixed pipeline can do nothing else). "
            "The case for representativeness rests on the work axis above."
        )
    L += [
        f"- modal share: {c.get('modal_share', 0):.0%} · normalized entropy: "
        f"{c.get('normalized_entropy', 0):.2f} (0 = every run agreed, 1 = all differed)",
        f"- recorded run {c.get('selected_run')} by `{c.get('applied')}`: "
        f"{c.get('reason', '-')}",
        f"- typicality of the recorded run: {c.get('typicality_max_abs_z')} "
        f"max |modified z| across features (a run is flagged as an outlier beyond 3.5)",
    ]
    if c.get("outlier_runs"):
        recorded = (
            "**the recorded run is one of them**"
            if c.get("selected_is_outlier")
            else "none of them was recorded"
        )
        L.append(f"- outlier run(s) in the sample: {c['outlier_runs']} — {recorded}")
    L.append(
        f"- paths derived from `{c.get('path_source')}` at `{c.get('granularity')}` "
        f"granularity · {c.get('characterize_s', 0):.0f}s of live runs"
    )

    dist = (_read_characterization(run_dir) or {}).get("distribution") or {}
    if dist.get("clusters"):
        L += ["", "| path | runs | share | steps | recorded |", "|---|---|---|---|---|"]
        for cl in dist["clusters"]:
            mark = "yes" if cl.get("digest") == c.get("selected_path_digest") else ""
            L.append(
                f"| `{cl.get('digest')}` | {cl.get('count')} "
                f"| {cl.get('share', 0):.0%} | {cl.get('n_steps')} | {mark} |"
            )
    spread = dist.get("work_dispersion") or {}
    if spread:
        # for a fixed pipeline the cluster table above is one row; this is the finding
        L += ["", "| feature | median | min | max | spread / median |"]
        L.append("|---|---|---|---|---|")
        for name, f in sorted(spread.items()):
            L.append(
                f"| {name} | {f.get('median')} | {f.get('min')} | {f.get('max')} "
                f"| {f.get('rel_range')} |"
            )
    live = (dist.get("numeric") or {}).get("e2e_s") or {}
    if live.get("n"):
        L.append(
            f"\n- live E2E across the sample: median {live.get('median', 0):.1f}s "
            f"(min {live.get('min', 0):.1f}, max {live.get('max', 0):.1f}) — the "
            "variance characterization measured, before replay removed it"
        )


def _read_replays(run_dir):
    """Every model replay (``replay --scope llm[,tools]``, formerly ``trace-replay``) written
    into this run dir, oldest first."""
    import glob

    out = []
    for path in sorted(glob.glob(os.path.join(run_dir, "replay_*.json"))):
        try:
            with open(path) as f:
                out.append(json.load(f))
        except (OSError, ValueError):
            continue
    return [r for r in out if r.get("cmd") == "trace-replay"]


def _render_replays(L, run_dir):
    """The platforms this trace was re-timed on, side by side: one workload (the digest
    column must agree), different hardware and serving stacks."""
    reps = _read_replays(run_dir)
    if not reps:
        return

    def sec(x):
        return f"{x:.1f}" if isinstance(x, (int, float)) else "-"

    def num(x, fmt):
        return format(x, fmt) if isinstance(x, (int, float)) else "-"

    L += [
        "",
        "## Platform replays (`replay --scope llm`, `llm,tools` or `llm,tools,sandbox`)",
        "",
        "Each row re-sent the recorded model requests to that platform and re-timed the "
        "recorded CPU work on its host; the agent's path is the recording's on every row.",
        "",
        "| platform | model | host CPU | calls | model recorded (s) | model here (s) "
        "| TTFT p50 (s) | decode tok/s p50 | E2E here (s) | E2E, candidate CPU tier (s) "
        "| sandbox here (s) | model share | identical responses | workload |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    digests, invalid, substituted, unsubstituted = set(), [], False, []
    sandbox_notes = []
    for r in reps:
        agg, p = r.get("aggregate") or {}, r.get("platform") or {}
        same = agg.get("response_match") or {}
        digests.add(agg.get("workload_digest"))
        label = _text(p.get("label"), 30)
        observe = [
            ((t.get("e2e") or {}).get("basis") or {}).get("observe")
            for t in r.get("tasks") or []
        ]
        substituted = substituted or "this host" in observe
        if "capture host" in observe:
            unsubstituted.append(label)
        if agg.get("valid") is False:
            invalid.append((label, agg.get("invalid_reason")))
            label += " **(invalid)**"
        # a replay of the original tools alone has no candidate by design, not by failure
        candidate = (
            "off"
            if r.get("optimized_tools") is False
            else sec(agg.get("e2e_candidate_s"))
        )
        sandbox = r.get("sandbox")
        if sandbox:
            sandbox_notes.append(f"- {p.get('label')}: {describe(sandbox)}")
        L.append(
            f"| {label} | {_text(p.get('model'), 30)} "
            f"| {_text((p.get('env') or {}).get('cpu_model'), 32)} | {agg.get('llm_calls')} "
            f"| {sec(agg.get('llm_recorded_s'))} | {sec(agg.get('llm_platform_s'))} "
            f"| {num(agg.get('ttft_median_s'), '.3f')} "
            f"| {num(agg.get('decode_tok_s_median'), '.1f')} "
            f"| {sec(agg.get('e2e_reference_s'))} | {candidate} "
            f"| {_sandbox_cell(sandbox)} "
            f"| {num(agg.get('model_share'), '.0%')} "
            f"| {same.get('identical', '-')}/{same.get('n', '-')}"
            + (f" ({same['unavailable']} n/a)" if same.get("unavailable") else "")
            + f" | `{agg.get('workload_digest')}` |"
        )
    L.append(
        f"\n- all {len(reps)} replay(s) ran workload `{next(iter(digests))}`: the same "
        "requests, recorded responses and CPU work, so the rows differ only by platform"
        if len(digests) == 1
        else f"\n- **{len(digests)} different workload digests** — these rows did not "
        "replay the same trace and must not be compared"
    )
    for label, reason in invalid:
        L.append(
            f"- **{label}: invalid — {_text(reason, 300)}**; its model and end-to-end "
            "times are not reported"
        )
    if substituted:
        L.append(
            "- a browser row's E2E is the platform's model time + page observation timed on "
            "its host + the other browser work recorded on the capture host (page loads, "
            "typing, scrolling — an estimate: the capture's non-model time minus the capture "
            "host's page observation)"
        )
    for label in unsubstituted:
        L.append(
            f"- **{label}: page observation at the capture host's cost** — the trace has no "
            "capture-host observation baseline, so this row's E2E does not include its own "
            "host's observation cost"
        )
    L += sandbox_notes


def _sandbox_cell(sandbox):
    """A platform replay's sandbox time: run again on its host, or the recorded time kept."""
    if not sandbox:
        return "-"
    if not sandbox.get("rerun"):
        return "recorded"
    here = (sandbox.get("replayed_s") or {}).get("median")
    return f"{here:.1f}" if isinstance(here, (int, float)) else "-"


_BASELINE_TITLE = "Replay — original tools only (`--optimized-tools off`)"


def _render_baseline(L, opt):
    """A replay with the optimized tools off: the original tools' end to end, no comparison."""
    L += ["", f"## {_BASELINE_TITLE}", ""]
    tasks = opt.get("tasks")
    if tasks is not None:
        L += ["| task | replay | E2E naive (s) |", "|---|---|---|"]
        for t in tasks:
            name = t.get("task") or t.get("trajectory") or "-"
            ref = ((t.get("e2e") or {}).get("reference") or {}).get("median")
            if ref is None or t.get("error") or not t.get("valid", True):
                why = t.get("error") or t.get("invalid_reason") or "-"
                L.append(f"| {name} | {t.get('replay_mode', '-')} | {_text(why, 80)} |")
            else:
                L.append(f"| {name} | {t.get('replay_mode')} | {ref:.3f} |")
        return
    if not opt.get("valid", True):
        L.append(f"- **INVALID: {opt.get('invalid_reason')}**")
    ref = (opt.get("e2e") or {}).get("reference") or {}
    if isinstance(ref.get("median"), (int, float)):
        shown = (
            _ms(ref["median"])
            if opt.get("replay_mode") in ("deterministic", "otel-dump")
            else f"{ref['median']:.3f}s"
        )
        source = (opt.get("e2e_source") or {}).get("reference", "measured")
        L.append(
            f"- replayed E2E (naive): {shown} ({source}, {opt.get('replay_mode')}, "
            f"n={ref.get('n')})"
        )
    per_tool = opt.get("per_tool") or {}
    if per_tool:
        L += ["", "| op | naive |", "|---|---|"]
        for name, d in per_tool.items():
            L.append(f"| {name} | {_ms((d.get('reference') or {}).get('median'))} |")


def _headline(L, res, opt):
    """One-line verdict at the very top of the report. This is the line that gets quoted, so an
    invalid run says so here rather than only further down the page."""
    agg = (opt or {}).get("aggregate")
    verdict = agg if agg is not None else opt
    oe = (agg or {}).get("e2e") or (opt or {}).get("e2e")
    if verdict and not verdict.get("valid", True):
        L.append(
            f"- **verdict: INVALID — {verdict.get('invalid_reason', 'the run did not validate')}; "
            "no speedup is claimed**"
        )
    elif oe and oe.get("speedup") and (opt or {}).get("mode") == "browser-e2e":
        pf = oe.get("pct_faster")
        src = (agg or opt).get("e2e_source") or {}
        how = "measured" if set(src.values()) == {"measured"} else "partly projected"
        L.append(
            f"- **verdict: replayed E2E {oe['speedup']:.2f}x"
            + (f" ({pf}% faster)" if pf is not None else "")
            + f" ({how}, naive vs pace observe)**"
        )
    elif oe and oe.get("speedup") and (opt or {}).get("e2e_source"):
        # an op-replay (deterministic) result: say which side was measured
        src = opt["e2e_source"]
        how = "measured" if set(src.values()) == {"measured"} else "partly projected"
        L.append(
            f"- **verdict: replayed E2E {oe['speedup']:.2f}x ({how}: naive "
            f"{src.get('reference')}, {opt.get('candidate_impl', 'candidate')} "
            f"{src.get('candidate')})**"
        )
    elif oe and oe.get("speedup"):
        pf = oe.get("pct_faster")
        L.append(
            f"- **verdict: projected E2E {oe['speedup']}x"
            + (f" ({pf}% faster)" if pf is not None else "")
            + " (observe A/B)**"
        )
    elif isinstance(res.get("e2e"), dict) and res["e2e"].get("median"):
        L.append(
            f"- **verdict: measured E2E {_ms(res['e2e']['median'])} · "
            f"{res.get('steps')} steps · completed={res.get('completed')}**"
        )


def render(run_dir):
    from pace_agent.optimize import read_latest_optimize

    rd = RunDir(run_dir)
    # a bare trace dump optimized on its own has no profile result beside it
    opt = read_latest_optimize(run_dir)
    res = (
        rd.read_result()
        if os.path.exists(os.path.join(run_dir, "result.json"))
        else {
            "cmd": "optimize",
            "agent": (opt or {}).get("agent") or "-",
            "impl": (opt or {}).get("candidate_impl") or "naive",
        }
    )
    L = [f"# PACE Agent report — {res.get('cmd', '')}", ""]
    L.append(f"- agent: `{res.get('agent', '-')}` · impl: {res.get('impl', '-')}")
    if res.get("query"):
        L.append(f"- query: {res['query']}")
    _headline(L, res, opt)

    if res.get("cmd") == "profile_multi":
        _render_multi(L, res, opt)

    pq = res.get("per_query")
    if pq and res.get("cmd") != "profile_multi":
        # legacy flat layout (the retired `bench workload` command): still renderable so recorded
        # runs stay readable, but nothing produces it any more
        L += [
            "",
            f"## Workload: {res.get('workload', '-')} · impl: {res.get('impl', '-')}",
            "",
            "| query | answer | done | E2E (ms) | observe naive→pace | trace | trajectory |",
            "|---|---|---|---|---|---|---|",
        ]
        for q in pq:
            ab = q.get("observe_ab") or {}
            sp = ab.get("speedup")
            ab_s = (
                (
                    f"{ab['naive_ms']['median']:.0f}→{ab['pace_ms']['median']:.2f} ms"
                    + (f" ({sp:.0f}×)" if sp else "")
                )
                if ab
                else "-"
            )
            L.append(
                f"| {_text(q.get('query'), 40)} | {_text(q.get('answer'), 40)} | {q.get('completed')} "
                f"| {q.get('e2e_ms', 0):.0f} | {ab_s} | `{q.get('trace', '-')}` | `{q.get('trajectory', '-')}` |"
            )
        cg = res.get("cross_graph") or {}
        if cg:
            L += [
                "",
                f"- answered: {cg.get('answered')}/{cg.get('n_queries')} "
                f"· total E2E: {cg.get('total_e2e_ms', 0):.0f} ms "
                f"· observe median speedup: {_c(cg, 'observe_median_speedup', 0)}×",
            ]

    _render_characterization(L, res, run_dir)

    e2e = res.get("e2e")
    if isinstance(e2e, dict):
        med = f"- E2E median: {_ms(e2e.get('median'))}"
        if e2e.get("p95") is not None:
            med += f" (p95 {_ms(e2e['p95'])})"
        L += [
            "",
            "## End-to-end (measured)",
            "",
            med,
            f"- steps: {res.get('steps')} · completed: {res.get('completed')} · answer: {str(res.get('answer'))[:80]}",
        ]
        if res.get("scoring"):
            L.append(
                f"- expected: {str(res.get('gold'))[:80]} · match: "
                f"strict {res.get('match_strict')}, loose {res.get('match_loose')}"
            )

    pn = res.get("per_node")
    if pn:
        L += [
            "",
            "## Per-node (ms)",
            "",
            "| node | count | median | p95 | p99 | total |",
            "|---|---|---|---|---|---|",
        ]
        for n, d in pn.items():
            L.append(
                f"| {n} | {d.get('count')} | {_c(d, 'median')} | {_c(d, 'p95')} "
                f"| {_c(d, 'p99')} | {_c(d, 'total_ms')} |"
            )

    ab = res.get("observe_ab")
    if ab:
        n_, p_ = ab["naive_ms"], ab["pace_ms"]
        L += [
            "",
            "## observe: naive vs pace (ms)",
            "",
            "| impl | median | p95 | p99 |",
            "|---|---|---|---|",
            f"| naive | {_c(n_, 'median')} | {_c(n_, 'p95')} | {_c(n_, 'p99')} |",
            f"| pace | {_c(p_, 'median', 3)} | {_c(p_, 'p95', 3)} | {_c(p_, 'p99', 3)} |",
            "",
            f"- **speedup (median): {ab['speedup']:.0f}×** · parity: {ab['parity_all']}",
        ]

    rm = res.get("run_metrics")
    if rm:

        def _tok(k):
            v = rm.get(k)
            return "n/a" if v is None else str(v)

        tot = rm.get("context_tokens_total")
        ctx = (
            f"{tot} (max {rm.get('context_tokens_max')})" if tot is not None else "n/a"
        )
        L += [
            "",
            "## Run metrics",
            "",
            f"- llm calls: {rm.get('llm_calls')} ({rm.get('api') or '?'} API) "
            f"· nodes traversed: {rm.get('nodes_traversed')} · op calls: {rm.get('tool_calls')}",
            f"- context tokens: {ctx}  ·  cached: {_tok('cached_tokens_total')}",
            f"- output tokens: {_tok('output_tokens_total')} "
            f"(reasoning {_tok('reasoning_tokens_total')}, work {_tok('work_tokens_total')})",
        ]

    attr = res.get("attribution")
    if attr:
        tot = attr.get("total") or 0
        nm = attr.get("non_model_cpu", 0)
        L += [
            "",
            "## Attribution (model vs non-model CPU)",
            "",
            f"- total: {_ms(attr.get('total'))}",
            f"- model: {_ms(attr.get('model'))}",
            f"- non-model CPU: {_ms(nm)}"
            + (f" ({nm / tot * 100:.1f}%)" if tot else ""),
            f"- unattributed: {_ms(attr.get('unattributed'))}",
        ]
        if attr.get("buckets"):
            L += ["", "| bucket | time |", "|---|---|"]
            for b, t in attr["buckets"].items():
                L.append(f"| {b} | {_ms(t)} |")

    if opt and opt.get("optimized_tools") is False:
        _render_baseline(L, opt)
    elif opt and opt.get("mode") in ("html-replay", "browser-snapshot"):
        rows = opt.get("tasks") or [opt]
        L += [
            "",
            "## Optimize (browser-snapshot replay)",
            "",
            "| task | snapshots | observe naive | observe pace | speedup |",
            "|---|---|---|---|---|",
        ]
        for t in rows:
            name = t.get("task") or t.get("trajectory") or "-"
            if t.get("error"):  # a task that could not be replayed still has to appear
                L.append(f"| {name} | {_text(t['error'], 60)} | - | - | - |")
                continue
            on, op_ = t.get("observe_naive_ms", {}), t.get("observe_pace_ms", {})
            sp = t.get("observe_speedup")
            L.append(
                f"| {name} | {t.get('n_snapshots', '-')} "
                f"| {on.get('median', 0):.2f} ms | {op_.get('median', 0):.3f} ms "
                f"| {f'{sp:.0f}×' if sp else '-'} |"
            )
    elif opt and opt.get("mode") == "browser-e2e" and opt.get("tasks") is not None:
        L += [
            "",
            "## Optimize (end-to-end browser replay: naive vs pace observe)",
            "",
            "| task | pages | E2E naive | E2E pace | faster | live-equivalent | parity |",
            "|---|---|---|---|---|---|---|",
        ]
        for t in opt["tasks"]:
            name = t.get("task") or t.get("trajectory") or "-"
            e = t.get("e2e")
            if not e or not e.get("candidate"):
                why = t.get("error") or t.get("invalid_reason")
                L.append(f"| {name} | {_text(why, 80)} | - | - | - | - | - |")
                continue
            live = t.get("live_equivalent") or {}
            L.append(
                f"| {name} | {t.get('n_snapshots')} | {e['reference']['median']:.2f}s "
                f"| {e['candidate']['median']:.2f}s | {e.get('pct_faster')}% "
                f"| {live.get('pct_faster')}% | {t.get('observe_parity_all')} |"
            )
    elif opt and opt.get("mode") == "browser-e2e":
        L += ["", "## Optimize (end-to-end browser replay: naive vs pace observe)", ""]
        if not opt.get("valid", True):
            L.append(
                f"- **INVALID: {opt.get('invalid_reason')}** — no speedup is claimed."
            )
        e2e = opt.get("e2e")
        if e2e and not e2e.get("candidate"):
            L.append(
                f"- E2E naive: {e2e['reference']['median']:.3f}s (measured) · "
                f"{opt.get('n_snapshots')} pages x{opt.get('reps')}"
            )
        elif e2e:
            src, live = opt.get("e2e_source") or {}, opt.get("live_equivalent") or {}
            proj = opt.get("e2e_projected_candidate")
            sp = e2e.get("speedup")
            L += [
                f"- replayed paths: {opt.get('replay')} · {opt.get('n_snapshots')} pages "
                f"x{opt.get('reps')}",
                f"- E2E naive: {e2e['reference']['median']:.3f}s ({src.get('reference')})",
                f"- E2E pace: {e2e['candidate']['median']:.3f}s ({src.get('candidate')})",
                f"- E2E pace (projected): {proj['median']:.3f}s" if proj else None,
                f"- **E2E speedup: {sp:.2f}×**" if sp else "- E2E speedup: n/a",
                (
                    f"- live-equivalent E2E: {live.get('reference_s', 0):.1f}s -> "
                    f"{live.get('candidate_s', 0):.1f}s ({live.get('pct_faster')}% faster; "
                    f"{live.get('not_replayed_s', 0):.1f}s of live page loads and action "
                    "waits not replayed)"
                    if live.get("pct_faster") is not None
                    else None
                ),
                f"- observe and op parity all pass: {opt.get('parity_all_pass')}",
                "",
                "| page | observe naive | observe pace | parity |",
                "|---|---|---|---|",
            ]
            for p in opt.get("per_step") or []:
                L.append(
                    f"| {p['step']} | {p['naive_ms']:.2f} ms | {p['pace_ms']:.3f} ms "
                    f"| {p['parity']} |"
                )
            if opt.get("ops"):
                L += [
                    "",
                    "| op | calls | naive | candidate | parity |",
                    "|---|---|---|---|---|",
                ]
                for name, o in opt["ops"].items():
                    L.append(
                        f"| {name} | {o['calls']} | {_ms(o['naive_s'])} "
                        f"| {_ms(o['candidate_s'])} | {'PASS' if o['parity'] else 'FAIL'} |"
                    )
    elif opt and (opt.get("e2e") or opt.get("e2e_naive")):
        ref = opt.get("reference_impl", "naive")
        cand = opt.get("candidate_impl", opt.get("impl", "optimized"))
        e2e = opt.get("e2e") or {
            "reference": opt.get("e2e_naive"),
            "candidate": opt.get("e2e_pace"),
            "speedup": opt.get("e2e_speedup"),
        }
        valid = opt.get("valid", True)
        src = opt.get("e2e_source") or {}
        ref_src = f" ({src['reference']})" if src else ""
        cand_src = f" ({src['candidate']})" if src else ""
        proj = opt.get("e2e_projected_candidate")
        L += ["", f"## Optimize (replayed E2E: {ref} vs {cand})", ""]
        if not valid:
            L.append(
                f"- **INVALID: {opt.get('invalid_reason', 'zero candidate coverage')}** "
                "— no speedup is claimed."
            )
        L += [
            f"- replayed paths: {opt['replay']}" if opt.get("replay") else None,
            f"- E2E {ref}: {_ms(e2e['reference']['median'])}{ref_src}",
            f"- E2E {cand}: {_ms(e2e['candidate']['median'])}{cand_src}",
            f"- E2E {cand} (projected): {_ms(proj['median'])}" if proj else None,
            (
                f"- **E2E speedup: {e2e['speedup']:.2f}×**"
                if e2e.get("speedup")
                else "- E2E speedup: n/a"
            ),
            f"- parity all pass: {opt['parity_all_pass']}",
        ]
        cov = opt.get("coverage")
        if cov:
            total, candc = cov.get("total_calls", 0), cov.get("candidate_calls", 0)
            pct = (100.0 * candc / total) if total else 0.0
            timef = cov.get("covered_time_fraction")
            tail = f" · {timef * 100:.0f}% of naive time" if timef is not None else ""
            L.append(f"- candidate coverage: {candc}/{total} calls ({pct:.0f}%){tail}")
        prov = opt.get("provider") or {}
        if prov.get("source") not in (None, "builtin"):
            L.append(
                f"- provider: {prov['source']}"
                + (f" {prov['version']}" if prov.get("version") else "")
            )
        L += [
            "",
            f"| op | {ref} | {cand} | speedup | parity |",
            "|---|---|---|---|---|",
        ]
        for name, d in opt["per_tool"].items():
            sp = f"{d['speedup']:.2f}×" if d.get("speedup") else "-"
            refc = d.get("reference") or d.get("naive") or {}
            cdc = d.get("candidate") or d.get("optimized") or {}
            if name in opt.get("parity", {}):
                par = "PASS" if opt["parity"][name] else "FAIL"
            else:
                par = "—"  # no candidate for this op (ran reference)
            L.append(
                f"| {name} | {_ms(refc.get('median', 0))} | {_ms(cdc.get('median', 0))} "
                f"| {sp} | {par} |"
            )

    if opt and opt.get("sandbox"):
        L += ["", "## Sandbox", "", f"- {describe(opt['sandbox'])}"]

    _render_replays(L, run_dir)

    tel = res.get("telemetry")
    if tel:
        L += ["", "## Telemetry", "", f"- mode: {tel.get('mode', tel.get('source'))}"]
        if tel.get("metrics"):
            L.append(f"- metrics: {tel['metrics']}")
        if tel.get("hw"):
            L.append(f"- hw: {tel['hw']}")

    rd.write_report("\n".join(x for x in L if x is not None))
    return os.path.join(run_dir, "report.md")
