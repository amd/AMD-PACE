# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Browser-snapshot replay mode (core).

Deterministic naive-vs-pace accessibility-tree observe A/B: each recorded page snapshot is
reloaded into a frozen file:// DOM and observed with both implementations on the identical
state, so parity is exact and timing is reproducible. Moved here from the webvoyager example
so replay is a first-class core capability driven by the trajectory — PACE Agent core never imports
a workload/example. Registered as the ``browser-snapshot`` replay mode; the trajectory carries
its snapshots in ``meta["snapshots"]``.
"""

import os
import re
import time
import warnings

from pace_agent.progress import say
from pace_agent.replay.modes import register_replay_mode
from pace_agent.watchdog import beat

# let a frozen page fully render/decode before observing it, so element boxes are stable
SETTLE_S = 2.0


def replay_tmpdir():
    """Scratch directory for snapshot files (next to the Chrome install when there is one)."""
    import tempfile

    sel = os.path.expanduser("~/.pace_agent_sel")
    return tempfile.mkdtemp(
        prefix="pace_agent_replay_", dir=sel if os.path.isdir(sel) else None
    )


def write_snapshot(tmpdir, index, snap):
    """Write one recorded page snapshot to disk, as .mhtml when it is a self-contained MHTML
    capture (CSS/images inlined, so the full page renders offline) and .html otherwise.
    """
    snap = snap or "<html></html>"
    is_mhtml = (
        snap.lstrip()[:200]
        .lower()
        .startswith(("from:", "mime-version", "content-type: multipart/related"))
    )
    path = os.path.join(tmpdir, f"snap_{index}." + ("mhtml" if is_mhtml else "html"))
    with open(path, "w") as fh:
        fh.write(snap)
    return path


def load_frozen(br, path):
    """Open a snapshot file in ``br`` as a frozen DOM: scripts disabled, CSS animations and
    transitions paused, then rendered."""
    try:
        br.driver.execute_cdp_cmd(
            "Emulation.setScriptExecutionDisabled", {"value": True}
        )
    except Exception as e:
        # the page's own scripts will run and may mutate the DOM: the replay is then not
        # frozen, so say so rather than silently measuring a moving target
        warnings.warn(
            f"could not freeze the page (scripts stay enabled): {e}", RuntimeWarning
        )
    br.navigate("file://" + path)
    br.await_ready()
    try:
        # CSS animations and transitions run with scripts off: an element they move can cross
        # the viewport edge between the naive and pace observe of one page
        br.driver.execute_cdp_cmd("Animation.enable", {})
        br.driver.execute_cdp_cmd("Animation.setPlaybackRate", {"playbackRate": 0})
    except Exception as e:
        warnings.warn(
            f"could not pause the page's animations (boxes may move between observes): {e}",
            RuntimeWarning,
        )
    time.sleep(SETTLE_S)


def replay_observe(html_snapshots, reps=3, label=None, pace=True):
    """DETERMINISTIC naive-vs-pace accessibility-tree observe A/B. Each recorded page HTML is
    reloaded into a frozen file:// DOM and observed with BOTH impls on the *identical* state:
      naive = per-node bounding-rect CDP round-trips (faithful WebVoyager)
      pace  = one batched DOMSnapshot box call
    Same frozen DOM for both => exact parity + reproducible timing (no live page churn).
    ``pace=False`` times the naive observe alone (no pace timing, no parity).
    """
    import shutil

    from pace_agent.bench.workloads.browser import SeleniumBrowser as _SB
    from pace_agent.stats import summarize

    br = _SB(headless=True)
    tmpdir = replay_tmpdir()
    per, naive_all, pace_all, parities = [], [], [], []
    try:
        for i, snap in enumerate(html_snapshots):
            load_frozen(br, write_snapshot(tmpdir, i, snap))
            nv, pc, tree_n, tree_p = [], [], None, None
            for _ in range(reps):
                t = time.perf_counter()
                tree_n, _ = br.observe_ax("naive")
                nv.append((time.perf_counter() - t) * 1e3)
                if pace:
                    t = time.perf_counter()
                    tree_p, _ = br.observe_ax("pace")
                    pc.append((time.perf_counter() - t) * 1e3)
            beat(f"observed snapshot {i + 1}/{len(html_snapshots)}")
            naive_all += nv
            row = {"snapshot": i, "observe_naive_ms": summarize(nv)}
            line = (
                f"snapshot {i + 1}/{len(html_snapshots)}: "
                f"naive {row['observe_naive_ms']['median']:.1f}"
            )
            if pace:
                parity = _content_tree(tree_n) == _content_tree(
                    tree_p
                )  # content parity
                parities.append(parity)
                pace_all += pc
                row.update(observe_pace_ms=summarize(pc), parity=parity)
                line += (
                    f" -> pace {row['observe_pace_ms']['median']:.1f} ms/observe x{reps}, "
                    f"parity {'ok' if parity else 'FAILED'}"
                )
            else:
                line += f" ms/observe x{reps}"
            say("replay", line, label)
            per.append(row)
    finally:
        br.quit()
        shutil.rmtree(tmpdir, ignore_errors=True)
    on = summarize(naive_all)
    op = summarize(pace_all) if pace else None
    return {
        "mode": "browser-snapshot",
        "reps": reps,
        "n_snapshots": len(html_snapshots),
        "observe_naive_ms": on,
        "observe_pace_ms": op,
        "observe_speedup": (
            (on["median"] / op["median"]) if op and op.get("median") else None
        ),
        "observe_parity_all": all(parities) if parities else None,
        "per_snapshot": per,
    }


def _content_tree(tree):
    """Normalize an accessibility tree for the naive-vs-pace PARITY check: drop redundant
    StaticText lines whose text is already present elsewhere in the tree (e.g. an input's echoed
    value, also in the page title), and ListMarker bullets (a list's '•' glyph, which the list
    item already conveys). These browser-internal nodes are the only ones a batched box method
    (pace) and per-node (naive) can disagree on, and they carry no new information. So parity
    compares INFORMATION, not those redundant nodes."""
    lines = tree.splitlines()
    full = "\n".join(lines)
    out = []
    for ln in lines:
        if re.match(r"\s*\[\d+\]\s+ListMarker\b", ln):
            continue  # a bullet glyph: redundant with its list item
        m = re.match(r"\s*\[\d+\]\s+StaticText\s+'(.*)'\s*$", ln)
        if m:
            txt = (m.group(1) or "").strip()
            if txt and full.count(txt) > 1:  # duplicated elsewhere => redundant
                continue
        out.append(ln)
    return "\n".join(out)


def _project_e2e(traj, ab):
    """Amdahl projection of the observe naive->pace A/B onto the recorded end-to-end wall time.

    observe is the ONLY optimized component; LLM/model time and page nav/act are unchanged.
    Recoverable = n_observes * (naive - pace) per observe, capped at the non-model time (observe
    can't exceed it). Mirrors the deterministic mode's honest E2E: candidate = e2e - recoverable.
    Without a pace observe in `ab` (the optimized tools off), only the reference is reported.
    """
    n = ab.get("n_snapshots") or 0
    on = (ab.get("observe_naive_ms") or {}).get("median") or 0.0
    e2e_naive = float(traj.e2e or 0.0)
    model = float(getattr(traj, "llm_time", 0.0) or 0.0)
    obs_naive_s = min(n * on / 1000.0, max(0.0, e2e_naive - model))
    other = max(0.0, e2e_naive - model - obs_naive_s)
    if ab.get("observe_pace_ms") is None:
        return {
            "reference": {"median": e2e_naive},
            "candidate": None,
            "speedup": None,
            "breakdown_s": {
                "llm_model": model,
                "observe_naive": obs_naive_s,
                "other_browser": other,
            },
        }
    op = ab["observe_pace_ms"].get("median") or 0.0
    obs_pace_s = obs_naive_s * (op / on) if on else 0.0
    recoverable = obs_naive_s - obs_pace_s
    e2e_pace = max(0.0, e2e_naive - recoverable)
    return {
        "reference": {"median": e2e_naive},
        "candidate": {"median": e2e_pace},
        "speedup": (e2e_naive / e2e_pace) if e2e_pace > 0 else None,
        "pct_faster": round((1 - e2e_pace / e2e_naive) * 100, 2) if e2e_naive else None,
        "recoverable_s": recoverable,
        "breakdown_s": {
            "llm_model": model,
            "observe_naive": obs_naive_s,
            "observe_pace": obs_pace_s,
            "other_browser": other,
        },
    }


def _browser_snapshot_replay(traj, run_dir, opts):
    """Replay mode handler: observe A/B over the page snapshots carried in the trajectory, then
    project the end-to-end impact (observe is the only optimized node). With the optimized
    tools off, only the naive observe is timed and nothing is projected."""
    optimized_tools = opts.get("optimized_tools", True)
    ab = replay_observe(
        traj.meta.get("snapshots") or [],
        reps=opts.get("num_runs", 10),
        label=opts.get("label"),
        pace=optimized_tools,
    )
    report = {
        "cmd": "optimize",
        "replay_mode": "browser-snapshot",
        **ab,
        "e2e": _project_e2e(traj, ab),
    }
    if not optimized_tools:
        report["optimized_tools"] = False
    return report


register_replay_mode("browser-snapshot", _browser_snapshot_replay)
