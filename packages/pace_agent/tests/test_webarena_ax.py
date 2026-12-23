# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Naive-vs-pace parity of the WebArena accessibility-tree box lookup.

The pace path reads boxes from one batched DOMSnapshot call. That snapshot has no box for some
nodes that getBoundingClientRect still reports (e.g. disabled media controls inside a <video>).
Those nodes must fall back to the per-node lookup, so pace keeps every node naive keeps.
"""

import copy
import unittest

from pace_agent.bench.workloads.webarena_ax import fetch_page_accessibility_tree

ROOT = 1
PRESENT = 2  # in the batched DOMSnapshot
MISSING = 3  # not in the batched DOMSnapshot, but getBoundingClientRect has a box
UNRESOLVABLE = 4  # neither path can see it

RECTS = {
    PRESENT: {"x": 10.0, "y": 20.0, "width": 48.0, "height": 48.0},
    MISSING: {"x": 264.0, "y": 215.5, "width": 48.0, "height": 48.0},
}


def _tree():
    def node(nid, backend, role, name):
        n = {
            "nodeId": nid,
            "role": {"value": role},
            "name": {"value": name},
            "parentId": "root" if nid != "root" else None,
            "childIds": [],
        }
        if backend is not None:
            n["backendDOMNodeId"] = backend
        return n

    root = node("root", ROOT, "RootWebArea", "page")
    root["childIds"] = ["a", "b", "c", "d"]
    return [
        root,
        node("a", PRESENT, "button", "play"),
        node("b", MISSING, "button", "play"),
        node("c", UNRESOLVABLE, "button", "gone"),
        node("d", None, "StaticText", "no backend"),
    ]


class FakeBrowser:
    """Serves the three CDP surfaces the lookup touches and counts per-node calls."""

    def __init__(self):
        self.per_node_calls = []

    def execute_cdp_cmd(self, method, params):
        if method == "Accessibility.getFullAXTree":
            return {"nodes": copy.deepcopy(_tree())}
        if method == "DOMSnapshot.captureSnapshot":
            # the batched snapshot covers ROOT and PRESENT only
            return {
                "documents": [
                    {
                        "nodes": {
                            "backendNodeId": [ROOT, PRESENT],
                            "nodeType": [1, 1],
                        },
                        "layout": {
                            "nodeIndex": [0, 1],
                            "bounds": [[0, 0, 800, 600], list(_rect_list(PRESENT))],
                        },
                        "textBoxes": {},
                        "scrollOffsetX": 0,
                        "scrollOffsetY": 0,
                    }
                ]
            }
        if method == "DOM.resolveNode":
            self.per_node_calls.append(params["backendNodeId"])
            return {"object": {"objectId": str(params["backendNodeId"])}}
        if method == "Runtime.callFunctionOn":
            backend = int(params["objectId"])
            if backend in RECTS:
                return {"result": {"value": RECTS[backend]}}
            return {"result": {"subtype": "error"}}
        raise AssertionError(f"unexpected CDP call {method}")

    def execute_script(self, script, *args):
        if "pageYOffset" in script:
            return 0
        if "pageXOffset" in script:
            return 0
        if "screen.width" in script:
            return 800
        if "screen.height" in script:
            return 600
        if "devicePixelRatio" in script:
            return 1.0
        raise AssertionError(script)

    def get_window_size(self):
        return {"width": 800, "height": 600}


def _rect_list(backend):
    r = RECTS[backend]
    return [r["x"], r["y"], r["width"], r["height"]]


def _bounds_by_nodeid(impl):
    browser = FakeBrowser()
    nodes = fetch_page_accessibility_tree(
        {"config": None}, browser, current_viewport_only=False, impl=impl
    )
    return {n["nodeId"]: n.get("union_bound") for n in nodes}, browser


class TestWebarenaBoxLookupParity(unittest.TestCase):
    def test_pace_keeps_a_node_missing_from_the_batched_snapshot(self):
        naive, _ = _bounds_by_nodeid("naive")
        pace, _ = _bounds_by_nodeid("pace")
        self.assertEqual(naive["b"], list(_rect_list(MISSING)))
        self.assertEqual(pace["b"], naive["b"])

    def test_pace_matches_naive_on_every_node(self):
        naive, _ = _bounds_by_nodeid("naive")
        pace, _ = _bounds_by_nodeid("pace")
        self.assertEqual(pace, naive)

    def test_unresolvable_node_stays_unresolved_in_both_paths(self):
        naive, _ = _bounds_by_nodeid("naive")
        pace, _ = _bounds_by_nodeid("pace")
        self.assertIsNone(naive["c"])
        self.assertIsNone(pace["c"])

    def test_batched_nodes_skip_the_per_node_lookup(self):
        _, browser = _bounds_by_nodeid("pace")
        # only the node the batch lacks (MISSING) and the unresolvable one ask the node
        self.assertEqual(
            sorted(browser.per_node_calls), sorted([MISSING, UNRESOLVABLE])
        )


FLIP_TEXT = 5  # multi-line text: batched box 58 px tall, naive 79 px (query_48 page 23)
BULLET = 6  # ::marker: batched has a box, naive's getBoundingClientRect errors
FAR_TEXT = 7  # text far below the viewport: batched is enough, no per-node lookup
VIEW = {"win_width": 800, "win_height": 600}
NAIVE_RECTS = {
    FLIP_TEXT: {"x": 10.0, "y": 560.0, "width": 300.0, "height": 79.0},
    FAR_TEXT: {"x": 10.0, "y": 2000.0, "width": 300.0, "height": 40.0},
}


def _flip_tree():
    def node(nid, backend, role, name, children=()):
        return {
            "nodeId": nid,
            "role": {"value": role},
            "name": {"value": name},
            "parentId": "root",
            "childIds": list(children),
            "backendDOMNodeId": backend,
        }

    root = {  # the AX root has no parentId, as in a real tree
        "nodeId": "root",
        "role": {"value": "RootWebArea"},
        "name": {"value": "page"},
        "childIds": ["t", "m", "f"],
        "backendDOMNodeId": ROOT,
    }
    return [
        root,
        node("t", FLIP_TEXT, "StaticText", "Any person who decides to appeal"),
        node("m", BULLET, "ListMarker", "• "),
        node("f", FAR_TEXT, "StaticText", "footer text"),
    ]


class FlipBrowser:
    """A page where a text node's batched and naive boxes straddle the 0.6 viewport threshold,
    a list bullet naive cannot measure, and a text node far below the viewport."""

    def __init__(self):
        self.per_node_calls = []

    def execute_cdp_cmd(self, method, params):
        if method == "Accessibility.getFullAXTree":
            return {"nodes": copy.deepcopy(_flip_tree())}
        if method == "DOMSnapshot.captureSnapshot":
            return {
                "documents": [
                    {
                        "nodes": {
                            "backendNodeId": [ROOT, FLIP_TEXT, BULLET, FAR_TEXT],
                            "nodeType": [1, 3, 1, 3],
                        },
                        "layout": {
                            "nodeIndex": [0, 1, 2, 3],
                            "bounds": [
                                [0, 0, 800, 600],
                                [10, 560, 300, 58],  # 0.69 of this box is visible: kept
                                [5, 100, 6, 16],
                                [10, 2000, 300, 40],
                            ],
                        },
                        "textBoxes": {},
                        "scrollOffsetX": 0,
                        "scrollOffsetY": 0,
                    }
                ]
            }
        if method == "DOM.resolveNode":
            self.per_node_calls.append(params["backendNodeId"])
            return {"object": {"objectId": str(params["backendNodeId"])}}
        if method == "Runtime.callFunctionOn":
            backend = int(params["objectId"])
            if backend in NAIVE_RECTS:
                return {"result": {"value": NAIVE_RECTS[backend]}}
            return {"result": {"subtype": "error"}}  # the ::marker case
        raise AssertionError(f"unexpected CDP call {method}")


class TestWebarenaBoxesOnTheViewportEdge(unittest.TestCase):
    def _observe(self, impl):
        browser = FlipBrowser()
        nodes = fetch_page_accessibility_tree(
            {"config": VIEW}, browser, current_viewport_only=True, impl=impl
        )
        return {n["nodeId"] for n in nodes}, browser

    def test_pace_drops_the_text_that_naive_drops_at_the_threshold(self):
        # batched ratio 0.69 would keep it; naive's 79 px box has ratio 0.51 and drops it
        naive_kept, _ = self._observe("naive")
        pace_kept, _ = self._observe("pace")
        self.assertNotIn("t", naive_kept)
        self.assertEqual(pace_kept, naive_kept)

    def test_pace_drops_the_bullet_that_naive_cannot_measure(self):
        naive_kept, _ = self._observe("naive")
        pace_kept, _ = self._observe("pace")
        self.assertNotIn("m", naive_kept)
        self.assertNotIn("m", pace_kept)

    def test_text_far_from_the_viewport_stays_batched(self):
        _, browser = self._observe("pace")
        self.assertNotIn(FAR_TEXT, browser.per_node_calls)
        self.assertIn(FLIP_TEXT, browser.per_node_calls)

    def test_full_tree_takes_naive_boxes_for_every_text_node(self):
        browser = FlipBrowser()
        nodes = fetch_page_accessibility_tree(
            {"config": VIEW}, browser, current_viewport_only=False, impl="pace"
        )
        boxes = {n["nodeId"]: n.get("union_bound") for n in nodes}
        self.assertEqual(boxes["t"], [10.0, 560.0, 300.0, 79.0])
        self.assertEqual(boxes["f"], [10.0, 2000.0, 300.0, 40.0])


if __name__ == "__main__":
    unittest.main()
