# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import unittest

from pace.server.launcher import build_engine_env
from pace.server.utils import build_engine_instance_urls


class TestBuildEngineEnv(unittest.TestCase):
    def test_sets_omp_threads_and_wait_policy(self):
        env = build_engine_env({}, omp_threads=8, omp_wait_policy="active")
        self.assertEqual(env["OMP_NUM_THREADS"], "8")
        self.assertEqual(env["OMP_WAIT_POLICY"], "active")
        self.assertNotIn("KMP_BLOCKTIME", env)

    def test_passive_sets_kmp_blocktime(self):
        env = build_engine_env({}, omp_threads=4, omp_wait_policy="passive")
        self.assertEqual(env["OMP_WAIT_POLICY"], "passive")
        self.assertEqual(env["KMP_BLOCKTIME"], "0")

    def test_does_not_mutate_base_env(self):
        base = {"EXISTING": "1"}
        env = build_engine_env(base, omp_threads=4, omp_wait_policy="passive")
        self.assertEqual(base, {"EXISTING": "1"})
        self.assertEqual(env["EXISTING"], "1")
        self.assertEqual(env["OMP_NUM_THREADS"], "4")


class TestEngineInstanceUrls(unittest.TestCase):
    """N instances of one --server_model map to port+i or UDS base+i."""

    def test_decode_replica_ports(self):
        urls = build_engine_instance_urls("0.0.0.0", 8000, None, 2)
        self.assertEqual(urls, ["http://0.0.0.0:8000", "http://0.0.0.0:8001"])

    def test_encoder_replica_ports(self):
        urls = build_engine_instance_urls("0.0.0.0", 8000, None, 4)
        self.assertEqual(len(urls), 4)
        self.assertEqual(urls[-1], "http://0.0.0.0:8003")


if __name__ == "__main__":
    unittest.main()
