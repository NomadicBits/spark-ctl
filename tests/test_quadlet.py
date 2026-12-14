"""Unit tests for spark-ctl Quadlet rendering and configuration."""

from __future__ import annotations

import unittest
from pathlib import Path

from spark_ctl.config import ClusterConfig, load_profiles
from spark_ctl.quadlet import NodeWeightResolution, render_quadlet


class TestQuadletRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = ClusterConfig()
        self.profiles = load_profiles()

    def test_profiles_loaded(self) -> None:
        self.assertIn("qwen35-122b", self.profiles)
        self.assertIn("qwen36-35b", self.profiles)
        self.assertIn("qwen3-235b", self.profiles)

    def test_cluster_head_and_worker_rendering(self) -> None:
        p = self.profiles["qwen35-122b"]
        w = NodeWeightResolution("/cache/models/Qwen3.5-122B-A10B-NVFP4", offline=True, source="model_cache")

        head_unit = render_quadlet(p, self.cfg, w, "580.173.02", mode="cluster", role="head")
        worker_unit = render_quadlet(p, self.cfg, w, "580.173.02", mode="cluster", role="worker")

        self.assertIn("ContainerName=vllm", head_unit)
        self.assertIn("--node-rank 0", head_unit)
        self.assertIn("--served-model-name nvidia/Qwen3.5-122B-A10B-NVFP4", head_unit)
        self.assertIn("VLLM_ENABLE_ROCE_ALLREDUCE=1", head_unit)
        self.assertIn("AddDevice=/dev/infiniband", head_unit)
        self.assertIn("ExecStartPre=%h/.local/bin/sync-nvidia-driver-libs.sh", head_unit)
        self.assertIn("libnvidia-gpucomp.so.580.173.02:ro", head_unit)

        self.assertIn("ContainerName=vllm-worker", worker_unit)
        self.assertIn("--node-rank 1", worker_unit)
        self.assertIn("--headless", worker_unit)
        self.assertIn("Environment=HF_HUB_OFFLINE=1", worker_unit)

    def test_solo_and_split_rendering(self) -> None:
        p = self.profiles["qwen36-35b"]
        w_remote = NodeWeightResolution(p.hf_model, offline=False, source="remote")
        solo_unit = render_quadlet(p, self.cfg, w_remote, "580.173.02", mode="solo", role="head")
        self.assertIn("Environment=HF_HUB_OFFLINE=0", solo_unit)
        self.assertNotIn("--nnodes 2", solo_unit)
        self.assertNotIn("AddDevice=/dev/infiniband", solo_unit)
        self.assertIn("--tool-call-parser qwen3_xml", solo_unit)

        split_worker = render_quadlet(p, self.cfg, w_remote, "580.173.02", mode="split", role="worker")
        self.assertIn("ContainerName=vllm-worker", split_worker)
        self.assertIn("--port 8000", split_worker)
        self.assertNotIn("--headless", split_worker)


if __name__ == "__main__":
    unittest.main()
