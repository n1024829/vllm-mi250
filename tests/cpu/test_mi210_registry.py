"""Allocation checks without an installed runtime."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.mi210_registry import check_assignment, check_device, check_entry, main


class RegistryGuardTests(unittest.TestCase):
    def test_assignment(self):
        env = dict(
            SLURM_JOB_ID="123",
            SLURM_JOB_PARTITION="MI210",
            SLURM_JOB_NUM_NODES="1",
            SLURM_GPUS_ON_NODE="1",
            SLURM_JOB_GPUS="1",
            ROCR_VISIBLE_DEVICES="1",
        )
        check_assignment(env)
        for key in env:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                check_assignment({k: v for k, v in env.items() if k != key})
        for key, value in (
            ("SLURM_JOB_PARTITION", "MI250"),
            ("SLURM_JOB_GPUS", "0,1"),
            ("SLURM_GPUS_ON_NODE", "2"),
            ("ROCR_VISIBLE_DEVICES", "0"),
            ("CUDA_VISIBLE_DEVICES", "0,1"),
        ):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                check_assignment({**env, key: value})

    def test_visibility_and_memory(self):
        cuda = Mock()
        torch = SimpleNamespace(version=SimpleNamespace(hip="test"), cuda=cuda)
        for count, name, arch, free in (
            (2, "MI210", "gfx90a", 64),
            (1, "MI250", "gfx90a", 64),
            (1, "MI210", "gfx950", 64),
            (1, "MI210", "gfx90a", 7),
        ):
            cuda.device_count.return_value = count
            cuda.get_device_properties.return_value = SimpleNamespace(name=name, gcnArchName=arch)
            cuda.mem_get_info.return_value = (free << 30, 64 << 30)
            with self.assertRaises(RuntimeError):
                check_device(torch)
        cuda.set_per_process_memory_fraction.assert_not_called()
        cuda.mem_get_info.return_value = (8 << 30, 64 << 30)
        check_device(torch)
        cuda.set_per_process_memory_fraction.assert_called_once_with(0.0625, 0)

    def test_registration_and_inspection_are_distinct(self):
        entry = Mock(class_name="target")
        registry = SimpleNamespace(models={"target": entry})
        check_entry(registry, "target", "register")
        entry.inspect_model_cls.assert_not_called()
        entry.inspect_model_cls.return_value.architecture = "target"
        check_entry(registry, "target", "inspect")
        entry.inspect_model_cls.assert_called_once_with()
        entry.inspect_model_cls.return_value.architecture = "other"
        with self.assertRaises(RuntimeError):
            check_entry(registry, "target", "inspect")
        entry.inspect_model_cls.side_effect = RuntimeError("child failed")
        with self.assertRaisesRegex(RuntimeError, "child failed"):
            check_entry(registry, "target", "inspect")

    def test_isolated_model_flags_and_cache(self):
        caches = []

        def capture(model, arm):
            self.assertEqual(arm, "inspect")
            self.assertEqual(os.environ["VLLM_CDNA2_NANO"], "1" if model == "nano" else "0")
            cache = os.environ["VLLM_CACHE_ROOT"]
            self.assertEqual(os.listdir(cache), [])
            caches.append(cache)

        for model in ("mini", "nano"):
            with (
                patch.dict(os.environ),
                patch.dict("sys.modules", torch=Mock()),
                patch("builtins.print"),
                patch("sys.argv", ["probe", model, "inspect"]),
                patch("scripts.mi210_registry.check_assignment"),
                patch("scripts.mi210_registry.check_device"),
                patch("scripts.mi210_registry.inspect", side_effect=capture),
            ):
                main()
        self.assertEqual(len(set(caches)), 2)
        self.assertFalse(any(os.path.exists(cache) for cache in caches))
