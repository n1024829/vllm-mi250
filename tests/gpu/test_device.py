from vllm_cdna2 import plugin
from vllm_cdna2.models.inkling2_mini import components


def test_device_arithmetic(gfx90a, tmp_path):
    torch, devices = gfx90a
    assert components.test_device(torch, devices, {}, tmp_path)["verdict"] == "pass"
    if len(devices) >= 2:
        assert components.collective(torch, tmp_path)["verdict"] == "pass"


def test_plugin_kernels(gfx90a, tmp_path):
    torch, _ = gfx90a
    assert set(plugin.probe()["models"]) == set(plugin.ARCHITECTURES)
    assert components.plugin_smoke(torch, tmp_path)["verdict"] == "pass"
