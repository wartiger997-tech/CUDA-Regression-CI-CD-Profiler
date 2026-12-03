from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpu_profiler import collector
from gpu_profiler.errors import CollectorUnavailableError


class _FakePynvml:
    NVML_TEMPERATURE_GPU = 0
    NVML_CLOCK_SM = 0
    NVML_CLOCK_MEM = 2
    NVML_PCIE_UTIL_RX_BYTES = 0
    NVML_PCIE_UTIL_TX_BYTES = 1

    def __init__(self) -> None:
        self.initialised = False
        self.shutdown_calls = 0

    def nvmlInit(self) -> None:  # noqa: N802 - NVML API spelling
        self.initialised = True

    def nvmlShutdown(self) -> None:  # noqa: N802
        self.shutdown_calls += 1
        self.initialised = False

    def nvmlDeviceGetCount(self) -> int:  # noqa: N802
        return 2

    def nvmlDeviceGetHandleByIndex(self, index: int):  # noqa: N802
        return index

    def nvmlDeviceGetName(self, handle):  # noqa: N802
        return f"Fake GPU {handle}".encode()

    def nvmlDeviceGetUtilizationRates(self, handle):  # noqa: N802
        return SimpleNamespace(gpu=75, memory=40)

    def nvmlDeviceGetMemoryInfo(self, handle):  # noqa: N802
        return SimpleNamespace(used=2 * 1024**3, total=8 * 1024**3)

    def nvmlDeviceGetPowerUsage(self, handle):  # noqa: N802
        return 123_000

    def nvmlDeviceGetTemperature(self, handle, sensor):  # noqa: N802
        return 61

    def nvmlDeviceGetClockInfo(self, handle, clock):  # noqa: N802
        return 1410

    def nvmlDeviceGetPcieThroughput(self, handle, direction):  # noqa: N802
        return 2048


@pytest.fixture()
def fake_nvml(monkeypatch) -> _FakePynvml:
    fake = _FakePynvml()
    monkeypatch.setattr(collector, "_load_pynvml", lambda: fake)
    return fake


def test_sample_once(fake_nvml: _FakePynvml) -> None:
    response = collector.sample_once()
    assert response.available is True
    assert response.device_count == 2
    sample = response.samples[0]
    assert sample.name == "Fake GPU 0"
    assert sample.utilization_gpu_pct == 75
    assert sample.memory_total_mb == 8192
    assert sample.power_w == 123.0
    assert sample.temperature_c == 61
    assert sample.pcie_rx_mb_s == 2.0
    assert fake_nvml.shutdown_calls == 1


def test_sample_single_device(fake_nvml: _FakePynvml) -> None:
    response = collector.sample_once(device_index=1)
    assert response.device_count == 1
    assert response.samples[0].index == 1
    assert fake_nvml.shutdown_calls == 1


def test_sample_out_of_range(fake_nvml: _FakePynvml) -> None:
    response = collector.sample_once(device_index=9)
    assert response.available is False
    assert "out of range" in (response.error or "")
    assert fake_nvml.shutdown_calls == 1


def test_collect_jsonl(fake_nvml: _FakePynvml, tmp_path: Path) -> None:
    output = tmp_path / "live.jsonl"
    written = collector.collect_to_file(
        output, duration=0.05, interval=0.01, output_format="jsonl"
    )
    assert written >= 2
    lines = [json.loads(line) for line in output.read_text().splitlines() if line]
    assert len(lines) == written
    assert lines[0]["name"] == "Fake GPU 0"


def test_collect_json(fake_nvml: _FakePynvml, tmp_path: Path) -> None:
    output = tmp_path / "live.json"
    written = collector.collect_to_file(
        output, duration=0.03, interval=0.01, output_format="json"
    )
    payload = json.loads(output.read_text())
    assert len(payload) == written
    assert payload[0]["index"] == 0


def test_collect_invalid_format(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        collector.collect_to_file(tmp_path / "x.txt", duration=0, output_format="csv")


def test_unavailable(monkeypatch) -> None:
    def _raise():
        raise CollectorUnavailableError("no driver")

    monkeypatch.setattr(collector, "_load_pynvml", _raise)
    response = collector.sample_once()
    assert response.available is False
    assert response.error == "no driver"
    assert collector.nvml_available() is False


def test_nvml_available_with_fake(fake_nvml: _FakePynvml) -> None:
    assert collector.nvml_available() is True
    assert fake_nvml.shutdown_calls == 1