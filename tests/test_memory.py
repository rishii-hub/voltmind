import pytest

from voltmind.memory import (
    PeakTracker,
    format_bytes,
    parse_nvidia_smi_csv,
    process_rss_bytes,
    system_memory,
)

RTX_3050_4GB = "NVIDIA GeForce RTX 3050 Laptop GPU, 4096, 812, 3284\n"


def test_parse_single_gpu():
    gpus = parse_nvidia_smi_csv(RTX_3050_4GB)
    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA GeForce RTX 3050 Laptop GPU"
    assert gpus[0].total_mib == 4096
    assert gpus[0].used_mib == 812
    assert gpus[0].free_mib == 3284


def test_parse_multiple_gpus_and_blank_lines():
    text = RTX_3050_4GB + "\nSome Other GPU, 8192, 0, 8192\n"
    gpus = parse_nvidia_smi_csv(text)
    assert [g.total_mib for g in gpus] == [4096, 8192]


def test_parse_empty_is_empty():
    assert parse_nvidia_smi_csv("") == []
    assert parse_nvidia_smi_csv("\n\n") == []


def test_parse_malformed_line_raises():
    with pytest.raises(ValueError):
        parse_nvidia_smi_csv("GPU, 4096, 812\n")


def test_parse_non_numeric_raises():
    with pytest.raises(ValueError):
        parse_nvidia_smi_csv("GPU, [N/A], [N/A], [N/A]\n")


def test_peak_tracker_keeps_maxima():
    tracker = PeakTracker()
    tracker.observe(100, 500)
    tracker.observe(250, 300)
    tracker.observe(200)  # VRAM sample missing: peak VRAM unchanged
    assert tracker.summary() == {
        "peak_rss_bytes": 250,
        "peak_vram_used_mib": 500,
        "samples": 3,
    }
    tracker.reset()
    assert tracker.summary() == {
        "peak_rss_bytes": 0,
        "peak_vram_used_mib": 0,
        "samples": 0,
    }


def test_peak_tracker_rejects_negative():
    tracker = PeakTracker()
    with pytest.raises(ValueError):
        tracker.observe(-1)
    with pytest.raises(ValueError):
        tracker.observe(0, -5)


def test_process_rss_is_positive():
    assert process_rss_bytes() > 0


def test_system_memory_sane():
    mem = system_memory()
    assert mem.total_bytes > 0
    assert 0 <= mem.available_bytes <= mem.total_bytes


def test_format_bytes():
    assert format_bytes(512) == "512 B"
    assert format_bytes(1536) == "1.5 KiB"
    assert format_bytes(8 * 1024**3) == "8.0 GiB"
