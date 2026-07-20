from __future__ import annotations

from scripts.profile_hardware import parse_clinfo, parse_gpu_pci, parse_lscpu


def test_parse_lscpu_json() -> None:
    evidence = {
        "stdout": '{"lscpu":[{"field":"Model name:","data":"Example CPU"}]}'
    }
    assert parse_lscpu(evidence)["Model name"] == "Example CPU"


def test_parse_rusticl_device_block() -> None:
    output = """
Platform Name                                   rusticl
Platform Vendor                                 Mesa/X.org
Platform Version                                OpenCL 3.0
Device Name                                     AMD Radeon RX 480
Driver Version                                  25.2.8
Max compute units                               36
Max clock frequency                             1303MHz
Global memory size                              8589934592 (8GiB)
Max memory allocation                           2147483647 (2GiB)
Device Extensions                               cl_khr_fp16
Platform Name                                   Portable Computing Language
"""
    parsed = parse_clinfo(output)
    assert parsed["device_name"] == "AMD Radeon RX 480"
    assert parsed["compute_units"] == 36
    assert parsed["global_memory"] == 8589934592
    assert parsed["fp16_extension"] is True


def test_parse_gpu_pci_keeps_only_vga_block() -> None:
    output = """00:1f.2 SATA controller: Example
\tKernel driver in use: ahci
01:00.0 VGA compatible controller: AMD RX 480
\tSubsystem: MSI
\tKernel driver in use: amdgpu
01:00.1 Audio device: AMD HDMI
\tKernel driver in use: snd_hda_intel
"""
    assert parse_gpu_pci(output) == [
        "01:00.0 VGA compatible controller: AMD RX 480",
        "\tKernel driver in use: amdgpu",
    ]
