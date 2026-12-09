import json

from tierwiseai.probe import (
    assemble,
    fingerprint,
    gen_from_speed,
    normalize_pci,
    parse_amd_smi_json,
    parse_dmidecode_memory,
    parse_list_devices,
    parse_lscpu,
    parse_nvidia_smi_csv,
    probe_live,
    probe_mock,
)
from tierwiseai.io_util import package_text


def test_nvidia_smi_and_pci_normalization():
    gpus = parse_nvidia_smi_csv(package_text("mock_nvidia_smi.csv"))
    assert len(gpus) == 1
    assert gpus[0]["name"].startswith("NVIDIA GeForce RTX 4080")
    assert gpus[0]["pci_id"] == "0000:01:00.0"
    assert gpus[0]["vram_total_mib"] == 16376
    assert gpus[0]["pcie_gen_current"] == 4
    assert normalize_pci("00000000:41:00.0") == "0000:41:00.0"


def test_amd_smi_fixture_has_two_r9700s():
    gpus = parse_amd_smi_json(package_text("mock_amd_smi.json"))
    assert [g["pci_id"] for g in gpus] == ["0000:41:00.0", "0000:c1:00.0"]
    assert all(g["gfx"] == "gfx1201" for g in gpus)
    assert all(g["vram_free_mib"] == 32000 for g in gpus)
    assert gpus[0]["pcie_gen_current"] == 4
    assert gpus[0]["pcie_gen_max"] == 5


def test_list_devices_reads_pci_when_the_patch_prints_it():
    devices = parse_list_devices(package_text("mock_list_devices.txt"))
    assert [d["name"] for d in devices] == ["CUDA0", "ROCm0", "ROCm1"]
    assert devices[0]["pci_id"] == "0000:01:00.0"
    assert devices[2]["pci_id"] == "0000:c1:00.0"
    legacy = parse_list_devices(
        "Available devices:\n  CUDA0: NVIDIA (16376 MiB, 16000 MiB free)\n"
    )
    assert legacy[0]["pci_id"] is None


def test_dmidecode_channels_and_permission_failure():
    ram = parse_dmidecode_memory(package_text("mock_dmidecode.txt"))
    assert ram["verified"] is True
    assert ram["populated_dimms"] == 8
    assert ram["channels_populated"] == 8
    assert ram["type"] == "DDR4"
    assert ram["speed_mts"] == 3200
    denied = parse_dmidecode_memory("# dmidecode 3.5\n/dev/mem: Permission denied\n")
    assert denied["verified"] is False
    assert denied["channels_populated"] is None


def test_lscpu_epyc_without_avx512():
    cpu = parse_lscpu(package_text("mock_lscpu.txt"))
    assert "EPYC 7413" in cpu["model"]
    assert cpu["cores_per_socket"] == 24
    assert cpu["numa_nodes"] == 1
    assert cpu["avx2"] is True
    assert cpu["avx512"] is False
    assert cpu["amx"] is False


def test_mock_probe_pairs_devices_and_fingerprint_is_stable():
    hardware = probe_mock()
    assert hardware["mock"] is True
    assert hardware["schema"] == "tierwiseai.hardware.v1"
    names = [(g["llama_device"], g["pci_id"]) for g in hardware["gpus"]]
    assert names == [
        ("CUDA0", "0000:01:00.0"),
        ("ROCm0", "0000:41:00.0"),
        ("ROCm1", "0000:c1:00.0"),
    ]
    assert hardware["ram"]["channels_populated"] == 8
    assert hardware["ram"]["verified"] is True
    assert len(hardware["nvme"]) == 2
    assert hardware["gpus"][1]["gtt_used_bytes"] == 0
    assert hardware["fingerprint"] == fingerprint(hardware)
    again = probe_mock()
    assert again["fingerprint"] == hardware["fingerprint"]


def test_gen_from_speed():
    assert gen_from_speed("16.0 GT/s") == 4
    assert gen_from_speed("32.0 GT/s") == 5


def test_live_probe_degrades_when_tools_are_missing():
    def fail(argv):
        return 127, "", f"{argv[0]} not found"

    # assemble via probe_live's runner. psutil may still report RAM on this machine.
    hardware = probe_live(run=fail)
    assert hardware["probe"] == "live"
    assert hardware["mock"] is False
    assert isinstance(hardware["warnings"], list)
    assert hardware["warnings"]
    json.dumps(hardware)


def test_assemble_empty_snapshot():
    hardware = assemble({}, mock=False)
    assert hardware["gpus"] == []
    assert hardware["ram"]["verified"] is False
