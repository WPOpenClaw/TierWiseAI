"""Publish local bench artifacts without weights, traces, or credentials."""

import json
from datetime import datetime, timezone
from pathlib import Path

from tierwiseai.cli import main as cli_main
from tierwiseai.publish import (
    MAX_PUBLISH_BYTES,
    PublishError,
    _records_from_disk,
    gpu_slug,
    main,
    publish_run,
    rejection_reason,
    render_runs_index,
    run_folder_name,
    run_gpu_slug,
)

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "2026-12-10_1545_rtx3060-laptop-6gb"


def _payload(**meta_extra):
    meta = {
        "generated_at": "2026-12-10T15:45:00Z",
        "gpus": [
            {
                "name": "NVIDIA GeForce RTX 3060 Laptop GPU",
                "vram_mib": 6144,
            }
        ],
        "prompts": ["physics", "code"],
    }
    meta.update(meta_extra)
    return {
        "meta": meta,
        "rows": [
            {"model": r"E:\TierWise\models\olmoe-1b-7b-0924-q4_k_m.gguf", "prompt_name": "physics"},
            {"model": "Qwen3-30B-A3B-Q4_K_M.gguf", "prompt_name": "code"},
        ],
    }


def _write_results(root: Path, payload: dict | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "RESULTS.json").write_text(
        json.dumps(payload if payload is not None else _payload()),
        encoding="utf-8",
    )
    (root / "RESULTS.md").write_text("# bench\n", encoding="utf-8")
    (root / "gpu-telemetry.csv").write_text("timestamp,power.draw\n", encoding="utf-8")
    (root / "profile-qwen-physics.json").write_text('{"layers": []}\n', encoding="utf-8")
    (root / "heatmap.json").write_text('{"physics": {"expert_1": 80}}\n', encoding="utf-8")
    (root / "heatmap-physics.json").write_text('{"physics": {"expert_1": 80}}\n', encoding="utf-8")
    (root / "heatmap-plan-physics.json").write_text('{"argv": ["llama"]}\n', encoding="utf-8")
    (root / "weights.gguf").write_bytes(b"GGUF")
    (root / "model.bin").write_bytes(b"bin")
    (root / "trace.mct1").write_bytes(b"mct1")
    (root / "model.gguf.json").write_text("{}", encoding="utf-8")
    (root / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
    (root / "credentials.json").write_text("{}\n", encoding="utf-8")
    nested = root / "heatmap-capture" / "qwen"
    nested.mkdir(parents=True, exist_ok=True)
    (nested / "trace.mct1").write_bytes(b"raw-trace")
    huge = root / "profile-huge.json"
    with huge.open("wb") as handle:
        handle.seek(MAX_PUBLISH_BYTES)
        handle.write(b"x")


def test_gpu_slug_normalizes_the_laptop_3060_name():
    assert gpu_slug("NVIDIA GeForce RTX 3060 Laptop GPU", 6144) == "rtx3060-laptop-6gb"
    assert gpu_slug("RTX 3060 Laptop 6GB") == "rtx3060-laptop-6gb"
    assert gpu_slug("rtx3060-laptop-6gb") == "rtx3060-laptop-6gb"
    assert gpu_slug("RTX 4090", 24576) == "rtx4090-24gb"
    assert gpu_slug("NVIDIA GPU") == "unknown-gpu"
    assert gpu_slug("") == "unknown-gpu"
    assert (
        run_gpu_slug(
            {
                "gpus": [
                    {"name": "NVIDIA GeForce RTX 4080 Super", "vram_mib": 16384},
                    {"name": "AMD Radeon RX 7900 XTX", "vram_mib": 24576},
                ]
            }
        )
        == "rtx4080-super-16gb+rx7900-xtx-24gb"
    )


def test_run_folder_uses_meta_gpu_or_gpus_and_falls_back():
    payload = _payload()
    assert run_folder_name(payload) == RUN_ID
    string_gpu = _payload(gpu="NVIDIA GeForce RTX 3060 Laptop GPU", vram_mib=6144)
    string_gpu["meta"].pop("gpus")
    assert run_folder_name(string_gpu) == RUN_ID
    now = datetime(2026, 12, 10, 15, 45, tzinfo=timezone.utc)
    assert run_folder_name({"meta": {}}, now=now) == "2026-12-10_1545_unknown-gpu"
    assert (
        run_folder_name({"meta": {"generated_at": "not-a-date"}}, now=now)
        == "2026-12-10_1545_unknown-gpu"
    )
    offset = _payload(generated_at="2026-12-10T10:45:00-05:00")
    assert run_folder_name(offset) == RUN_ID


def test_rejection_reason_blocks_weights_traces_credentials_and_size(tmp_path: Path):
    gguf = tmp_path / "weights.gguf"
    gguf.write_bytes(b"x")
    mct1 = tmp_path / "trace.mct1"
    mct1.write_bytes(b"x")
    binary = tmp_path / "model.bin"
    binary.write_bytes(b"x")
    env = tmp_path / ".env"
    env.write_text("a=b\n", encoding="utf-8")
    creds = tmp_path / "credentials.json"
    creds.write_text("{}\n", encoding="utf-8")
    pem = tmp_path / "token.pem"
    pem.write_text("pem\n", encoding="utf-8")
    small = tmp_path / "profile-ok.json"
    small.write_text("{}\n", encoding="utf-8")
    assert rejection_reason(gguf) == "gguf"
    assert rejection_reason(mct1) == "mct1"
    assert rejection_reason(binary) == "bin"
    assert rejection_reason(env) == "env"
    assert rejection_reason(creds) == "credential"
    assert rejection_reason(pem) == "credential"
    assert rejection_reason(small) is None
    assert rejection_reason(small, size=MAX_PUBLISH_BYTES) is None
    assert rejection_reason(small, size=MAX_PUBLISH_BYTES + 1) == "too-large"
    disguised = tmp_path / "model.gguf.json"
    disguised.write_text("{}", encoding="utf-8")
    assert rejection_reason(disguised) == "gguf"


def test_publish_stages_safe_artifacts_and_refreshes_the_index(tmp_path: Path):
    results = tmp_path / "results"
    repo = tmp_path / "repo"
    _write_results(results)
    staged = publish_run(results, repo)
    dest = repo / "benchmarks" / "runs" / RUN_ID
    assert staged.run_id == RUN_ID
    assert staged.dest == dest
    copied = {path.name for path in dest.iterdir() if path.is_file()}
    assert copied == {
        "RESULTS.json",
        "RESULTS.md",
        "gpu-telemetry.csv",
        "profile-qwen-physics.json",
        "heatmap.json",
        "heatmap-physics.json",
    }
    assert not list(dest.rglob("*.gguf"))
    assert not list(dest.rglob("*.mct1"))
    assert not list(dest.rglob("*.bin"))
    assert not (dest / ".env").exists()
    assert not (dest / "credentials.json").exists()
    assert not (dest / "heatmap-plan-physics.json").exists()
    assert not (dest / "profile-huge.json").exists()
    skipped = dict(staged.skipped)
    assert skipped["weights.gguf"] == "gguf"
    assert skipped["trace.mct1"] == "mct1"
    assert skipped["model.bin"] == "bin"
    assert skipped[".env"] == "env"
    assert skipped["credentials.json"] == "credential"
    assert skipped["profile-huge.json"] == "too-large"
    assert skipped["model.gguf.json"] == "gguf"
    text = (repo / "benchmarks" / "runs" / "README.md").read_text(encoding="utf-8")
    assert text == staged.readme
    assert "No runs published yet." not in text
    assert f"[`{RUN_ID}`]({RUN_ID}/)" in text
    assert f"[RESULTS.md]({RUN_ID}/RESULTS.md)" in text
    assert f"[RESULTS.json]({RUN_ID}/RESULTS.json)" in text
    assert "2026-12-10 15:45 UTC" in text
    assert "NVIDIA GeForce RTX 3060 Laptop GPU (6 GB)" in text
    assert "olmoe-1b-7b-0924-q4_k_m.gguf" in text
    assert "Qwen3-30B-A3B-Q4_K_M.gguf" in text
    assert "physics, code" in text
    assert (dest / "RESULTS.json").read_bytes() == (results / "RESULTS.json").read_bytes()


def test_index_is_newest_first_and_idempotent(tmp_path: Path):
    results = tmp_path / "results"
    repo = tmp_path / "repo"
    older = _payload(generated_at="2026-12-09T09:00:00Z")
    _write_results(results, older)
    publish_run(results, repo)
    _write_results(results, _payload())
    second = publish_run(results, repo)
    readme = (repo / "benchmarks" / "runs" / "README.md").read_text(encoding="utf-8")
    assert readme == second.readme
    older_id = "2026-12-09_0900_rtx3060-laptop-6gb"
    assert readme.index(RUN_ID) < readme.index(older_id)
    again = publish_run(results, repo)
    assert again.readme == readme
    assert again.readme.count(RUN_ID) == readme.count(RUN_ID)
    assert readme.count(f"[`{RUN_ID}`]") == 1
    assert readme.count(f"[`{older_id}`]") == 1
    assert (repo / "benchmarks" / "runs" / older_id / "RESULTS.json").is_file()


def test_dry_run_writes_nothing_and_matches_the_index(tmp_path: Path):
    results = tmp_path / "results"
    repo = tmp_path / "repo"
    _write_results(results)
    preview = publish_run(results, repo, dry_run=True)
    assert preview.dry_run is True
    assert preview.run_id == RUN_ID
    assert "heatmap-physics.json" in preview.copied
    assert "weights.gguf" not in preview.copied
    assert not (repo / "benchmarks").exists()
    real = publish_run(results, repo)
    assert real.readme == preview.readme


def test_cli_dry_run_and_missing_results(tmp_path: Path, capsys):
    results = tmp_path / "results"
    repo = tmp_path / "repo"
    _write_results(results)
    assert (
        main(["--results", str(results), "--repo", str(repo), "--dry-run"])
        == 0
    )
    captured = capsys.readouterr()
    assert f"RUN_ID={RUN_ID}" in captured.out
    assert "would copy RESULTS.json" in captured.err
    assert "skipped weights.gguf (gguf)" in captured.err
    assert not (repo / "benchmarks").exists()
    assert cli_main(["publish-results", "--results", str(results), "--repo", str(repo), "--dry-run"]) == 0
    assert main(["--results", str(tmp_path / "missing"), "--repo", str(repo)]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["--results", str(empty), "--repo", str(repo)]) == 2


def test_checked_in_index_matches_the_renderer():
    assert "No runs published yet." in render_runs_index([])
    runs = ROOT / "benchmarks" / "runs"
    text = (runs / "README.md").read_text(encoding="utf-8")
    assert text == render_runs_index(_records_from_disk(runs))


def test_publish_scripts_are_opt_in_and_powershell_51():
    banned = __import__("re").compile(r"\?\?|(?<![\w.])&&(?![\w.])|(?<![\w.])\|\|(?![\w.])|\?\:")
    publish = (ROOT / "scripts" / "windows" / "publish-results.ps1").read_text(encoding="ascii")
    bench = (ROOT / "scripts" / "windows" / "bench.ps1").read_text(encoding="ascii")
    assert banned.search(publish) is None
    assert banned.search(bench) is None
    assert "E:\\TierWise" in publish
    assert "-RepoDir" in publish
    assert "-RepoUrl" in publish
    assert "https://github.com/WPOpenClaw/TierWiseAI.git" in publish
    assert 'Join-Path $Root "git-repo"' in publish
    assert "git clone" in publish
    assert "git fetch origin" in publish
    assert "git checkout main" in publish
    assert "git pull --ff-only origin main" in publish
    assert "is not a git checkout" in publish
    assert "-ResultsDir" in publish
    assert "-DryRun" in publish
    assert "-PushToMain" in publish
    assert "-Yes" in publish
    assert "benchmarks/runs" in publish
    assert "results: add $runId benchmark run" in publish
    assert "results/" in publish
    assert "gh pr create" in publish
    assert "compare/main..." in publish
    assert "?expand=1" in publish
    assert "checkout $origRef" in publish
    assert "-PublishResults" in bench
    assert "-NoPublishPrompt" in bench
    assert "Publish results to GitHub repo? [y/N]" in bench
    assert "publish-results.ps1" in bench
    assert "& $publishScript -Root $Root -Yes" in bench
    assert "UserInteractive" in bench
    assert "IsInputRedirected" in bench


def test_oversized_results_json_is_refused(tmp_path: Path):
    results = tmp_path / "results"
    results.mkdir()
    huge = results / "RESULTS.json"
    with huge.open("wb") as handle:
        handle.seek(MAX_PUBLISH_BYTES)
        handle.write(b"x")
    try:
        publish_run(results, tmp_path / "repo")
    except PublishError as exc:
        assert "too-large" in str(exc)
    else:
        raise AssertionError("expected PublishError")
