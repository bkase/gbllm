#!/usr/bin/env python3
"""Colab / remote GPU training runner for ``gbtrain_torch``.

Packages ``training/``, uploads code + dataset + vocab (+ optional teacher
checkpoint) to a named ``colab`` session (e.g. ``--gpu G4`` RTX PRO 6000 96 GB,
``H100``, or ``A100``), installs Python deps without touching Apple MLX,
launches teacher or student training in the background, streams logs
resiliently across transient disconnects, periodically syncs checkpoints to
local disk, and cleanly stops the Colab session on completion or error.

Example (dry run):
    python training/scripts/colab_train.py \\
        --mode student --session-name gb-moe-run1 --gpu G4 \\
        --dataset training/artifacts/ds_gk_1024 \\
        --vocab-json training/artifacts/gk_bpe_1024.json \\
        --teacher-dir training/artifacts/teacher_tx_d768 \\
        --local-out training/artifacts/student_moe_d192x16 \\
        --dry-run -- --steps 24000 --n-experts 16 --router-type ternary_norm
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

EXCLUDED_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    ".git",
    "artifacts",
    "build",
    "dist",
    "*.egg-info",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".DS_Store"}


def _should_exclude(rel_path: Path) -> bool:
    for part in rel_path.parts:
        if part in EXCLUDED_DIR_NAMES or part.endswith(".egg-info"):
            return True
    if rel_path.name in EXCLUDED_SUFFIXES or rel_path.suffix in EXCLUDED_SUFFIXES:
        return True
    return False


def package_training_dir(training_dir: str | Path, out_tar: str | Path) -> Path:
    """Create a clean gzipped tarball of ``training_dir`` excluding caches/artifacts."""
    src = Path(training_dir).resolve()
    out = Path(out_tar).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not src.is_dir():
        raise FileNotFoundError(f"training directory not found: {src}")

    with tarfile.open(out, "w:gz") as tf:
        for root, dirs, files in os.walk(src):
            root_path = Path(root)
            rel_root = root_path.relative_to(src)
            # Prune excluded directories in-place for fast walking.
            dirs[:] = sorted(
                d for d in dirs if not _should_exclude(rel_root / d)
            )
            for fname in sorted(files):
                fpath = root_path / fname
                rel = fpath.relative_to(src)
                if _should_exclude(rel):
                    continue
                tf.add(fpath, arcname=str(Path("training") / rel))
    return out


def build_remote_train_command(
    mode: str,
    remote_root: str,
    vocab_filename: str,
    has_teacher: bool,
    extra_args: list[str],
) -> str:
    """Construct the remote ``python3 -m gbtrain_torch.run_*`` command string."""
    module = (
        "gbtrain_torch.run_teacher"
        if mode == "teacher"
        else "gbtrain_torch.run_student"
    )
    cmd = [
        "python3",
        "-u",
        "-m",
        module,
        "--dataset",
        f"{remote_root}/dataset",
        "--vocab-json",
        f"{remote_root}/{vocab_filename}",
        "--out",
        f"{remote_root}/out",
    ]
    if mode == "student" and has_teacher:
        cmd.extend(["--teacher-dir", f"{remote_root}/teacher"])
    cmd.extend(extra_args)
    return " ".join(shlex.quote(c) for c in cmd)


class ColabRunner:
    """Thin resilient wrapper over the ``colab`` CLI."""

    def __init__(
        self,
        session_name: str,
        gpu: str,
        colab_bin: str = "colab",
        dry_run: bool = False,
        max_retries: int = 8,
    ) -> None:
        self.session_name = session_name
        self.gpu = gpu
        self.colab_bin = colab_bin
        self.dry_run = dry_run
        self.max_retries = max_retries

    def _run(
        self,
        args: list[str],
        *,
        check: bool = True,
        capture: bool = False,
        retries: int = 1,
    ) -> subprocess.CompletedProcess:
        full = [self.colab_bin, *args]
        if self.dry_run:
            print(f"[dry-run] {' '.join(shlex.quote(a) for a in full)}", flush=True)
            return subprocess.CompletedProcess(full, 0, stdout="", stderr="")

        last_err: Exception | None = None
        for attempt in range(1, max(1, retries) + 1):
            try:
                return subprocess.run(
                    full,
                    check=check,
                    text=True,
                    capture_output=capture,
                )
            except subprocess.CalledProcessError as exc:
                last_err = exc
                if attempt >= retries:
                    raise
                sleep_s = min(30.0, 2.0 ** (attempt - 1))
                print(
                    f"[colab] command failed (attempt {attempt}/{retries}), "
                    f"retrying in {sleep_s:.0f}s: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(sleep_s)
        assert last_err is not None
        raise last_err

    def start(self) -> None:
        self._run(
            ["start", "--name", self.session_name, "--gpu", self.gpu],
            retries=3,
        )

    def stop(self) -> None:
        self._run(
            ["stop", "--name", self.session_name],
            check=False,
            retries=2,
        )

    def upload(self, local_path: str | Path, remote_path: str) -> None:
        self._run(
            ["upload", "--name", self.session_name, str(local_path), remote_path],
            retries=3,
        )

    def download(self, remote_path: str, local_path: str | Path) -> None:
        Path(local_path).mkdir(parents=True, exist_ok=True)
        self._run(
            ["download", "--name", self.session_name, remote_path, str(local_path)],
            check=False,
            retries=2,
        )

    def exec(self, bash_cmd: str, *, capture: bool = False, retries: int = 1) -> str:
        res = self._run(
            ["exec", "--name", self.session_name, "--", "bash", "-lc", bash_cmd],
            capture=capture,
            retries=retries,
        )
        return res.stdout or ""


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run gbtrain_torch jobs on a remote Colab GPU")
    ap.add_argument("--mode", choices=("teacher", "student"), required=True)
    ap.add_argument("--session-name", required=True, help="Named Colab session")
    ap.add_argument(
        "--gpu",
        default="G4",
        choices=("G4", "H100", "A100", "L4", "T4"),
        help="Target Colab GPU tier (default: G4 RTX PRO 6000 96 GB)",
    )
    ap.add_argument(
        "--training-dir",
        default=str(Path(__file__).resolve().parents[1]),
        help="Path to local training/ directory",
    )
    ap.add_argument("--dataset", required=True, help="Local dataset dir (train.npy, val.npy, meta.json)")
    ap.add_argument("--vocab-json", required=True, help="Local BPE vocab JSON")
    ap.add_argument("--teacher-dir", default=None, help="Optional local teacher checkpoint dir (for student)")
    ap.add_argument("--local-out", required=True, help="Local dir to sync checkpoints & logs into")
    ap.add_argument("--remote-root", default="/content/gbllm_run", help="Remote workspace directory")
    ap.add_argument("--sync-interval", type=int, default=300, help="Seconds between artifact syncs")
    ap.add_argument("--poll-interval", type=int, default=10, help="Seconds between log tail polls")
    ap.add_argument("--colab-bin", default="colab", help="Path to colab CLI binary")
    ap.add_argument("--keep-alive", action="store_true", help="Do not stop Colab session on exit")
    ap.add_argument("--dry-run", action="store_true", help="Print plan and commands without running")
    ap.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Extra flags forwarded to gbtrain_torch.run_teacher / run_student (prefix with --)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    extra = list(args.extra_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    dataset_dir = Path(args.dataset).resolve()
    vocab_path = Path(args.vocab_json).resolve()
    local_out = Path(args.local_out).resolve()
    local_out.mkdir(parents=True, exist_ok=True)
    remote = args.remote_root.rstrip("/")

    runner = ColabRunner(
        session_name=args.session_name,
        gpu=args.gpu,
        colab_bin=args.colab_bin,
        dry_run=args.dry_run,
    )

    with tempfile.TemporaryDirectory(prefix="gbtrain_pkg_") as tmpdir:
        tar_path = Path(tmpdir) / "training.tar.gz"
        package_training_dir(args.training_dir, tar_path)
        size_kb = tar_path.stat().st_size / 1024.0
        print(f"[colab] packaged {args.training_dir} -> {tar_path} ({size_kb:.1f} KiB)", flush=True)

        train_cmd = build_remote_train_command(
            mode=args.mode,
            remote_root=remote,
            vocab_filename=vocab_path.name,
            has_teacher=args.teacher_dir is not None,
            extra_args=extra,
        )

        started = False
        exit_code = 0
        try:
            print(f"[colab] starting session {args.session_name!r} on GPU {args.gpu}", flush=True)
            runner.start()
            started = True

            runner.exec(f"mkdir -p {shlex.quote(remote)}/dataset {shlex.quote(remote)}/out")
            runner.upload(tar_path, f"{remote}/training.tar.gz")
            runner.upload(vocab_path, f"{remote}/{vocab_path.name}")
            runner.upload(dataset_dir, f"{remote}/dataset")
            if args.teacher_dir:
                runner.exec(f"mkdir -p {shlex.quote(remote)}/teacher")
                runner.upload(Path(args.teacher_dir).resolve(), f"{remote}/teacher")

            # Unpack code and install lightweight runtime deps (skipping MLX on Linux CUDA).
            setup_cmd = (
                f"cd {shlex.quote(remote)} && "
                f"tar -xzf training.tar.gz && "
                f"python3 -m pip install -q --upgrade safetensors numpy && "
                f"nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
            )
            runner.exec(setup_cmd, retries=2)

            # Launch detached training job writing train.log + train.exit_code.
            launch_script = (
                f"cd {shlex.quote(remote)} && "
                f"rm -f train.exit_code && "
                f"cat <<'EOF' > run_job.sh\n"
                f"#!/usr/bin/env bash\n"
                f"set -uo pipefail\n"
                f"export PYTHONPATH={shlex.quote(remote)}/training:${{PYTHONPATH:-}}\n"
                f"export PYTHONUNBUFFERED=1\n"
                f"{train_cmd}\n"
                f"rc=$?\n"
                f"echo $rc > {shlex.quote(remote)}/train.exit_code\n"
                f"exit $rc\n"
                f"EOF\n"
                f"chmod +x run_job.sh && "
                f"nohup ./run_job.sh > {shlex.quote(remote)}/train.log 2>&1 < /dev/null & "
                f"echo $! > {shlex.quote(remote)}/train.pid"
            )
            runner.exec(launch_script, retries=2)
            print(f"[colab] launched remote {args.mode} job: {train_cmd}", flush=True)

            if args.dry_run:
                runner.download(f"{remote}/out", local_out)
                return 0

            # Resilient log streaming & periodic artifact sync loop.
            log_offset = 0
            last_sync = time.time()
            local_log = local_out / "train.log"

            while True:
                try:
                    chunk = runner.exec(
                        f"if [ -f {shlex.quote(remote)}/train.log ]; then "
                        f"tail -c +{log_offset + 1} {shlex.quote(remote)}/train.log; fi",
                        capture=True,
                        retries=3,
                    )
                    if chunk:
                        sys.stdout.write(chunk)
                        sys.stdout.flush()
                        with local_log.open("a", encoding="utf-8") as lf:
                            lf.write(chunk)
                        log_offset += len(chunk.encode("utf-8"))

                    status = runner.exec(
                        f"if [ -f {shlex.quote(remote)}/train.exit_code ]; then "
                        f"cat {shlex.quote(remote)}/train.exit_code; else echo RUNNING; fi",
                        capture=True,
                        retries=3,
                    ).strip()
                except Exception as exc:
                    print(
                        f"[colab] transient stream error (will retry): {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(args.poll_interval)
                    continue

                now = time.time()
                if now - last_sync >= args.sync_interval:
                    print(f"[colab] syncing checkpoints -> {local_out}", flush=True)
                    runner.download(f"{remote}/out", local_out)
                    last_sync = now

                if status != "RUNNING":
                    exit_code = int(status) if status.isdigit() else 1
                    print(f"[colab] remote job finished with exit_code={exit_code}", flush=True)
                    break

                time.sleep(args.poll_interval)

            # Final artifact & log download.
            print(f"[colab] downloading final artifacts -> {local_out}", flush=True)
            runner.download(f"{remote}/out", local_out)
            runner.download(f"{remote}/train.log", local_out)
        finally:
            if started and not args.keep_alive:
                print(f"[colab] stopping session {args.session_name!r}", flush=True)
                runner.stop()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
