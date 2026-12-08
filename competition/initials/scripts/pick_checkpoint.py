"""Score saved checkpoints on the locked dev panel and rank them."""

# ruff: noqa: T201
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from competition.initials.evaluation.general import evaluate_general

REPO_ROOT = Path(__file__).resolve().parents[3]
METRIC = "exact_words@3"


def checkpoint_step(path: Path) -> int:
    try:
        return int(path.name.rsplit("-", 1)[1])
    except (IndexError, ValueError) as error:
        raise ValueError(f"checkpoint directory is not named checkpoint-N: {path}") from error


def find_checkpoints(root: Path) -> list[Path]:
    checkpoints = sorted(root.glob("checkpoint-*"), key=checkpoint_step)
    return [path for path in checkpoints if path.is_dir()]


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def score_checkpoint(args: argparse.Namespace, checkpoint: Path, dev_file: Path) -> dict:
    step = checkpoint_step(checkpoint)
    output_dir = args.work_dir / checkpoint.name
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "competition.initials.evaluation.run",
        "--model",
        str(checkpoint),
        "--seed",
        str(args.seed),
        "--split",
        "dev",
        "--input-file",
        str(dev_file),
        "--output-dir",
        str(output_dir),
        "--batch-size",
        str(args.batch_size),
        "--workers",
        str(args.workers),
        "--timeout",
        str(args.timeout),
    ]
    if args.max_items is not None:
        command += ["--max-items", str(args.max_items)]
    if args.endpoint:
        command += ["--endpoint", args.endpoint]
    if args.server_command:
        command += ["--server-command", args.server_command]
    if args.base_model:
        command += ["--base-model", args.base_model]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    print(f"scoring {checkpoint.name}", flush=True)
    result = subprocess.run(command, cwd=REPO_ROOT, env=env, text=True, capture_output=True)
    (output_dir / "pick.stdout.log").write_text(result.stdout, encoding="utf-8")
    (output_dir / "pick.stderr.log").write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{checkpoint} evaluation exited {result.returncode}; see {output_dir}/pick.stderr.log")
    summary_path = output_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metric = summary["scores"]["all"][METRIC]
    first = summary["scores"]["all"]["exact_words@1"]
    return {
        "checkpoint": str(checkpoint),
        "step": step,
        "summary_path": str(summary_path),
        "exact_words@1": {"hits": first["hits"], "rate": first["rate"]},
        METRIC: {"hits": metric["hits"], "rate": metric["rate"]},
    }


def rank_results(results: list[dict]) -> list[dict]:
    ranked = sorted(
        results,
        key=lambda row: (
            bool(row.get("general_rejected", False)),
            -row[METRIC]["rate"],
            -row[METRIC]["hits"],
            -row["exact_words@1"]["rate"],
            row["step"],
        ),
    )
    return [dict(row, rank=index) for index, row in enumerate(ranked, 1)]


def score_general_gate(args: argparse.Namespace, checkpoint: Path) -> dict:
    step = checkpoint_step(checkpoint)
    tuned_template = args.general_tuned_model or str(checkpoint)
    tuned_model = tuned_template.format(checkpoint=str(checkpoint), step=step)
    output_dir = args.work_dir / checkpoint.name / "general"
    namespace = argparse.Namespace(
        input=resolve_path(args.general_file),
        base_model=args.general_base_model or args.base_model,
        tuned_model=tuned_model,
        output_dir=output_dir,
        seed=args.seed,
        endpoint=args.general_endpoint or args.endpoint,
        workers=args.workers,
        timeout=args.timeout,
        max_tokens=args.general_max_tokens,
        max_items=args.general_max_items,
        fail_drop=args.general_fail_drop,
    )
    if not namespace.base_model:
        raise ValueError("--general-base-model or --base-model is required with --general-file")
    summary = evaluate_general(namespace)
    return {
        "general_summary_path": str(output_dir / "summary.json"),
        "general_max_drop_points": summary["max_drop_points"],
        "general_failing_categories": summary["failing_categories"],
        "general_passes": summary["passes"],
        "general_rejected": not summary["passes"],
    }


def write_summary(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")


def pick(args: argparse.Namespace) -> dict:
    root = resolve_path(args.checkpoint_root)
    dev_file = resolve_path(args.dev_file)
    checkpoints = find_checkpoints(root)
    if not checkpoints:
        raise ValueError(f"no checkpoint-* directories under {root}")
    if not dev_file.is_file():
        raise FileNotFoundError(f"dev panel not found: {dev_file}")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for checkpoint in checkpoints:
        result = score_checkpoint(args, checkpoint, dev_file)
        if args.general_file:
            result.update(score_general_gate(args, checkpoint))
        results.append(result)
    ranked = rank_results(results)
    payload = {
        "schema": 1,
        "metric": METRIC,
        "seed": args.seed,
        "dev_file": str(dev_file),
        "max_items": args.max_items,
        "checkpoints": ranked,
        "best": next((row for row in ranked if not row.get("general_rejected", False)), None),
        "general_fail_drop": args.general_fail_drop if args.general_file else None,
    }
    write_summary(args.output, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Pick the best checkpoint on the locked dev panel")
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--dev-file", type=Path, default=Path("competition/initials/data/processed/dev.jsonl"))
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/initials-checkpoint-selection"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/initials-checkpoint-selection/summary.json"))
    parser.add_argument("--endpoint")
    parser.add_argument("--server-command")
    parser.add_argument("--base-model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-items", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--general-file", type=Path, help="optional held-out general-skills JSONL gate")
    parser.add_argument("--general-base-model", help="base model name for the general gate")
    parser.add_argument("--general-tuned-model", help="tuned model name or template with {checkpoint} and {step}")
    parser.add_argument("--general-endpoint", help="endpoint for the general gate; defaults to --endpoint")
    parser.add_argument("--general-max-items", type=int)
    parser.add_argument("--general-max-tokens", type=int, default=256)
    parser.add_argument("--general-fail-drop", type=float, default=2.0)
    args = parser.parse_args()
    summary = pick(args)
    best = summary["best"]
    if best is None:
        print("no checkpoint passed the general-skills gate")
        print(f"wrote {args.output}")
        raise SystemExit(1)
    print(
        "best={checkpoint} step={step} {metric}={hits} rate={rate:.4f}".format(
            checkpoint=best["checkpoint"],
            step=best["step"],
            metric=METRIC,
            hits=best[METRIC]["hits"],
            rate=best[METRIC]["rate"],
        )
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
