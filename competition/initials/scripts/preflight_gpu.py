"""Run the stage-B training checks in order on one GPU."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
TARGET_RE = re.compile(r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def fail(message: str) -> None:
    print(f"FAIL {message}", flush=True)
    raise SystemExit(1)


def passed(name: str, detail: str = "") -> None:
    suffix = f" {detail}" if detail else ""
    print(f"{name} PASS{suffix}", flush=True)


def reject_render_mismatch(output: str) -> None:
    if "generation prompt opens a reply" in output or "reply it renders for training opens" in output:
        fail("B10 render-mismatch-warning")


def thinking_payload_off(text: str) -> bool:
    return '"chat_template_kwargs"' in text and '"enable_thinking": False' in text


def run(command: list[str], cwd: Path, timeout: int | None = None) -> subprocess.CompletedProcess:
    print("run=" + " ".join(command), flush=True)
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, timeout=timeout)
    if result.stdout:
        print(result.stdout[-4000:], flush=True)
    if result.stderr:
        print(result.stderr[-4000:], file=sys.stderr, flush=True)
    if result.returncode:
        fail(f"command exited {result.returncode}: {' '.join(command)}")
    return result


def identity(args) -> None:
    import torch  # noqa: PLC0415 - GPU-only in the training image

    import halo  # noqa: PLC0415 - must resolve to the checkout under test

    commit = (
        subprocess.run(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True, capture_output=True).stdout.strip()
        or "unknown"
    )
    print(f"commit={commit}")
    print(f"halo_import={halo.__file__}")
    print(f"image_digest={args.image_digest}")
    if not torch.cuda.is_available():
        fail("B1 cuda-unavailable")
    print(f"gpu={torch.cuda.get_device_name(0)}")
    if not halo.__file__.startswith(str(args.repo)):
        fail(f"B1 halo-import-outside-checkout {halo.__file__}")
    if args.require_fix:
        check = subprocess.run(["git", "merge-base", "--is-ancestor", "f9a4e63d", "HEAD"], cwd=args.repo).returncode
        if check != 0:
            fail("B1 small-gemma-fix-missing")
    passed("B1")


def config_and_targets(args) -> None:
    data = yaml.safe_load(args.recipe.read_text())
    required = {
        "conversation_field": "messages",
        "train_on_completions_only": True,
        "assistant_message_template": "<|turn>model\n",
        "use_peft": True,
        "seed": 42,
        "attn_implementation": "sdpa",
        "packing": False,
    }
    wrong = [key for key, value in required.items() if data.get(key) != value]
    if wrong:
        fail(f"B2 config-values {wrong}")
    rank = data.get("lora_r")
    alpha = data.get("lora_alpha")
    rate = data.get("learning_rate")
    if not isinstance(rank, int) or not 1 <= rank <= 64:
        fail(f"B2 lora-rank {rank}")
    if not isinstance(alpha, int | float) or alpha <= 0:
        fail(f"B2 lora-alpha {alpha}")
    if not isinstance(rate, int | float) or rate <= 0:
        fail(f"B2 learning-rate {rate}")
    if (
        data.get("lora_target_modules")
        != r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    ):
        fail("B2 target-regex")
    parse = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from trl import SFTConfig; from halo.configs.parallelism_arguments import ParallelismArguments; from halo.configs.script_arguments import ModelArguments; from halo.configs.sft import SFTScriptArguments; from halo.entrypoints.script import parse_script_args; sys.argv=['sft.py',sys.argv[1],'--max_steps=1','--report_to=none']; print(parse_script_args(SFTScriptArguments,SFTConfig,ModelArguments,ParallelismArguments)[0])",
            str(args.recipe),
        ],
        cwd=args.repo,
        text=True,
        capture_output=True,
    )
    if parse.returncode:
        print(parse.stderr[-3000:], file=sys.stderr)
        fail("B2 config-parse")
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import torch
from transformers import AutoConfig, AutoModelForImageTextToText
from accelerate import init_empty_weights
c=AutoConfig.from_pretrained({MODEL!r}, revision={REVISION!r})
with init_empty_weights():
    m=AutoModelForImageTextToText.from_config(c)
names=[n for n,_ in m.named_modules()]
print('\\n'.join(names))
""",
        ],
        cwd=args.repo,
        text=True,
        capture_output=True,
    )
    if probe.returncode:
        print(probe.stderr[-3000:], file=sys.stderr)
        fail("B2 module-probe")
    names = probe.stdout.splitlines()
    matched = sorted(name for name in names if TARGET_RE.fullmatch(name))
    kinds = {name.rsplit(".", 1)[-1] for name in matched}
    towers = [
        name
        for name in matched
        if ".vision_tower" in name or ".audio_tower" in name or ".multi_modal_projector" in name
    ]
    print(f"matched_modules={len(matched)}")
    print("matched_projections=" + ",".join(sorted(kinds)))
    print(f"vision_audio_matches={len(towers)}")
    for name in matched[:12]:
        print(f"matched_example={name}")
    if kinds != set(PROJECTIONS) or towers or not matched:
        fail("B2 target-match")
    passed("B2")


def write_overfit_data(args) -> Path:
    fixtures = args.repo / "competition/initials/tests/golden/fixtures.jsonl"
    rows = [json.loads(line) for line in fixtures.read_text().splitlines()[:16]]
    out = args.work_dir / "overfit-16.jsonl"
    out.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
    return out


def tune_recipe(args, data: Path) -> Path:
    cfg = yaml.safe_load(args.recipe.read_text())
    cfg["dataset"] = [str(data)]
    cfg["output_dir"] = str(args.work_dir / "overfit-output")
    cfg["max_steps"] = 30
    cfg.pop("num_train_epochs", None)
    cfg["per_device_train_batch_size"] = 4
    cfg["gradient_accumulation_steps"] = 1
    cfg["save_steps"] = 10
    cfg["save_total_limit"] = 2
    cfg["eval_strategy"] = "no"
    cfg["report_to"] = "none"
    out = args.work_dir / "overfit.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def train_overfit(args) -> Path:
    data = write_overfit_data(args)
    recipe = tune_recipe(args, data)
    before = time.time()
    result = run(["python", "scripts/training/sft.py", str(recipe)], args.repo)
    reject_render_mismatch(result.stdout + result.stderr)
    (args.work_dir / "train-seconds.txt").write_text(f"{time.time() - before:.3f}\n")
    output = Path(yaml.safe_load(recipe.read_text())["output_dir"])
    candidates = sorted(output.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
    adapter = candidates[-1] if candidates else output
    if not (adapter / "adapter_config.json").exists() and not (output / "adapter_config.json").exists():
        fail("B4 no-adapter-checkpoint")
    return adapter if (adapter / "adapter_config.json").exists() else output


def greedy_outputs(args, adapter: Path | None, merged: Path | None, tag: str) -> list[str]:
    code = args.repo / "competition/initials/scripts/_generate_greedy.py"
    rows = args.work_dir / "overfit-16.jsonl"
    out = args.work_dir / f"greedy-{tag}.json"
    command = [sys.executable, str(code), "--rows", str(rows), "--output", str(out)]
    if adapter:
        command += ["--adapter", str(adapter)]
    if merged:
        command += ["--model", str(merged)]
    run(command, args.repo)
    return [item["output"] for item in json.loads(out.read_text())]


def overfit_check(args) -> Path:
    adapter = train_overfit(args)
    passed("B10", "no-render-mismatch-warning")
    outputs = greedy_outputs(args, adapter=adapter, merged=None, tag="adapter")
    rows = [json.loads(line) for line in (args.work_dir / "overfit-16.jsonl").read_text().splitlines()]
    targets = [row["messages"][-1]["content"].strip() for row in rows]
    hits = sum(
        output.strip().startswith(target) or target in output for output, target in zip(outputs, targets, strict=False)
    )
    print(f"overfit_recovered={hits}/16")
    if hits < 14:
        fail(f"B4 overfit {hits}/16")
    passed("B4", f"recovered={hits}/16")
    return adapter


def save_reload_merge(args, adapter: Path) -> Path:
    first = greedy_outputs(args, adapter=adapter, merged=None, tag="reload-a")
    second = greedy_outputs(args, adapter=adapter, merged=None, tag="reload-b")
    if first != second:
        fail("B5 reload-nondeterministic")
    merged = args.work_dir / "merged"
    run(["bash", "competition/initials/export/merge.sh", str(adapter), str(merged)], args.repo)
    third = greedy_outputs(args, adapter=None, merged=merged, tag="merged-hf")
    if first != third:
        same = sum(a == b for a, b in zip(first, third, strict=False))
        for index, (a, b) in enumerate(zip(first, third, strict=False)):
            if a != b:
                print(f"merged_diff row={index} adapter={a!r} merged={b!r}", flush=True)
        fail(f"B5 merged-output-diff {same}/{len(first)} identical")
    print(f"greedy_outputs_identical={len(first)}/{len(first)}")
    passed("B5")
    return merged


def vllm_check(args, adapter: Path, merged: Path) -> None:
    if shutil.which("vllm") is None:
        fail("B6 vllm-not-installed-in-this-image")
    rows = [json.loads(line) for line in (args.work_dir / "overfit-16.jsonl").read_text().splitlines()]
    prompts = [row["messages"][:-1] for row in rows]
    results = {}
    modes = [
        ("base", MODEL, []),
        ("lora", MODEL, ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"adapter={adapter}"]),
        ("merged", str(merged), []),
    ]
    port = 18320
    for name, model, extra in modes:
        log = open(args.work_dir / f"vllm-{name}.log", "w")  # noqa: SIM115 - closed after the server stops
        proc = subprocess.Popen(
            [
                "vllm",
                "serve",
                model,
                "--revision",
                REVISION,
                "--port",
                str(port),
                "--gpu-memory-utilization",
                "0.75",
                *extra,
            ],
            cwd=args.repo,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.time() + 900
            while time.time() < deadline:
                if proc.poll() is not None:
                    fail(f"B6 vllm-{name}-exited")
                try:
                    if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                        break
                except Exception:
                    time.sleep(3)
            else:
                fail(f"B6 vllm-{name}-timeout")
            outputs = []
            for messages in prompts:
                payload = {
                    "model": "adapter" if name == "lora" else model,
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": 40,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                request = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                if payload["chat_template_kwargs"].get("enable_thinking") is not False:
                    fail("B11 vllm-thinking-enabled")
                data = json.load(urllib.request.urlopen(request, timeout=60))
                outputs.append(data["choices"][0]["message"]["content"])
            if any("<|think|>" in output or "<think>" in output for output in outputs):
                fail(f"B11 vllm-thinking-visible-{name}")
            results[name] = outputs
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
    same = sum(a == b for a, b in zip(results["lora"], results["merged"], strict=False))
    print(f"vllm_lora_eq_merged={same}/16")
    if same != 16:
        fail(f"B6b vllm-parity {same}/16")
    passed("B6")
    passed("B6b")


def thinking_off_check(args) -> None:
    cfg = yaml.safe_load(args.recipe.read_text())
    if cfg.get("interleaved_thinking", False) is not False:
        fail("B11 training-interleaved-thinking")
    from transformers import AutoTokenizer  # noqa: PLC0415 - the GPU image carries transformers

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    row = json.loads((args.work_dir / "overfit-16.jsonl").read_text().splitlines()[0])
    messages = row["messages"]
    default_render = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    off_render = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    if default_render != off_render or "<|think|>" in default_render:
        fail("B11 training-thinking-render")
    checked = []
    for relative in (
        "competition/initials/evaluation/run.py",
        "competition/initials/evaluation/general.py",
        "competition/initials/integrations/fewkeys/initials_client.py",
        "competition/initials/export/parity.py",
    ):
        text = (args.repo / relative).read_text(encoding="utf-8")
        if not thinking_payload_off(text):
            fail(f"B11 thinking-payload-missing {relative}")
        checked.append(relative.rsplit("/", 1)[-1])
    passed("B11", "thinking-off " + ",".join(checked))


def throughput_check(args) -> None:
    import torch  # noqa: PLC0415 - GPU-only in the training image

    train_seconds_file = args.work_dir / "train-seconds.txt"
    if not train_seconds_file.exists():
        fail("B8 missing-training-time")
    seconds = float(train_seconds_file.read_text().strip())
    rows = 16
    tokens_per_row = 80
    rate = rows * tokens_per_row * 30 / max(seconds, 0.001)
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    peak = torch.cuda.max_memory_allocated() / 2**30
    headroom = 100 * (total - peak) / total
    print(f"throughput_estimate_tokens_per_second={rate:.1f}")
    print(f"memory_peak_gib={peak:.1f} total_gib={total:.1f} headroom_percent={headroom:.1f}")
    if headroom < 20:
        fail(f"B8 memory-headroom {headroom:.1f}%")
    passed("B8", f"tokens/s={rate:.1f} headroom={headroom:.1f}%")


def labels_check(args) -> None:
    result = run(
        [
            sys.executable,
            "competition/initials/tests/golden/run_golden.py",
            "--details",
            str(args.work_dir / "golden-labels.json"),
        ],
        args.repo,
    )
    if "B3-CPU PASS" not in result.stdout:
        fail("B3 labels")
    details = json.loads((args.work_dir / "golden-labels.json").read_text())
    for item in details["labels"][:2]:
        print(f"decoded_labels[{item['id']}]={item['trained_text']!r}")
    passed("B3")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", type=Path, default=Path("competition/initials/recipes/pilot.yaml"))
    parser.add_argument("--data", type=Path, default=Path("/tmp/initials-data/processed/pilot-5k.jsonl"))
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/initials-preflight"))
    parser.add_argument("--image-digest", default=os.environ.get("INITIALS_IMAGE_DIGEST", "unknown"))
    parser.add_argument("--require-fix", action="store_true")
    parser.add_argument(
        "--stage",
        choices=("all", "train", "serve"),
        default="all",
        help="train runs every check except vLLM; serve runs the vLLM check on the train stage's saved outputs",
    )
    args = parser.parse_args()
    args.repo = Path(__file__).resolve().parents[3]
    args.recipe = (args.repo / args.recipe).resolve() if not args.recipe.is_absolute() else args.recipe
    args.work_dir.mkdir(parents=True, exist_ok=True)

    artifacts = args.work_dir / "artifacts.json"
    if args.stage == "serve":
        saved = json.loads(artifacts.read_text())
        vllm_check(args, Path(saved["adapter"]), Path(saved["merged"]))
        print("PREFLIGHT SERVE PASS", flush=True)
        return 0

    # Preflight scratch lives on a persistent volume; start each training stage from a clean slate.
    for stale in ("overfit-output", "merged", "artifacts.json"):
        path = args.work_dir / stale
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()

    identity(args)
    config_and_targets(args)
    labels_check(args)
    adapter = overfit_check(args)
    merged = save_reload_merge(args, adapter)
    artifacts.write_text(json.dumps({"adapter": str(adapter), "merged": str(merged)}) + "\n")
    if args.stage == "all":
        vllm_check(args, adapter, merged)
    thinking_off_check(args)
    throughput_check(args)
    cfg = yaml.safe_load(args.recipe.read_text())
    if cfg.get("packing") is not False or cfg.get("padding_free") is not False:
        fail("B9 packing-enabled-before-unpacked-validation")
    passed("B9", "packing-disabled")
    print("PREFLIGHT TRAIN PASS" if args.stage == "train" else "PREFLIGHT PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
