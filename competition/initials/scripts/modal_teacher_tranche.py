"""Modal launcher for the first teacher-written training tranche."""

import json
import math
import sys
import time
import traceback
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import modal
from huggingface_hub import HfApi, InferenceClient

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/workspace")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition.initials.data.noise import stable_shuffle  # noqa: E402
from competition.initials.evaluation.jsonl import (  # noqa: E402
    canonical_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)
from competition.initials.scripts.modal_teacher_common import (  # noqa: E402
    DATA_CACHE,
    VOLUME_ROOT,
    compact_panel_payloads,
    copy_payload,
    deprioritize_modal_client_path,
    jsonl_payload,
    payload_list_hash,
    read_payload,
    teacher_image,
    teacher_volume,
    write_row,
)
from competition.initials.teacher.core import (  # noqa: E402
    H100_HOUR_USD,
    REPLY_PRIOR_SYSTEM,
    REPLY_PRIOR_SYSTEM_REPAIRED,
    TEACHER_MODEL_ID,
    TEACHER_REVISION,
    CapExceeded,
    CostCap,
    decontamination_reasons,
    encode_rendered_prompt,
    end_turn_token_id,
    file_info,
    load_excluded_dialogue_ids,
    panel_row_target,
    panel_target_index,
    render_chat_prompt,
    reply_prior_messages,
    seed_conversation,
    teacher_reply_problem,
    teacher_stop_token_ids,
    training_row_for_reply,
    validate_teacher_training_rows,
)
from competition.initials.teacher.gate import (  # noqa: E402
    GateVerdictRefused,
    checked_teacher_gate_verdict,
    validate_teacher_identity,
)
from competition.initials.teacher.hosted_style import (  # noqa: E402
    HOSTED_PROVIDER,
    validate_hosted_provider_info,
    validate_router_model_info,
)
from competition.initials.teacher.hosted_tranche import (  # noqa: E402
    HOSTED_TRANCHE_MAX_COST_USD,
    HOSTED_TRANCHE_RETRIES,
    HOSTED_TRANCHE_WORKERS,
    HostedCostCapExceeded,
    generate_hosted_tranche,
)
from competition.initials.teacher.selection import (  # noqa: E402
    collect_teacher_pools,
    ensure_teacher_source_files,
    generated_reply_quality_reason,
    prepare_teacher_pools,
    select_teacher_seeds,
    write_selection_debug,
)

app = modal.App("initials-teacher-tranche")
volume = teacher_volume()
image = teacher_image()
HOSTED_MAX_SECONDS = 2 * 60 * 60


def _json_object_payload(payload: dict[str, Any], name: str) -> dict[str, Any]:
    text = str(payload.get("text") or "")
    if not text and payload.get("remote_path"):
        path = Path(str(payload["remote_path"]))
        if not path.is_file():
            raise FileNotFoundError(f"{name} is not available on the run volume: {path}")
        text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{name} is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{name} must contain one JSON object")
    return value


def _checked_gate_verdict(payload: dict[str, Any]) -> dict[str, Any]:
    return checked_teacher_gate_verdict(
        _json_object_payload(payload, "teacher gate verdict"), TEACHER_MODEL_ID, TEACHER_REVISION
    )


def _panel_rows(payload: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    panels: dict[str, list[dict[str, Any]]] = {}
    for index, item in enumerate(payload.get("items", []), 1):
        rows = jsonl_payload(item, f"evaluation panel {index}")
        source_path = str(item.get("path") or item.get("remote_path") or f"panel-{index}")
        name = Path(source_path).stem or f"panel-{index}"
        if name in panels:
            name = f"{name}-{index}"
        extracted = []
        for row_index, row in enumerate(rows, 1):
            messages = row.get("messages") or []
            if row.get("target") is None and (not messages or messages[-1].get("role") != "assistant"):
                raise ValueError(f"{name}:{row_index}: panel row does not end in an assistant target")
            extracted.append({"target": panel_row_target(row)})
        panels[name] = extracted
    if not panels:
        raise ValueError("at least one evaluation panel is required")
    return panels


def _copy_panel_inputs(payload: dict[str, Any], input_dir: Path) -> list[dict[str, Any]]:
    copied = []
    for index, item in enumerate(payload.get("items", []), 1):
        source_path = str(item.get("path") or item.get("remote_path") or f"panel-{index}")
        name = Path(source_path).stem or f"panel-{index}"
        copied.append(copy_payload(item, input_dir / f"{index:02d}-{name}.jsonl"))
    return copied


def _render_seed_prompts(
    tokenizer: Any,
    seeds: list[Any],
    template_kwargs: dict[str, Any],
    system_text: str,
) -> list[dict[str, Any]]:
    rendered = []
    for seed in seeds:
        conversation = seed_conversation(seed)
        messages = reply_prior_messages(conversation, system_text)
        text = render_chat_prompt(tokenizer, messages, template_kwargs=template_kwargs)
        prompt_ids = encode_rendered_prompt(tokenizer, text)
        rendered.append(
            {
                "key": seed.key,
                "conversation": conversation,
                "rendered": text,
                "prompt_ids": prompt_ids,
                "prompt_sha256": sha256_text(text),
            }
        )
    return rendered


def _prompt_stats(rendered: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = [len(row["prompt_ids"]) for row in rendered]
    return {
        "rows": len(rendered),
        "prompt_tokens_min": min(lengths),
        "prompt_tokens_mean": sum(lengths) / len(lengths),
        "prompt_tokens_max": max(lengths),
    }


def _generation_prompt_batches(
    seeds: list[Any], rendered: list[dict[str, Any]], batch_size: int
) -> list[tuple[list[Any], list[dict[str, Any]]]]:
    batches = []
    for offset in range(0, len(seeds), batch_size):
        batches.append((seeds[offset : offset + batch_size], rendered[offset : offset + batch_size]))
    return batches


def _audit_sample(rows: list[dict[str, Any]], seed: int, count: int) -> list[dict[str, Any]]:
    indices = stable_shuffle(seed, list(range(len(rows))), "teacher-tranche-audit")[: min(count, len(rows))]
    return [rows[index] for index in indices]


def _prepare_tranche_inputs(
    gate_payload: dict[str, Any],
    exclude_payload: dict[str, Any],
    panels_payload: dict[str, Any],
    *,
    row_target: int,
    oversample: float,
    everyday_share: float,
    seed: int,
    download_sources: bool,
    selected_path: Path,
) -> dict[str, Any]:
    """Validate the gate and build the deterministic candidate rows shared by both routes."""
    validate_teacher_identity(TEACHER_MODEL_ID, TEACHER_REVISION)
    if row_target <= 0:
        raise ValueError("row_target must be positive")
    if oversample < 1.0:
        raise ValueError("oversample must be at least 1")
    gate_info = _checked_gate_verdict(gate_payload)
    system_text = REPLY_PRIOR_SYSTEM_REPAIRED if gate_info["prompt_repair"] else REPLY_PRIOR_SYSTEM
    excluded = load_excluded_dialogue_ids(exclude_payload.get("text", ""))
    if not excluded and exclude_payload.get("remote_path"):
        exclude_path = Path(str(exclude_payload["remote_path"]))
        if not exclude_path.is_file():
            raise FileNotFoundError(f"excluded-dialogue file is missing on the run volume: {exclude_path}")
        excluded = load_excluded_dialogue_ids(exclude_path.read_text(encoding="utf-8"))
    if not excluded:
        raise ValueError("excluded-dialogue input is empty; refusing to risk held-out dialogue leakage")

    lock_path = Path("/workspace/competition/initials/data/sources.lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    raw_dir = DATA_CACHE / "raw"
    source_check = ensure_teacher_source_files(lock, raw_dir, download_missing=download_sources)
    pools, collect_stats = collect_teacher_pools(lock, raw_dir, seed)
    prepared, prepare_stats = prepare_teacher_pools(pools, seed)
    attempt_target = math.ceil(row_target * oversample)
    seeds, selection_stats = select_teacher_seeds(
        prepared,
        seed=seed,
        total_rows=attempt_target,
        everyday_share=everyday_share,
        excluded_dialogue_ids=excluded,
    )
    if not seeds:
        raise RuntimeError("dialogue selection produced zero candidate rows")
    selection_info = write_selection_debug(selected_path, seeds)
    panels = _panel_rows(panels_payload)
    panel_index = panel_target_index(panels)
    panel_counts = {name: len(rows) for name, rows in sorted(panels.items())}
    return {
        "gate_info": gate_info,
        "prompt_repair": bool(gate_info["prompt_repair"]),
        "system_text": system_text,
        "excluded": excluded,
        "lock_path": lock_path,
        "source_check": source_check,
        "collect_stats": collect_stats,
        "prepare_stats": prepare_stats,
        "seeds": seeds,
        "selection_stats": selection_stats,
        "selection_info": selection_info,
        "panels": panels,
        "panel_index": panel_index,
        "panel_counts": panel_counts,
    }


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 60 * 60)
def teacher_tranche(
    gate_payload: dict[str, Any],
    exclude_payload: dict[str, Any],
    panels_payload: dict[str, Any],
    *,
    run_name: str,
    trust_remote_code: bool,
    template_kwargs_json: str,
    seed: int,
    row_target: int,
    oversample: float,
    everyday_share: float,
    batch_size: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    max_model_len: int,
    gpu_memory_utilization: float,
    max_seconds: float,
    max_cost_usd: float,
    download_sources: bool,
    audit_rows: int,
) -> dict[str, Any]:
    deprioritize_modal_client_path()
    started = time.monotonic()
    cap = CostCap(max_seconds=max_seconds, max_cost_usd=max_cost_usd)
    output_dir = VOLUME_ROOT / "teacher-tranche" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    input_dir = output_dir / "inputs"
    rows_path = output_dir / "teacher-tranche.jsonl"
    audit_path = output_dir / "audit-100.jsonl"
    attempts_path = output_dir / "generation-attempts.jsonl"
    selected_path = output_dir / "selected-seeds.jsonl"
    manifest_path = output_dir / "MANIFEST.json"
    error = None
    manifest: dict[str, Any] = {
        "schema": 1,
        "run_name": run_name,
        "status": "running",
        "model": {"id": TEACHER_MODEL_ID, "revision": TEACHER_REVISION, "trust_remote_code": trust_remote_code},
        "created_unix": time.time(),
    }
    try:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        prepared_inputs = _prepare_tranche_inputs(
            gate_payload,
            exclude_payload,
            panels_payload,
            row_target=row_target,
            oversample=oversample,
            everyday_share=everyday_share,
            seed=seed,
            download_sources=download_sources,
            selected_path=selected_path,
        )
        gate_info = prepared_inputs["gate_info"]
        system_text = prepared_inputs["system_text"]
        excluded = prepared_inputs["excluded"]
        lock_path = prepared_inputs["lock_path"]
        source_check = prepared_inputs["source_check"]
        collect_stats = prepared_inputs["collect_stats"]
        prepare_stats = prepared_inputs["prepare_stats"]
        seeds = prepared_inputs["seeds"]
        selection_stats = prepared_inputs["selection_stats"]
        selection_info = prepared_inputs["selection_info"]
        panel_index = prepared_inputs["panel_index"]
        panel_counts = prepared_inputs["panel_counts"]
        cap.check("after dialogue selection")
        template_kwargs = json.loads(template_kwargs_json or "{}")
        if not isinstance(template_kwargs, dict):
            raise ValueError("template_kwargs_json must decode to an object")

        from transformers import AutoTokenizer  # noqa: PLC0415
        from vllm import LLM, SamplingParams, TokensPrompt  # noqa: PLC0415

        tokenizer = AutoTokenizer.from_pretrained(
            TEACHER_MODEL_ID, revision=TEACHER_REVISION, trust_remote_code=trust_remote_code
        )
        end_token_id = end_turn_token_id(tokenizer)
        rendered = _render_seed_prompts(tokenizer, seeds, template_kwargs, system_text)
        prompt_stats = _prompt_stats(rendered)
        stop_ids = teacher_stop_token_ids(tokenizer)
        cap.check("before teacher engine load")
        engine_kwargs = {
            "model": TEACHER_MODEL_ID,
            "tokenizer": TEACHER_MODEL_ID,
            "revision": TEACHER_REVISION,
            "tokenizer_revision": TEACHER_REVISION,
            "trust_remote_code": trust_remote_code,
            "dtype": "bfloat16",
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enable_prefix_caching": True,
            "enforce_eager": True,
            "generation_config": "vllm",
            "language_model_only": True,
            "seed": seed,
        }
        llm = LLM(**{key: value for key, value in engine_kwargs.items() if value is not None})

        accepted_rows: list[dict[str, Any]] = []
        attempt_rows = 0
        generated_tokens = 0
        prompt_tokens = 0
        quality_counts: Counter = Counter()
        contamination_counts: Counter = Counter()
        finish_counts: Counter = Counter()
        generation_started = time.monotonic()
        try:
            with open(attempts_path, "w", encoding="utf-8") as attempts_handle:
                for batch_index, (seed_batch, rendered_batch) in enumerate(
                    _generation_prompt_batches(seeds, rendered, batch_size), 1
                ):
                    if len(accepted_rows) >= row_target:
                        break
                    cap.check(f"before generation batch {batch_index}")
                    prompts = [TokensPrompt(prompt_token_ids=row["prompt_ids"]) for row in rendered_batch]
                    sampling = SamplingParams(
                        n=1,
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_tokens,
                        seed=seed + batch_index,
                        stop_token_ids=stop_ids,
                        skip_special_tokens=False,
                    )
                    outputs = llm.generate(prompts, sampling)
                    cap.check(f"after generation batch {batch_index}")
                    for seed_row, rendered_row, output in zip(seed_batch, rendered_batch, outputs, strict=True):
                        if len(accepted_rows) >= row_target:
                            break
                        completion = output.outputs[0]
                        completion_ids = [int(token) for token in completion.token_ids]
                        generated_token_count = len(completion_ids)
                        while completion_ids and completion_ids[-1] in stop_ids:
                            completion_ids.pop()
                        try:
                            raw_text = tokenizer.decode(
                                completion_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                            )
                        except TypeError:
                            raw_text = tokenizer.decode(completion_ids, skip_special_tokens=False)
                        reply = " ".join(raw_text.strip().split())
                        generated_tokens += generated_token_count
                        prompt_tokens += len(rendered_row["prompt_ids"])
                        finish_counts[str(completion.finish_reason)] += 1
                        problems = []
                        format_problem = teacher_reply_problem(raw_text)
                        if format_problem:
                            problems.append(format_problem)
                        elif reply:
                            quality_problem = generated_reply_quality_reason(seed_row, reply)
                            if quality_problem:
                                problems.append(quality_problem)
                        contamination = decontamination_reasons(reply, seed_row.history, panel_index) if reply else []
                        for reason in contamination:
                            contamination_counts[reason] += 1
                        problems.extend(contamination)
                        accepted = not problems
                        attempt = {
                            "key": seed_row.key,
                            "source": seed_row.source,
                            "dialogue_id": seed_row.dialogue_id,
                            "turn_index": seed_row.turn_index,
                            "speaker_role": seed_row.speaker_role,
                            "prompt_sha256": rendered_row["prompt_sha256"],
                            "raw_text": raw_text,
                            "reply": reply,
                            "finish_reason": completion.finish_reason,
                            "completion_tokens": generated_token_count,
                            "accepted": accepted,
                            "drop_reasons": problems,
                        }
                        write_row(attempts_handle, attempt)
                        attempt_rows += 1
                        if not accepted:
                            for reason in problems:
                                quality_counts[reason] += 1
                            continue
                        accepted_rows.append(
                            training_row_for_reply(
                                seed_row,
                                reply,
                                row_index=len(accepted_rows) + 1,
                                model_id=TEACHER_MODEL_ID,
                                model_revision=TEACHER_REVISION,
                                decontamination=[],
                            )
                        )
                    if batch_index % 8 == 0 or len(accepted_rows) >= row_target:
                        volume.commit()
                    print(
                        f"tranche accepted={len(accepted_rows)}/{row_target} attempts={attempt_rows}/{len(seeds)} "
                        f"cap_remaining={cap.remaining():.1f}s",
                        flush=True,
                    )
        finally:
            del llm
        cap.check("before tranche output write")
        if not accepted_rows:
            raise RuntimeError("teacher generation produced no acceptable rows")
        validation = validate_teacher_training_rows(accepted_rows, excluded)
        write_jsonl(rows_path, accepted_rows)
        audit = _audit_sample(accepted_rows, seed, audit_rows)
        write_jsonl(audit_path, audit)
        volume.commit()
        generation_seconds = time.monotonic() - generation_started
        manifest.update(
            {
                "status": "complete" if len(accepted_rows) >= row_target else "partial",
                "input": {
                    "sources_lock": {"path": str(lock_path), "sha256": sha256_file(lock_path)},
                    "gate_verdict": copy_payload(gate_payload, input_dir / "teacher-gate-verdict.json"),
                    "gate": gate_info,
                    "excluded_dialogues": copy_payload(exclude_payload, input_dir / "exclude-dialogue-ids.txt"),
                    "evaluation_panels": _copy_panel_inputs(panels_payload, input_dir),
                    "evaluation_panel_rows": panel_counts,
                    "evaluation_panel_payloads_sha256": payload_list_hash(panels_payload),
                },
                "selection": {
                    **selection_stats,
                    "collection": collect_stats,
                    "preparation": prepare_stats,
                    "source_check": source_check,
                    "selected_file": selection_info,
                },
                "prompt": {
                    "template_kwargs": template_kwargs,
                    "system_sha256": sha256_text(system_text),
                    "prompt_repair": gate_info["prompt_repair"],
                    "end_token_id": end_token_id,
                    **prompt_stats,
                },
                "generation": {
                    "row_target": row_target,
                    "rows_written": len(accepted_rows),
                    "attempt_rows": attempt_rows,
                    "candidate_rows_selected": len(seeds),
                    "oversample": oversample,
                    "generated_tokens": generated_tokens,
                    "prompt_tokens": prompt_tokens,
                    "wall_seconds": generation_seconds,
                    "rows_per_hour": len(accepted_rows) / generation_seconds * 3600 if generation_seconds else 0.0,
                    "sampling": {
                        "n": 1,
                        "temperature": temperature,
                        "stop_token_ids": stop_ids,
                        "top_p": top_p,
                        "max_tokens": max_tokens,
                        "seed": seed,
                    },
                    "finish_reasons": dict(sorted(finish_counts.items())),
                    "drop_reasons": dict(sorted(quality_counts.items())),
                    "decontamination_drops": dict(sorted(contamination_counts.items())),
                },
                "validation": validation,
                "artifacts": {
                    "training_rows": file_info(rows_path),
                    "audit_sample": file_info(audit_path),
                    "generation_attempts": file_info(attempts_path),
                    "selected_seeds": selection_info,
                },
            }
        )
    except GateVerdictRefused as exc:
        error = {"type": "gate_refused", "message": str(exc)}
        manifest["status"] = "gate_refused"
    except CapExceeded as exc:
        error = {"type": "cap_exceeded", "message": str(exc)}
        manifest["status"] = "cap_exceeded"
    except Exception as exc:  # the manifest is the operator-facing failure record
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(limit=8)}
        manifest["status"] = "error"
    elapsed = time.monotonic() - started
    if rows_path.is_file() and "artifacts" not in manifest:
        manifest["artifacts"] = {"training_rows": file_info(rows_path)}
    if attempts_path.is_file():
        manifest.setdefault("artifacts", {})["generation_attempts"] = file_info(attempts_path)
    manifest["error"] = error
    manifest["cost"] = {
        **cap.snapshot(),
        "elapsed_seconds_including_output": elapsed,
        "estimated_cost_usd_including_output": elapsed * H100_HOUR_USD / 3600.0,
        "estimated_billed_seconds": math.ceil(elapsed),
    }
    write_json(manifest_path, manifest)
    volume.commit()
    print(canonical_json({"manifest": str(manifest_path), "status": manifest["status"]}), flush=True)
    return manifest


def _verified_hosted_client(timeout: float) -> InferenceClient:
    """Verify the Hub revision, provider mapping and router capabilities before any paid request."""
    validate_hosted_provider_info(
        HfApi().model_info(TEACHER_MODEL_ID, expand=["inferenceProviderMapping"]), HOSTED_PROVIDER
    )
    with urllib.request.urlopen("https://router.huggingface.co/v1/models", timeout=timeout) as response:
        validate_router_model_info(json.load(response), HOSTED_PROVIDER)
    return InferenceClient(provider=HOSTED_PROVIDER, timeout=timeout)


def _deadline_check(started: float, max_seconds: float) -> Any:
    def check(stage: str) -> None:
        elapsed = time.monotonic() - started
        if elapsed >= max_seconds:
            raise CapExceeded(f"hosted tranche time cap exceeded at {stage}: {elapsed:.1f}s of {max_seconds:.1f}s")

    return check


def _spend_document(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


@app.function(
    image=image,
    cpu=2.0,
    memory=4096,
    volumes={"/mnt/halo": volume},
    timeout=HOSTED_MAX_SECONDS + 300,
)
def teacher_tranche_hosted(
    gate_payload: dict[str, Any],
    exclude_payload: dict[str, Any],
    panels_payload: dict[str, Any],
    *,
    run_name: str,
    seed: int,
    row_target: int,
    oversample: float,
    everyday_share: float,
    max_seconds: float,
    max_cost_usd: float,
    concurrency: int,
    retries: int,
    backoff_seconds: float,
    request_timeout: float,
    download_sources: bool,
    audit_rows: int,
) -> dict[str, Any]:
    """Run the default bulk tranche through HF Inference Providers on a CPU worker."""
    deprioritize_modal_client_path()
    started = time.monotonic()
    output_dir = VOLUME_ROOT / "teacher-tranche" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    input_dir = output_dir / "inputs"
    rows_path = output_dir / "teacher-tranche.jsonl"
    audit_path = output_dir / "audit-100.jsonl"
    attempts_path = output_dir / "generation-attempts.jsonl"
    selected_path = output_dir / "selected-seeds.jsonl"
    spend_path = output_dir / "hosted-spend.json"
    manifest_path = output_dir / "MANIFEST.json"
    error = None
    hosted_generation: dict[str, Any] = {}
    manifest: dict[str, Any] = {
        "schema": 1,
        "run_name": run_name,
        "status": "running",
        "route": "hosted",
        "model": {"id": TEACHER_MODEL_ID, "revision": TEACHER_REVISION},
        "created_unix": time.time(),
    }
    try:
        validate_teacher_identity(TEACHER_MODEL_ID, TEACHER_REVISION)
        if max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        if concurrency <= 0:
            raise ValueError("concurrency must be positive")
        prepared_inputs = _prepare_tranche_inputs(
            gate_payload,
            exclude_payload,
            panels_payload,
            row_target=row_target,
            oversample=oversample,
            everyday_share=everyday_share,
            seed=seed,
            download_sources=download_sources,
            selected_path=selected_path,
        )
        gate_info = prepared_inputs["gate_info"]
        client = _verified_hosted_client(request_timeout)
        generation_started = time.monotonic()
        commits = {"count": 0}

        def commit_batch() -> None:
            commits["count"] += 1
            if commits["count"] == 1 or commits["count"] % 8 == 0:
                volume.commit()

        hosted_generation = generate_hosted_tranche(
            prepared_inputs["seeds"],
            client,
            output_dir,
            row_target=row_target,
            panel_index=prepared_inputs["panel_index"],
            excluded_dialogue_ids=prepared_inputs["excluded"],
            prompt_repair=prepared_inputs["prompt_repair"],
            seed=seed,
            max_cost_usd=max_cost_usd,
            max_workers=concurrency,
            retries=retries,
            backoff_seconds=backoff_seconds,
            deadline_check=_deadline_check(generation_started, max_seconds),
            batch_commit_hook=commit_batch,
        )
        volume.commit()
        rows = read_jsonl(rows_path)
        if not rows:
            raise RuntimeError("teacher generation produced no acceptable rows")
        validation = validate_teacher_training_rows(rows, prepared_inputs["excluded"])
        audit = _audit_sample(rows, seed, audit_rows)
        write_jsonl(audit_path, audit)
        volume.commit()
        generation_seconds = time.monotonic() - generation_started
        manifest.update(
            {
                "status": "complete" if len(rows) >= row_target else "partial",
                "input": {
                    "sources_lock": {
                        "path": str(prepared_inputs["lock_path"]),
                        "sha256": sha256_file(prepared_inputs["lock_path"]),
                    },
                    "gate_verdict": copy_payload(gate_payload, input_dir / "teacher-gate-verdict.json"),
                    "gate": gate_info,
                    "excluded_dialogues": copy_payload(exclude_payload, input_dir / "exclude-dialogue-ids.txt"),
                    "evaluation_panels": _copy_panel_inputs(panels_payload, input_dir),
                    "evaluation_panel_rows": prepared_inputs["panel_counts"],
                    "evaluation_panel_payloads_sha256": payload_list_hash(panels_payload),
                },
                "selection": {
                    **prepared_inputs["selection_stats"],
                    "collection": prepared_inputs["collect_stats"],
                    "preparation": prepared_inputs["prepare_stats"],
                    "source_check": prepared_inputs["source_check"],
                    "selected_file": prepared_inputs["selection_info"],
                },
                "prompt": {
                    "system_sha256": sha256_text(prepared_inputs["system_text"]),
                    "prompt_repair": gate_info["prompt_repair"],
                    "format": "openai-chat-messages",
                },
                "generation": {
                    **hosted_generation,
                    "oversample": oversample,
                    "wall_seconds": generation_seconds,
                    "rows_per_hour": len(rows) / generation_seconds * 3600 if generation_seconds else 0.0,
                },
                "validation": validation,
                "artifacts": {
                    "training_rows": file_info(rows_path),
                    "audit_sample": file_info(audit_path),
                    "generation_attempts": file_info(attempts_path),
                    "selected_seeds": prepared_inputs["selection_info"],
                    "hosted_spend": file_info(spend_path),
                },
            }
        )
    except GateVerdictRefused as exc:
        error = {"type": "gate_refused", "message": str(exc)}
        manifest["status"] = "gate_refused"
    except (CapExceeded, HostedCostCapExceeded) as exc:
        error = {"type": "cap_exceeded", "message": str(exc)}
        manifest["status"] = "cap_exceeded"
    except Exception as exc:  # the manifest is the operator-facing failure record
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(limit=8)}
        manifest["status"] = "error"
    elapsed = time.monotonic() - started
    if rows_path.is_file() and "artifacts" not in manifest:
        manifest["artifacts"] = {"training_rows": file_info(rows_path)}
    if attempts_path.is_file():
        manifest.setdefault("artifacts", {})["generation_attempts"] = file_info(attempts_path)
    if spend_path.is_file():
        manifest.setdefault("artifacts", {})["hosted_spend"] = file_info(spend_path)
    spend = hosted_generation.get("spend") or _spend_document(spend_path)
    manifest["error"] = error
    manifest["cost"] = {
        "elapsed_seconds_including_output": elapsed,
        "estimated_billed_seconds": math.ceil(elapsed),
        "billable_resource": "modal-cpu-plus-hf-inference-providers",
        "hf_provider_estimated_cost_usd": spend.get("estimated_cost_usd", 0.0),
        "hf_provider_max_cost_usd": max_cost_usd,
        "hf_provider_spend": spend,
    }
    write_json(manifest_path, manifest)
    volume.commit()
    print(canonical_json({"manifest": str(manifest_path), "status": manifest["status"]}), flush=True)
    return manifest


@app.local_entrypoint()
def main(
    gate_verdict: str,
    exclude_dialogue_ids: str,
    eval_panels: str,
    run_name: str = "teacher-tranche-v1",
    route: str = "hosted",
    trust_remote_code: bool = False,
    template_kwargs_json: str = "{}",
    seed: int = 42,
    row_target: int = 16_000,
    oversample: float = 1.10,
    everyday_share: float = 0.5,
    batch_size: int = 256,
    max_tokens: int = 80,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    max_seconds: float = 3000,
    max_cost_usd: float = 2.0,
    hosted_max_seconds: float = HOSTED_MAX_SECONDS,
    hosted_max_cost_usd: float = HOSTED_TRANCHE_MAX_COST_USD,
    hosted_concurrency: int = HOSTED_TRANCHE_WORKERS,
    hosted_retries: int = HOSTED_TRANCHE_RETRIES,
    hosted_backoff_seconds: float = 1.0,
    hosted_request_timeout: float = 120.0,
    download_sources: bool = False,
    audit_rows: int = 100,
) -> None:
    validate_teacher_identity(TEACHER_MODEL_ID, TEACHER_REVISION)
    if route not in {"hosted", "self-hosted"}:
        raise ValueError("--route must be hosted or self-hosted")
    gate_payload = read_payload(gate_verdict, "gate-verdict")
    exclude_payload = read_payload(exclude_dialogue_ids, "exclude-dialogue-ids")
    panels_payload = compact_panel_payloads(eval_panels)
    if route == "hosted":
        manifest = teacher_tranche_hosted.remote(
            gate_payload,
            exclude_payload,
            panels_payload,
            run_name=run_name,
            seed=seed,
            row_target=row_target,
            oversample=oversample,
            everyday_share=everyday_share,
            max_seconds=hosted_max_seconds,
            max_cost_usd=hosted_max_cost_usd,
            concurrency=hosted_concurrency,
            retries=hosted_retries,
            backoff_seconds=hosted_backoff_seconds,
            request_timeout=hosted_request_timeout,
            download_sources=download_sources,
            audit_rows=audit_rows,
        )
    else:
        manifest = teacher_tranche.remote(
            gate_payload,
            exclude_payload,
            panels_payload,
            run_name=run_name,
            trust_remote_code=trust_remote_code,
            template_kwargs_json=template_kwargs_json,
            seed=seed,
            row_target=row_target,
            oversample=oversample,
            everyday_share=everyday_share,
            batch_size=batch_size,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            max_seconds=max_seconds,
            max_cost_usd=max_cost_usd,
            download_sources=download_sources,
            audit_rows=audit_rows,
        )
    print(json.dumps({"status": manifest["status"], "cost": manifest["cost"]}, indent=2))
    if manifest["status"] in {"error", "cap_exceeded", "gate_refused"}:
        raise SystemExit(1)
