import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from competition.initials.evaluation.decoding import draws_for_ranking, letters_match, visible_ranked_candidates
from competition.initials.evaluation.jsonl import sha256_file, sha256_text, write_json, write_jsonl
from competition.initials.evaluation.prospective import authorship_rows
from competition.initials.evaluation.rerank import candidates_from_draws, pool_for_item, rank_candidates
from competition.initials.evaluation.scoring import rank_draws, score_item
from competition.initials.evaluation.text_units import normalize_words
from competition.initials.scripts.analyze_prospective import BASE_MODEL, SEEDS, analyze, build_exposure_report

TRAINED_TAG = "friday-instruction-tail-checkpoint-1024"
CANDIDATE_TAG = "r10-stage3-ce-v1-checkpoint-1024"
FILTER_TAG_OPTIONS = "filter-draws128-temperature1-topp1-rank-seqlogprob"
REGEX_TAG_OPTIONS = "regex-draws128-temperature1-topp1-prompt-instructed"
TAIL_ADAPTER_CONFIG_SHA256 = "d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410"
TAIL_ADAPTER_WEIGHT_SHA256 = "7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560"
CANDIDATE_ADAPTER_CONFIG_SHA256 = "c" * 64
CANDIDATE_ADAPTER_WEIGHT_SHA256 = "b" * 64
TAIL_ADAPTER_PATH = "/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024"
CANDIDATE_ADAPTER_PATH = "/mnt/halo/stage3-ce/r10-stage3-ce-v1/checkpoint-1024"
RUN_NAME = "synthetic-reporting-run"
STAGED_COMMIT = "1" * 40
IMAGE_DIGEST = "sha256:" + "2" * 64


def adapter_identity(path, tag, config_sha256, weight_sha256):
    return {
        "path": path,
        "tag": tag,
        "config_sha256": config_sha256,
        "weight_file": "adapter_model.safetensors",
        "weight_sha256": weight_sha256,
    }


TAIL_ADAPTER = adapter_identity(TAIL_ADAPTER_PATH, TRAINED_TAG, TAIL_ADAPTER_CONFIG_SHA256, TAIL_ADAPTER_WEIGHT_SHA256)
CANDIDATE_ADAPTER = adapter_identity(
    CANDIDATE_ADAPTER_PATH, CANDIDATE_TAG, CANDIDATE_ADAPTER_CONFIG_SHA256, CANDIDATE_ADAPTER_WEIGHT_SHA256
)


def prompt_for_letters(letters):
    return f"Conversation so far: (none)\n\nLetters: {letters}"


def declared_sampler(seed):
    return {
        "draws": 128,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "seed": seed,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }


def declared_request(seed):
    return {
        "requests": 1,
        "batched": False,
        "batch_size": 128,
        "seed": seed,
        "requested_draws": 128,
        "temperature": 1.0,
        "top_p": 1.0,
        "thinking_off": True,
        "usage": {"prompt_tokens": 10, "completion_tokens": 128, "total_tokens": 138},
        "finish_reasons": ["stop"] * 128,
    }


def scored_item(row_id, letters, target, first_text=None, wording="new", near_duplicate=False, seed=42, group=None, pair=""):
    first = first_text or target
    draws = [first, target] + [f" filler draw {index}" for index in range(126)]
    group = group or row_id
    return {
        "id": row_id,
        "group": group,
        "pair": pair,
        "letters": letters,
        "wording": wording,
        "near_duplicate": near_duplicate,
        "prompt_sha256": sha256_text(prompt_for_letters(letters)),
        "target_sha256": sha256_text(target),
        "sampler": declared_sampler(seed),
        "draw_request": declared_request(seed),
        "draws": draws,
        "_target": target,
    }


def complete_scored_item(item, decode, rank):
    target = item.pop("_target")
    letters = item["letters"]
    draws = item["draws"]
    candidates = candidates_from_draws(draws, letters)
    if rank.startswith("seqlogprob"):
        normalized_positions = {}
        for raw_index, draw in enumerate(draws):
            draw_text = " ".join(draw.strip().split())
            if not draw_text or not letters_match(draw_text, letters):
                continue
            normalized_positions.setdefault(normalize_words(draw_text), raw_index)
        converted = []
        for position, candidate in enumerate(candidates):
            row = dict(candidate)
            row["first_draw"] = normalized_positions[normalize_words(row["text"])]
            row["seqlogprob"] = -0.25 - 0.01 * position
            row["sequence_count"] = int(row["count"])
            converted.append(row)
        candidates = converted
    ranked_draws, filter_fallback = draws_for_ranking(draws, letters, decode)
    legacy_ranked = rank_draws(ranked_draws, letters)
    rank_fallback = False
    if rank == "freq":
        pre_display = legacy_ranked
    elif candidates:
        pre_display = rank_candidates(candidates, rank, 1.0)
    else:
        pre_display = legacy_ranked
        rank_fallback = True
    ranked = visible_ranked_candidates(pre_display, letters, decode)
    mismatch_count = sum(1 for draw in draws if not letters_match(draw, letters))
    decode_info = {"mode": decode, "letter_mismatches": mismatch_count, "filter_fallback": filter_fallback}
    if len(ranked) != len(pre_display):
        decode_info["display_suppressed_candidates"] = len(pre_display) - len(ranked)
    pool = pool_for_item(candidates, target, draws, ranked)
    item.update(
        {
            "ranked": ranked,
            "candidates": candidates,
            "target_index": int(pool["target_index"]),
            "pool": pool,
            "scores": score_item(target, ranked),
            "scoring": {"requests": 0, "candidates": 0, "wall_seconds": 0.0},
            "base_scoring": {"requests": 0, "candidates": 0, "wall_seconds": 0.0},
            "rank": {"mode": rank, "mix_weight": 1.0, "fallback_to_freq": rank_fallback, "score_candidates": False},
            "decode": decode_info,
            "agreement": {"top1_share": 1.0 if ranked else 0.0},
            "payload_seed": item["sampler"]["seed"],
            "max_tokens": 40,
        }
    )
    return item


def input_row(row_id, letters, group=None, pair=""):
    meta = {"group": group or row_id, "letters": letters, "wording": "new", "noise": "clean"}
    if pair:
        meta["pair"] = pair
    return {"id": row_id, "messages": [{"role": "user", "content": prompt_for_letters(letters)}], "meta": meta}


def output_tag(system, seed):
    if system == "tail":
        tag = f"{TRAINED_TAG}-{FILTER_TAG_OPTIONS}"
    elif system == "candidate":
        tag = f"{CANDIDATE_TAG}-{FILTER_TAG_OPTIONS}"
    elif system == "four-shot-base":
        tag = f"base-{FILTER_TAG_OPTIONS.replace('rank-', 'prompt-instructed-rank-')}"
    else:
        tag = f"base-{REGEX_TAG_OPTIONS}"
    if seed != 42:
        tag += f"-seed{seed}"
    return f"{tag}-data-v3"


def write_run(root, system, seed, panel, rows, model, prompt_variant, decode, input_sha256, answers_sha256, adapter=None):
    out = root / output_tag(system, seed) / panel
    out.mkdir(parents=True)
    rank = "freq" if decode == "regex" else "seqlogprob"
    completed = [complete_scored_item(dict(row), decode, rank) for row in rows]
    raw_rows = [{key: value for key, value in row.items() if key != "scores"} for row in completed]
    write_jsonl(out / "per-item.jsonl", raw_rows)
    write_jsonl(out / "scored-items.jsonl", completed)
    panel_manifest = {
        "schema": 1,
        "panel": panel,
        "input": {"path": f"synthetic/{panel}/model-input.jsonl", "sha256": input_sha256, "rows": len(completed)},
        "selected_rows": len(completed),
        "recipe": {"status": "unknown", "note": "synthetic fixture"},
        "training_files": [],
        "data": {"version": "v3", "manifest_sha256": "0" * 64},
        "label_source": "input_rows",
        "label_counts": {"input": {}, "selected": {}},
    }
    write_json(out / "panel-manifest.json", panel_manifest)
    summary = {
        "schema": 1,
        "model": model,
        "seed": seed,
        "split": panel,
        "prompt": {"variant": prompt_variant},
        "decode": {"mode": decode},
        "rank": {"mode": rank},
        "input": {"path": f"synthetic/{panel}/model-input.jsonl", "sha256": input_sha256, "rows": len(completed)},
        "answers": {"sha256": answers_sha256},
        "sampler": declared_sampler(seed),
        "artifacts": {
            "per_item_sha256": sha256_file(out / "per-item.jsonl"),
            "scored_items_sha256": sha256_file(out / "scored-items.jsonl"),
            "panel_manifest_sha256": sha256_file(out / "panel-manifest.json"),
        },
        "base_model": {
            "model": BASE_MODEL,
            "revision": "a72c56a64fbff24246ca8ffb44e7e445c1d08631",
        },
    }
    if adapter is not None:
        summary["adapter"] = dict(adapter)
    (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def teacher_score_row(target_score=-1.0, counterpart_score=-2.0, spec=None):
    spec = spec or {
        "id": "teacher-row",
        "pair": "p1",
        "side": "left",
        "condition": "own",
        "letters": "s w c g",
        "target": "surely we can go",
        "counterpart_target": "speak with care going",
    }
    return {
        "id": spec["id"],
        "pair": spec["pair"],
        "side": spec["side"],
        "condition": spec["condition"],
        "letters": spec["letters"],
        "typed_prefix": spec.get("typed_prefix", ""),
        "target": {"text": spec["target"], "seqlogprob": target_score, "tokens": 4},
        "counterpart": {"text": spec["counterpart_target"], "seqlogprob": counterpart_score, "tokens": 4},
        "cost": {"scoring": {"requests": 2, "total_tokens": 8}},
    }


def write_teacher_output(
    root,
    system,
    model,
    prompt_variant,
    smoke=False,
    smoke_key="",
    adapter=None,
    scoring=None,
    input_path=None,
):
    out = root / "smoke" / smoke_key / "teacher-forced" if smoke else root / "auxiliary" / "teacher-forced" / system
    out.mkdir(parents=True, exist_ok=True)
    rows = [teacher_score_row(spec=spec) for spec in scoring] if scoring is not None else [teacher_score_row()]
    write_jsonl(out / "teacher-forced-scores.jsonl", rows)
    input_sha256 = sha256_file(input_path) if input_path is not None else "0" * 64
    input_rows = len(scoring) if scoring is not None else 1
    summary = {
        "schema": 1,
        "kind": "fresh-authorship-teacher-forced-scores",
        "input": {"path": str(input_path or "synthetic-teacher-input.jsonl"), "sha256": input_sha256, "rows": input_rows},
        "model": model,
        "prompt_variant": prompt_variant,
        "seed": 42,
        "rows": len(rows),
        "scores": {
            "path": str(out / "teacher-forced-scores.jsonl"),
            "sha256": sha256_file(out / "teacher-forced-scores.jsonl"),
        },
    }
    if adapter is not None:
        summary["adapter"] = dict(adapter)
    write_json(out / "teacher-forced-summary.json", summary)


def write_smoke_outputs(root, include_candidate=True):
    smoke_systems = {
        "tail-filter-seqlogprob": (TRAINED_TAG, "plain", "filter"),
        "candidate-filter-seqlogprob": (CANDIDATE_TAG, "plain", "filter"),
        "base-filter-seqlogprob": (BASE_MODEL, "instructed", "filter"),
        "base-regex": (BASE_MODEL, "instructed", "regex"),
    }
    if not include_candidate:
        smoke_systems.pop("candidate-filter-seqlogprob")
    (root / "smoke").mkdir(parents=True, exist_ok=True)
    generation = []
    teacher_rows = []
    for key in smoke_systems:
        row_count = 3 if key == "base-regex" else 1
        evidence_keys = [f"{key}-row" if row_count == 1 else f"{key}-row-{index}" for index in range(row_count)]
        generation.append(
            {
                "system": key,
                "rows": row_count,
                "draws_per_row": 128,
                "row_times": dict.fromkeys(evidence_keys, 0.25),
                "row_evidence": {row_id: {"draws": 128} for row_id in evidence_keys},
            }
        )
        if key.endswith("filter-seqlogprob"):
            teacher_rows.append({"system": key, "rows": 1})
    write_json(
        root / "smoke" / "fresh-smoke-gate.json",
        {
            "schema": 1,
            "kind": "fresh-smoke-gate",
            "enabled": True,
            "ok": True,
            "generation": generation,
            "teacher_forced": teacher_rows,
        },
    )
    for key, (model, prompt_variant, decode) in smoke_systems.items():
        output = root / "smoke" / key / "output"
        output.mkdir(parents=True, exist_ok=True)
        panel = f"smoke-{key}"
        write_jsonl(output / "scored-items.jsonl", [complete_scored_item(scored_item(f"{key}-row", "s w c g", "surely we can go"), decode, "seqlogprob" if decode == "filter" else "freq")])
        write_json(
            output / "summary.json",
            {
                "model": model,
                "seed": 42,
                "split": panel,
                "prompt": {"variant": prompt_variant},
                "decode": {"mode": decode},
                "input": {"sha256": "0" * 64},
                "answers": {"sha256": "0" * 64},
            },
        )
    write_teacher_output(root, "tail", TRAINED_TAG, "plain", smoke=True, smoke_key="tail-filter-seqlogprob")
    if include_candidate:
        write_teacher_output(root, "candidate", CANDIDATE_TAG, "plain", smoke=True, smoke_key="candidate-filter-seqlogprob")
    write_teacher_output(
        root, "four-shot-base", BASE_MODEL, "instructed", smoke=True, smoke_key="base-filter-seqlogprob"
    )


def write_evaluation_receipts(root, systems):
    for system in systems:
        model = {"tail": TRAINED_TAG, "candidate": CANDIDATE_TAG}.get(system, BASE_MODEL)
        prompt_variant = "plain" if system in {"tail", "candidate"} else "instructed"
        decode = "regex" if system == "constrained-base" else "filter"
        rank = "freq" if decode == "regex" else "seqlogprob"
        for seed in SEEDS:
            tag = output_tag(system, seed)
            panels = {}
            for panel in ("fresh-main", "fresh-authorship"):
                panel_dir = root / tag / panel
                summary = json.loads((panel_dir / "summary.json").read_text(encoding="utf-8"))
                panels[panel] = {
                    "panel": panel,
                    "input": dict(summary["input"]),
                    "summary_path": str(panel_dir / "summary.json"),
                    "panel_manifest_sha256": summary["artifacts"]["panel_manifest_sha256"],
                }
            document = {
                "schema": 1,
                "kind": "evaluation",
                "run_name": RUN_NAME,
                "commit": STAGED_COMMIT,
                "image_digest": IMAGE_DIGEST,
                "seed": seed,
                "decode": decode,
                "row_limit": 0,
                "wording": "all",
                "draws": 128,
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "min_p": 0.0,
                "prompt_variant": prompt_variant,
                "rank": rank,
                "mix_weight": 1.0,
                "score_base": False,
                "score_candidates": False,
                "model": {
                    "spec": model,
                    "kind": "adapter" if system in {"tail", "candidate"} else "base",
                    "tag": model,
                    "served_model": model,
                    "base_model": BASE_MODEL,
                    "base_revision": "a72c56a64fbff24246ca8ffb44e7e445c1d08631",
                },
                "panels": panels,
                "general": {"enabled": False, "categories": {}},
                "data": {"version": "v3", "manifest_sha256": "0" * 64},
                "training_labels": {"files": []},
            }
            write_json(root / tag / "evaluation-summary.json", document)


def write_exposure_training_rows(path, texts):
    rows = []
    for index, text in enumerate(texts):
        rows.append(
            {
                "id": f"{path.stem}-{index}",
                "messages": [
                    {"role": "user", "content": "Write a sentence."},
                    {"role": "assistant", "content": text},
                ],
                "meta": {},
            }
        )
    write_jsonl(path, rows)


def write_exposure_fixture(root, include_stage3=True, stage3_texts=None):
    exposure = root / "exposure"
    exposure.mkdir(parents=True, exist_ok=True)
    texts = {
        "parent": ["parent training sentence"],
        "replay": ["replay training sentence"],
        "tail": ["hello there friend"],
    }
    if include_stage3:
        texts["stage3"] = list(stage3_texts or ["stage three training sentence"])
    files = {}
    for stage, values in texts.items():
        path = exposure / f"{stage}.jsonl"
        write_exposure_training_rows(path, values)
        files[stage] = path
    return files


def analyze_with_exposure(artifacts, fresh, output, stage3_texts=None):
    grid_path = artifacts / "grid-summary.json"
    include_candidate = False
    if grid_path.is_file():
        grid = json.loads(grid_path.read_text(encoding="utf-8"))
        include_candidate = "candidate" in (grid.get("adapter_pin") or {})
    files = write_exposure_fixture(artifacts.parent, include_stage3=include_candidate, stage3_texts=stage3_texts)
    if include_candidate:
        candidate_sha256 = sha256_file(files["stage3"])
        pin = grid["adapter_pin"]["candidate"]
        pin["training_data"] = {"path": str(files["stage3"]), "sha256": candidate_sha256}
        write_json(grid_path, grid)
    base_exposure_sha256 = {
        stage: sha256_file(files[stage]) for stage in ("parent", "replay", "tail")
    }
    if not include_candidate:
        with mock.patch(
            "competition.initials.scripts.analyze_prospective.verify_analysis_seal_pin",
            return_value=None,
        ):
            return analyze(
                artifacts,
                fresh,
                output,
                exposure_files=files,
                base_exposure_sha256=base_exposure_sha256,
            )
    return analyze(
        artifacts,
        fresh,
        output,
        exposure_files=files,
        base_exposure_sha256=base_exposure_sha256,
    )


def write_grid_summary(root, include_candidate=True):
    tail_path = Path(TAIL_ADAPTER_PATH)
    adapter_pin = {
        "path": TAIL_ADAPTER_PATH,
        "files": {
            "adapter_config.json": {
                "path": str(tail_path / "adapter_config.json"),
                "sha256": TAIL_ADAPTER_CONFIG_SHA256,
            },
            "adapter_model.safetensors": {
                "path": str(tail_path / "adapter_model.safetensors"),
                "sha256": TAIL_ADAPTER_WEIGHT_SHA256,
            },
        },
    }
    if include_candidate:
        candidate_path = Path(CANDIDATE_ADAPTER_PATH)
        adapter_pin["candidate"] = {
            "run_name": "r10-stage3-ce-v1",
            "path": CANDIDATE_ADAPTER_PATH,
            "rank": 16,
            "files": {
                "adapter_config.json": {
                    "path": str(candidate_path / "adapter_config.json"),
                    "sha256": CANDIDATE_ADAPTER_CONFIG_SHA256,
                },
                "adapter_model.safetensors": {
                    "path": str(candidate_path / "adapter_model.safetensors"),
                    "sha256": CANDIDATE_ADAPTER_WEIGHT_SHA256,
                },
            },
        }
    nominee = adapter_pin.get("candidate") if include_candidate else None
    systems = ("tail", "candidate", "four-shot-base", "constrained-base") if include_candidate else (
        "tail",
        "four-shot-base",
        "constrained-base",
    )
    entries = []
    position = 1
    for system in systems:
        for seed in SEEDS:
            tag = output_tag(system, seed)
            entries.append(
                {
                    "position": position,
                    "entry_index": position - 1,
                    "tag": tag,
                    "seed": seed,
                    "panels": ["fresh-main", "fresh-authorship"],
                    "general": False,
                    "data_version": "v3",
                    "output_dir": str(root / tag),
                    "wall_seconds": 1.0 + position / 100.0,
                }
            )
            position += 1
    document = {
        "schema": 1,
        "kind": "evaluation-grid",
        "run_name": RUN_NAME,
        "commit": STAGED_COMMIT,
        "image_digest": IMAGE_DIGEST,
        "entries": entries,
        "adapter_pin": adapter_pin,
        "nominee": nominee,
        "promotion_endpoint": "candidate_minus_tail" if include_candidate else "not_applicable",
        "status": "ok",
        "exit_code": 0,
        "failed_entries": [],
        "stopped": None,
        "failure": None,
        "auxiliary": {"ok": True, "problems": [], "errors": []},
    }
    if not include_candidate:
        document["exposure_union"] = {
            "stages": ["parent", "replay", "tail"],
            "excluded": [
                {
                    "stage": "stage3",
                    "reason": "stage 3 is excluded because it is not in the shipped weights",
                }
            ],
        }
    write_json(root / "grid-summary.json", document)


def write_analysis_fixture(root: Path, include_candidate=True):
    fresh = root / "fresh-eval"
    (fresh / "main").mkdir(parents=True)
    (fresh / "authorship").mkdir(parents=True)
    write_jsonl(
        fresh / "main" / "model-input.jsonl",
        [input_row("main-row", "h t"), input_row("generic-row", "h t f")],
    )
    write_jsonl(
        fresh / "main" / "hidden-answers.jsonl",
        [{"id": "main-row", "answer": "hello there"}, {"id": "generic-row", "answer": "hello there friend"}],
    )
    pair = {
        "pair": "p1",
        "letters": "s w c g",
        "left": {"id": "l", "sentence": "surely we can go", "history": [{"speaker": "A", "text": "left"}]},
        "right": {"id": "r", "sentence": "speak with care going", "history": [{"speaker": "A", "text": "right"}]},
    }
    authorship, scoring = authorship_rows([pair])
    write_jsonl(
        fresh / "authorship" / "model-input.jsonl",
        [input_row(row["id"], row["letters"], group=row["pair"], pair=row["pair"]) for row in authorship],
    )
    write_jsonl(
        fresh / "authorship" / "hidden-answers.jsonl", [{"id": row["id"], "answer": row["sentence"]} for row in authorship]
    )
    write_jsonl(fresh / "authorship" / "scoring-input.jsonl", scoring)
    write_json(fresh / "memory-privacy-testset.json", {"schema": 1, "scenarios": []})
    hashes = {}
    manifest = {"schema": 1, "kind": "sealed-fresh-prospective-inputs"}
    for panel, rows in (("main", 2), ("authorship", len(authorship))):
        input_sha256 = sha256_file(fresh / panel / "model-input.jsonl")
        answers_sha256 = sha256_file(fresh / panel / "hidden-answers.jsonl")
        hashes[f"fresh-{panel}"] = (input_sha256, answers_sha256)
        manifest[panel] = {
            "rows": rows,
            "model_input": {"sha256": input_sha256},
            "hidden_answers": {"sha256": answers_sha256},
        }
    manifest["memory_privacy"] = {
        "path": "submission/fresh/eval/memory-privacy-testset.json",
        "sha256": sha256_file(fresh / "memory-privacy-testset.json"),
        "scenarios": 0,
    }
    write_json(fresh / "manifest.json", manifest)

    artifacts = root / "artifacts"
    systems = ("tail", "candidate", "four-shot-base", "constrained-base") if include_candidate else (
        "tail",
        "four-shot-base",
        "constrained-base",
    )
    for system in systems:
        model = {"tail": TRAINED_TAG, "candidate": CANDIDATE_TAG}.get(system, BASE_MODEL)
        adapter = {"tail": TAIL_ADAPTER, "candidate": CANDIDATE_ADAPTER}.get(system)
        prompt = "plain" if system in {"tail", "candidate"} else "instructed"
        decode = "regex" if system == "constrained-base" else "filter"
        for seed in SEEDS:
            write_run(
                artifacts,
                system,
                seed,
                "fresh-main",
                [
                    scored_item(
                        "main-row",
                        "h t",
                        "hello there",
                        first_text="wrong words" if system == "candidate" else None,
                        seed=seed,
                    ),
                    scored_item(
                        "generic-row",
                        "h t f",
                        "hello there friend",
                        first_text="wrong words",
                        wording="repeated",
                        near_duplicate=True,
                        seed=seed,
                    ),
                ],
                model,
                prompt,
                decode,
                *hashes["fresh-main"],
                adapter=adapter,
            )
            items = []
            for spec in scoring:
                text = spec["target"]
                if spec["condition"] == "swapped":
                    text = spec["counterpart_target"]
                items.append(
                    scored_item(
                        spec["id"],
                        spec["letters"],
                        spec["target"],
                        first_text=text,
                        seed=seed,
                        group=spec["pair"],
                        pair=spec["pair"],
                    )
                )
            write_run(
                artifacts,
                system,
                seed,
                "fresh-authorship",
                items,
                model,
                prompt,
                decode,
                *hashes["fresh-authorship"],
                adapter=adapter,
            )
    write_evaluation_receipts(artifacts, systems)
    scoring_input_path = fresh / "authorship" / "scoring-input.jsonl"
    write_teacher_output(
        artifacts, "tail", TRAINED_TAG, "plain", adapter=TAIL_ADAPTER, scoring=scoring, input_path=scoring_input_path
    )
    if include_candidate:
        write_teacher_output(
            artifacts,
            "candidate",
            CANDIDATE_TAG,
            "plain",
            adapter=CANDIDATE_ADAPTER,
            scoring=scoring,
            input_path=scoring_input_path,
        )
    write_teacher_output(artifacts, "four-shot-base", BASE_MODEL, "instructed", scoring=scoring, input_path=scoring_input_path)
    auxiliary_systems = ["tail"] + (["candidate"] if include_candidate else []) + ["four-shot-base"]
    write_json(
        artifacts / "auxiliary" / "fresh-auxiliary-status.json",
        {
            "enabled": True,
            "teacher_forced": [{"system": system} for system in auxiliary_systems],
            "errors": [],
            "problems": [],
            "ok": True,
        },
    )
    write_smoke_outputs(artifacts, include_candidate=include_candidate)
    write_grid_summary(artifacts, include_candidate=include_candidate)
    return artifacts, fresh


def rewrite_non_smoke_summaries(artifacts, system_tag, edit):
    for path in artifacts.rglob("summary.json"):
        if "smoke" in path.parts:
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("model") != system_tag:
            continue
        edit(summary)
        path.write_text(json.dumps(summary), encoding="utf-8")


class AnalyzeProspectiveTest(unittest.TestCase):
    def test_analysis_end_to_end_on_complete_downloaded_run_tree_ignores_smoke_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)
            output = analyze_with_exposure(artifacts, fresh, root / "analysis.json")
            self.assertEqual(
                {"tail", "candidate", "four-shot-base", "constrained-base"}, set(output["replication"]["systems"])
            )
            self.assertTrue(output["candidate_present"])
            self.assertTrue(output["replication"]["candidate_present"])
            self.assertTrue(output["authorship_generation"]["candidate_present"])
            self.assertEqual(0.5, output["replication"]["systems"]["tail"]["first_raw"]["rate"])
            self.assertEqual(0.0, output["replication"]["systems"]["candidate"]["first_raw"]["rate"])
            candidate_tail = output["replication"]["comparisons"]["candidate_first_raw_minus_tail_first_raw"]
            self.assertAlmostEqual(-0.5, candidate_tail["point_difference"])
            self.assertIn("candidate_pool_valid_minus_tail_pool_valid", output["replication"]["comparisons"])
            strict_trained = output["replication"]["subsets"]["strict_unseen_wording"]["systems"]["tail"]
            self.assertEqual(1.0, strict_trained["metrics"]["first_raw"]["rate"])
            self.assertEqual({"42": 1, "17": 1, "73": 1}, strict_trained["items_by_seed"])
            self.assertEqual({"42": 1, "17": 1, "73": 1}, strict_trained["excluded_items_by_seed"])
            self.assertIn("all rows", output["replication"]["subsets"]["all_rows"]["label"])
            self.assertEqual(1.0, output["authorship_generation"]["systems"]["tail"]["own_context_recovery_top1"]["rate"])
            self.assertEqual(
                1.0, output["authorship_generation"]["systems"]["candidate"]["own_context_recovery_top1"]["rate"]
            )
            self.assertIn(
                "candidate_own_context_recovery_top1_minus_tail_own_context_recovery_top1",
                output["authorship_generation"]["comparisons"],
            )
            tail_artifact = next(row for row in output["replication"]["artifacts"] if row["system"] == "tail")
            self.assertEqual(TAIL_ADAPTER_WEIGHT_SHA256, tail_artifact["adapter"]["weight_sha256"])
            self.assertTrue(output["manifest_hashes_match"])
            self.assertTrue(output["auxiliary_completeness"]["complete"])
            self.assertEqual({"tail", "candidate", "four-shot-base"}, {row["system"] for row in output["authorship_teacher_forced"]})
            self.assertEqual(3, len(output["authorship_teacher_forced"]))
            self.assertTrue((root / "analysis.json").is_file())
            exposure = output["training_exposure"]
            self.assertEqual(["parent", "replay", "tail", "stage3"], [row["stage"] for row in exposure["files"]])
            main_exposure = exposure["panels"]["fresh-main"]
            self.assertEqual(2, main_exposure["union"]["rows"])
            self.assertEqual(1, main_exposure["union"]["exact_match_rows"])
            self.assertEqual(["generic-row"], main_exposure["stages"]["tail"]["exact_match_row_ids"])
            self.assertEqual(1, main_exposure["union"]["strict_rows"])
            self.assertEqual(0, main_exposure["stages"]["stage3"]["exact_match_rows"])
            self.assertIn("no fresh rows are dropped", exposure["method"])

    def test_analysis_rejects_a_run_summary_hash_that_differs_from_the_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)
            summary_path = next(path for path in artifacts.rglob("summary.json") if "smoke" not in path.parts)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["input"]["sha256"] = "0" * 64
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "do not match the eval manifest"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")
            self.assertFalse((root / "analysis.json").exists())

    def test_tail_only_analysis_writes_tail_and_base_evidence_without_candidate_comparisons(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root, include_candidate=False)
            output = analyze_with_exposure(artifacts, fresh, root / "analysis.json")
            self.assertFalse(output["candidate_present"])
            self.assertFalse(output["replication"]["candidate_present"])
            self.assertFalse(output["authorship_generation"]["candidate_present"])
            self.assertEqual({"tail", "four-shot-base", "constrained-base"}, set(output["replication"]["systems"]))
            self.assertEqual({"tail", "four-shot-base", "constrained-base"}, set(output["authorship_generation"]["systems"]))
            self.assertIn("tail_first_raw_minus_four-shot-base_pool_valid", output["replication"]["comparisons"])
            self.assertFalse(any(key.startswith("candidate_") for key in output["replication"]["comparisons"]))
            self.assertFalse(any(key.startswith("candidate_") for key in output["authorship_generation"]["comparisons"]))
            self.assertEqual(["four-shot-base", "tail"], output["auxiliary_completeness"]["expected_teacher_forced_systems"])
            self.assertTrue(output["auxiliary_completeness"]["complete"])
            self.assertTrue((root / "analysis.json").is_file())

    def test_candidate_rows_restore_strict_completeness_requirement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)
            for path in artifacts.rglob("scored-items.jsonl"):
                if "smoke" in path.parts or path.parent.name != "fresh-authorship":
                    continue
                summary = json.loads((path.parent / "summary.json").read_text(encoding="utf-8"))
                if summary.get("model") == CANDIDATE_TAG and int(summary.get("seed")) == 42:
                    path.unlink()
            with self.assertRaisesRegex(ValueError, "missing fresh-authorship scored runs"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")


    def test_a_candidate_pin_without_candidate_rows_is_not_relabeled_tail_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)
            for path in artifacts.rglob("scored-items.jsonl"):
                if "smoke" in path.parts:
                    continue
                summary = json.loads((path.parent / "summary.json").read_text(encoding="utf-8"))
                if summary.get("model") == CANDIDATE_TAG:
                    path.unlink()
            with self.assertRaisesRegex(ValueError, "missing fresh-main scored runs"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")

    def test_model_string_is_display_only_when_the_candidate_fingerprint_is_correct(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)

            def use_tail_tag(summary):
                summary["model"] = TRAINED_TAG

            rewrite_non_smoke_summaries(artifacts, CANDIDATE_TAG, use_tail_tag)
            output = analyze_with_exposure(artifacts, fresh, root / "analysis.json")
            self.assertIn("candidate", output["replication"]["systems"])
            candidate_artifact = next(row for row in output["replication"]["artifacts"] if row["system"] == "candidate")
            self.assertEqual(TRAINED_TAG, candidate_artifact["model"])
            self.assertEqual(CANDIDATE_ADAPTER_WEIGHT_SHA256, candidate_artifact["adapter"]["weight_sha256"])

            def use_base_tag(summary):
                summary["model"] = BASE_MODEL

            rewrite_non_smoke_summaries(artifacts, TRAINED_TAG, use_base_tag)
            output = analyze_with_exposure(artifacts, fresh, root / "analysis.json")
            candidate_artifact = next(row for row in output["replication"]["artifacts"] if row["system"] == "candidate")
            self.assertEqual(BASE_MODEL, candidate_artifact["model"])
            self.assertEqual(CANDIDATE_ADAPTER_WEIGHT_SHA256, candidate_artifact["adapter"]["weight_sha256"])

    def test_tail_weights_under_a_candidate_alias_are_not_classified_as_candidate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)

            def use_tail_fingerprint(summary):
                summary["adapter"] = dict(TAIL_ADAPTER)

            rewrite_non_smoke_summaries(artifacts, CANDIDATE_TAG, use_tail_fingerprint)
            with self.assertRaisesRegex(ValueError, "duplicate scored run"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")

    def test_unknown_trained_adapter_weight_sha_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)

            def use_unknown_weight(summary):
                summary["adapter"]["weight_sha256"] = "e" * 64

            rewrite_non_smoke_summaries(artifacts, CANDIDATE_TAG, use_unknown_weight)
            with self.assertRaisesRegex(ValueError, "unknown trained adapter fingerprint"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")

    def test_candidate_config_sha_must_match_the_launch_pin(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)

            def use_wrong_config(summary):
                summary["adapter"]["config_sha256"] = "e" * 64

            rewrite_non_smoke_summaries(artifacts, CANDIDATE_TAG, use_wrong_config)
            with self.assertRaisesRegex(ValueError, "unknown trained adapter fingerprint"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")

    def test_trained_adapter_without_a_fingerprint_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)

            def remove_fingerprint(summary):
                summary.pop("adapter")

            rewrite_non_smoke_summaries(artifacts, TRAINED_TAG, remove_fingerprint)
            with self.assertRaisesRegex(ValueError, "missing an adapter fingerprint"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")

    def test_a_candidate_identical_to_the_tail_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)
            grid_path = artifacts / "grid-summary.json"
            grid = json.loads(grid_path.read_text(encoding="utf-8"))
            grid["adapter_pin"]["candidate"]["files"]["adapter_model.safetensors"]["sha256"] = TAIL_ADAPTER_WEIGHT_SHA256
            grid_path.write_text(json.dumps(grid), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identical to the tail"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")

    def test_stage3_exact_and_near_matches_change_union_exposure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [
                {"id": "exact-row", "target": "stage three exact sentence"},
                {"id": "near-row", "target": "one two three four five"},
                {"id": "clean-row", "target": "clean unrelated reply text"},
            ]
            base_texts = {
                "parent": ["parent alpha training sentence"],
                "replay": ["replay beta training sentence"],
                "tail": [
                    "parent alpha training sentence",
                    "replay beta training sentence",
                    "tail gamma training sentence",
                ],
            }
            files = {}
            for stage, texts in base_texts.items():
                path = root / f"{stage}.jsonl"
                write_exposure_training_rows(path, texts)
                files[stage] = path
            baseline = build_exposure_report(rows, rows, files)
            baseline_main = baseline["panels"]["fresh-main"]
            for key in ("exact_match_rows", "near_duplicate_rows", "near_nonexact_rows", "strict_rows"):
                self.assertEqual(baseline_main["stages"]["tail"][key], baseline_main["union"][key])
            self.assertEqual(0, baseline_main["union"]["exact_match_rows"])
            self.assertEqual(0, baseline_main["union"]["near_duplicate_rows"])
            self.assertEqual(3, baseline_main["union"]["strict_rows"])

            stage3 = root / "stage3.jsonl"
            write_exposure_training_rows(
                stage3,
                ["stage three exact sentence", "one two three four five six"],
            )
            exposed = build_exposure_report(rows, rows, {**files, "stage3": stage3})
            exposed_main = exposed["panels"]["fresh-main"]
            self.assertEqual(1, exposed_main["union"]["exact_match_rows"])
            self.assertEqual(1, exposed_main["union"]["near_nonexact_rows"])
            self.assertEqual(2, exposed_main["union"]["near_duplicate_rows"])
            self.assertEqual(1, exposed_main["union"]["strict_rows"])
            self.assertEqual(["exact-row"], exposed_main["stages"]["stage3"]["exact_match_row_ids"])
            self.assertEqual(["exact-row", "near-row"], exposed_main["stages"]["stage3"]["near_duplicate_row_ids"])

    def test_stage3_exposure_relabels_scored_rows_without_dropping_any(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)
            with self.assertRaisesRegex(ValueError, "scored exposure label disagreement"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json", stage3_texts=["hello there"])
            for path in artifacts.rglob("scored-items.jsonl"):
                if "smoke" in path.parts or path.parent.name != "fresh-main":
                    continue
                rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
                for row in rows:
                    if row["id"] == "main-row":
                        row["wording"] = "repeated"
                        row["near_duplicate"] = True
                write_jsonl(path, rows)
                raw_path = path.with_name("per-item.jsonl")
                raw_rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line]
                for row in raw_rows:
                    if row["id"] == "main-row":
                        row["wording"] = "repeated"
                        row["near_duplicate"] = True
                write_jsonl(raw_path, raw_rows)
                summary_path = path.with_name("summary.json")
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                summary["artifacts"]["scored_items_sha256"] = sha256_file(path)
                summary["artifacts"]["per_item_sha256"] = sha256_file(raw_path)
                summary_path.write_text(json.dumps(summary), encoding="utf-8")
            output = analyze_with_exposure(
                artifacts, fresh, root / "analysis.json", stage3_texts=["hello there"]
            )
            exposure = output["training_exposure"]["panels"]["fresh-main"]
            self.assertEqual(["main-row"], exposure["stages"]["stage3"]["exact_match_row_ids"])
            self.assertEqual(2, exposure["union"]["exact_match_rows"])
            self.assertEqual(0, exposure["union"]["strict_rows"])
            strict_tail = output["replication"]["subsets"]["strict_unseen_wording"]["systems"]["tail"]
            self.assertEqual({"42": 0, "17": 0, "73": 0}, strict_tail["items_by_seed"])
            self.assertFalse(strict_tail["valid"])
            self.assertIn("exposure invalidates", strict_tail["invalid_reason"])
            all_tail = output["replication"]["subsets"]["all_rows"]["systems"]["tail"]
            self.assertEqual({"42": 2, "17": 2, "73": 2}, all_tail["items_by_seed"])
            comparison = output["replication"]["subsets"]["strict_unseen_wording"]["comparisons"][
                "tail_first_raw_minus_four-shot-base_pool_valid"
            ]
            self.assertFalse(comparison["valid"])
            self.assertIn("exposure invalidates", comparison["reason"])

    def test_candidate_stage3_data_sha_is_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)
            files = write_exposure_fixture(root)
            base_exposure_sha256 = {
                stage: sha256_file(files[stage]) for stage in ("parent", "replay", "tail")
            }
            with self.assertRaisesRegex(ValueError, "stage-3 exposure data hash mismatch"):
                analyze(
                    artifacts,
                    fresh,
                    root / "analysis.json",
                    exposure_files=files,
                    candidate_data_sha256="0" * 64,
                    base_exposure_sha256=base_exposure_sha256,
                )
            wrong_base = dict(base_exposure_sha256, parent="0" * 64)
            with self.assertRaisesRegex(ValueError, "parent training exposure hash mismatch"):
                analyze(
                    artifacts,
                    fresh,
                    root / "analysis.json",
                    exposure_files=files,
                    base_exposure_sha256=wrong_base,
                )
            files_without_stage3 = dict(files)
            files_without_stage3.pop("stage3")
            with self.assertRaisesRegex(ValueError, "requires the nominee stage3 exposure file"):
                analyze(
                    artifacts,
                    fresh,
                    root / "analysis.json",
                    exposure_files=files_without_stage3,
                    candidate_data_sha256="0" * 64,
                    base_exposure_sha256=base_exposure_sha256,
                )
            grid_path = artifacts / "grid-summary.json"
            grid = json.loads(grid_path.read_text(encoding="utf-8"))
            correct_sha256 = sha256_file(files["stage3"])
            grid["adapter_pin"]["candidate"]["training_data"] = {
                "path": str(files["stage3"]),
                "sha256": correct_sha256,
            }
            write_json(grid_path, grid)
            with self.assertRaisesRegex(ValueError, "differs between the candidate binding"):
                analyze(
                    artifacts,
                    fresh,
                    root / "analysis.json",
                    exposure_files=files,
                    candidate_data_sha256="0" * 64,
                    base_exposure_sha256=base_exposure_sha256,
                )

    def test_a_scored_run_that_drops_a_fresh_row_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts, fresh = write_analysis_fixture(root)
            victim = next(
                path
                for path in artifacts.rglob("scored-items.jsonl")
                if "smoke" not in path.parts and path.parent.name == "fresh-main"
            )
            rows = [json.loads(line) for line in victim.read_text(encoding="utf-8").splitlines() if line]
            write_jsonl(victim, rows[:1])
            with self.assertRaisesRegex(ValueError, "without drops"):
                analyze_with_exposure(artifacts, fresh, root / "analysis.json")


if __name__ == "__main__":
    unittest.main()
