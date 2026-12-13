"""CPU checks for the ordinary-completion stage-3 recipe and capped launcher."""

import json
import sys
import time
from pathlib import Path
from unittest import mock

import pytest
import yaml

from competition.initials.evaluation.jsonl import sha256_file, write_jsonl
from competition.initials.scripts import modal_weighted_train
from competition.initials.scripts.train_chain import ordered_manifest, sha256_json

RECIPE_PATH = Path("competition/initials/recipes/initials-v4-stage3-ce.yaml")


def recipe_template():
    return yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))


def test_committed_recipe_matches_the_stage3_contract_and_pins():
    document = recipe_template()
    expected = {
        "model_name_or_path": "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
        "model_revision": "a72c56a64fbff24246ca8ffb44e7e445c1d08631",
        "dataset": ["/tmp/initials-data/round47/proposed.jsonl"],
        "conversation_field": "messages",
        "train_on_completions_only": True,
        "train_on_last_assistant_only": True,
        "assistant_message_template": "<|turn>model\n",
        "loss_mode": "ce",
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        "attn_implementation": "sdpa",
        "packing": False,
        "padding_free": False,
        "max_length": 1024,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 2,
        "max_steps": 1024,
        "learning_rate": 1.5e-5,
        "weight_decay": 0.01,
        "adam_beta2": 0.95,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 32,
        "seed": 42,
        "data_seed": 42,
        "train_sampling_strategy": "sequential",
        "save_strategy": "steps",
        "save_steps": 512,
        "save_total_limit": 4,
        "save_only_model": False,
        "output_dir": "/tmp/initials-checkpoints/round47-clean-support",
        "eval_strategy": "no",
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
        "pad_token": "<pad>",
        "enable_efficiency_metrics": True,
    }
    assert document == expected
    sidecar = json.loads(RECIPE_PATH.with_suffix(".data-sha256.json").read_text(encoding="utf-8"))
    assert sidecar == {"proposed.jsonl": "75f94646094bb1f2154bf51b1950b1ac2a3448ed17709a76b3f39b2ac4af5436"}
    entry = {"path": "/tmp/initials-data/round47/proposed.jsonl", "sha256": sidecar["proposed.jsonl"]}
    assert RECIPE_PATH.with_suffix(".data-manifest-sha256").read_text().strip() == sha256_json(ordered_manifest([entry]))


def test_materialize_stage3_recipe_rewrites_only_data_output_and_smoke_shape(tmp_path):
    target = tmp_path / "materialized.yaml"
    full = modal_weighted_train.materialize_stage3_recipe(
        RECIPE_PATH,
        target,
        dataset_path="/mnt/halo/stage3/proposed.jsonl",
        output_dir="/tmp/initials-checkpoints/test-run-ce",
        smoke=False,
    )
    loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert loaded == full
    assert loaded["dataset"] == ["/mnt/halo/stage3/proposed.jsonl"]
    assert loaded["output_dir"] == "/tmp/initials-checkpoints/test-run-ce"
    assert loaded["loss_mode"] == "ce"
    assert loaded["learning_rate"] == pytest.approx(1.5e-5)
    assert loaded["max_steps"] == 1024
    assert loaded["save_steps"] == 512
    assert loaded["warmup_steps"] == 32

    smoke = modal_weighted_train.stage3_recipe_document(
        recipe_template(),
        dataset_path="/mnt/halo/stage3/proposed.jsonl",
        output_dir="/tmp/initials-checkpoints/test-smoke-ce",
        smoke=True,
    )
    assert smoke["max_steps"] == 64
    assert smoke["save_steps"] == 64
    assert smoke["warmup_steps"] == 8
    assert smoke["learning_rate"] == pytest.approx(1.5e-5)
    assert smoke["train_sampling_strategy"] == "sequential"


def test_recipe_validation_refuses_weighted_or_nonordinary_losses_and_resume():
    template = recipe_template()
    for edit in ({"loss_mode": "token_weights"}, {"loss_mode": "dco"}, {"resume_from_checkpoint": "/x"}):
        changed = dict(template, **edit)
        with pytest.raises(ValueError, match="loss_mode|resume_from_checkpoint"):
            modal_weighted_train.stage3_recipe_document(
                changed,
                dataset_path="/mnt/halo/x.jsonl",
                output_dir="/tmp/initials-checkpoints/x",
                smoke=False,
            )
    with pytest.raises(ValueError, match="ordinary completion arm"):
        modal_weighted_train.arm_config("flw")


def rows():
    return [
        {
            "id": f"row-{index}",
            "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}],
            "meta": {"letters": "a"},
        }
        for index in range(4)
    ]


def test_scan_stage3_dataset_enforces_unweighted_rows_and_content_digest(tmp_path):
    path = tmp_path / "rows.jsonl"
    data = rows()
    write_jsonl(path, data)
    digest = modal_weighted_train.canonical_training_hash(data)
    info = modal_weighted_train.scan_stage3_dataset(path, expected_content_sha256=digest)
    assert info["rows"] == 4
    assert info["training_content_without_weight_spans_sha256"] == digest
    assert info["sha256"] == sha256_file(path)
    with pytest.raises(ValueError, match="training content sha256 mismatch"):
        modal_weighted_train.scan_stage3_dataset(path, expected_content_sha256="0" * 64)
    weighted = [dict(row, weight_spans=[]) for row in data]
    write_jsonl(path, weighted)
    with pytest.raises(ValueError, match="must not carry weight_spans"):
        modal_weighted_train.scan_stage3_dataset(path)


def test_canonical_training_hash_ignores_only_weight_spans():
    data = rows()
    weighted = [dict(row, weight_spans=[{"start": 0, "end": 1, "weight": 3.0}]) for row in data]
    assert modal_weighted_train.canonical_training_hash(data) == modal_weighted_train.canonical_training_hash(weighted)
    changed = [dict(row, id=row["id"] + "x") for row in data]
    assert modal_weighted_train.canonical_training_hash(data) != modal_weighted_train.canonical_training_hash(changed)


def test_scan_training_losses_requires_finite_values_and_reads_step_time(tmp_path):
    log = tmp_path / "training.log"
    progress = "".join(f" {index}/64 [00:01<01:00, 1.10s/it]\n" for index in range(1, 12))
    log.write_text(
        "{'loss': 4.2, 'grad_norm': 0.8, 'epoch': 0.1}\n"
        + progress
        + "{'loss': 4.1, 'grad_norm': 0.7, 'training_peak_allocated_gb': 61.25}\n",
        encoding="utf-8",
    )
    scanned = modal_weighted_train.scan_training_losses(log)
    assert scanned["finite"] is True
    assert scanned["first_loss"] == 4.2
    assert scanned["last_loss"] == 4.1
    assert scanned["progress_step_seconds"]["mean"] == 1.1
    assert scanned["progress_step_seconds"]["steady_state_after_step_8"]["count"] == 3
    assert scanned["memory"]["training_peak_allocated_gb"] == 61.25
    log.write_text("{'loss': nan, 'grad_norm': 0.7}\n", encoding="utf-8")
    assert modal_weighted_train.scan_training_losses(log)["finite"] is False
    log.write_text("{'loss': 0.7, 'grad_norm': inf}\n", encoding="utf-8")
    assert modal_weighted_train.scan_training_losses(log)["finite"] is False


def test_scan_training_losses_prefers_trainer_state_history(tmp_path):
    log = tmp_path / "training.log"
    log.write_text("{'loss': '9.9', 'grad_norm': '9.9', 'training_peak_allocated_gb': 1.0}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint-64"
    checkpoint.mkdir()
    state = checkpoint / "trainer_state.json"
    state.write_text(
        json.dumps({"log_history": [{"loss": 0.4, "grad_norm": 0.9}, {"loss": "0.3", "grad_norm": "0.8"}]}),
        encoding="utf-8",
    )
    scanned = modal_weighted_train.scan_training_losses(log, [state])
    assert scanned["metric_source"] == "trainer_state"
    assert scanned["finite"] is True
    assert scanned["first_loss"] == 0.4
    assert scanned["last_loss"] == 0.3


def test_run_capped_completes_fast_commands_and_kills_at_the_deadline(tmp_path):
    result = modal_weighted_train.run_capped(
        [sys.executable, "-c", "print('ok')"], tmp_path / "log.txt", hard_cap_minutes=1.0
    )
    assert result["returncode"] == 0
    assert result["stopped"] is None
    assert "ok" in (tmp_path / "log.txt").read_text(encoding="utf-8")
    started = time.monotonic()
    result = modal_weighted_train.run_capped(
        [sys.executable, "-c", "import time; time.sleep(30)"], tmp_path / "slow-log.txt", hard_cap_minutes=0.01
    )
    assert result["stopped"] == {"reason": "hard_time_cap", "hard_cap_minutes": 0.01}
    assert time.monotonic() - started < 10
    assert result["returncode"] != 0


def test_checkpoint_completeness_requires_config_and_weights(tmp_path):
    checkpoint = tmp_path / "checkpoint-512"
    checkpoint.mkdir()
    assert not modal_weighted_train.checkpoint_complete(checkpoint)
    (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert not modal_weighted_train.checkpoint_complete(checkpoint)
    (checkpoint / "adapter_model.safetensors").write_bytes(b"x")
    assert modal_weighted_train.checkpoint_complete(checkpoint)


def training_launch_kwargs(**overrides):
    values = {
        "mode": "train",
        "run_name": "unit-test-run",
        "data_path": "/mnt/halo/stage3/proposed.jsonl",
        "data_sha256": "a" * 64,
        "expected_content_sha256": "b" * 64,
        "expected_adapter_config_sha256": "c" * 64,
        "expected_adapter_weight_sha256": "d" * 64,
    }
    values.update(overrides)
    return values


def test_checkout_guard_refuses_dirty_tree_without_the_explicit_override():
    with (
        mock.patch.object(modal_weighted_train.modal_app, "repo_is_dirty", return_value=True),
        pytest.raises(ValueError, match="clean committed checkout"),
    ):
        modal_weighted_train.check_launch_checkout(False)


def test_entrypoint_refuses_a_dirty_checkout_before_resolving_or_spawning():
    with (
        mock.patch.object(modal_weighted_train.modal_app, "repo_commit", return_value="commit"),
        mock.patch.object(modal_weighted_train.modal_app, "repo_is_dirty", return_value=True),
        mock.patch.object(modal_weighted_train.modal_app, "image_digest") as digest,
        mock.patch.object(modal_weighted_train.modal_serve, "spawn_capped_function") as spawn,
        pytest.raises(ValueError, match="clean committed checkout"),
    ):
        modal_weighted_train.main.info.raw_f(**training_launch_kwargs())
    digest.assert_not_called()
    spawn.assert_not_called()


def test_entrypoint_allow_dirty_is_logged_and_carried_into_the_run_receipt(capsys):
    receipt = {"data": {"rows": 1}, "checkpoints": {"published": [{}]}, "billed_seconds": 1}
    with (
        mock.patch.object(modal_weighted_train.modal_app, "repo_commit", return_value="commit"),
        mock.patch.object(modal_weighted_train.modal_app, "repo_is_dirty", return_value=True),
        mock.patch.object(modal_weighted_train.modal_app, "image_digest", return_value="digest"),
        mock.patch.object(modal_weighted_train.modal_serve, "spawn_capped_function", return_value=object()) as spawn,
        mock.patch.object(modal_weighted_train.modal_serve, "wait_for_detached_call", return_value=receipt),
        mock.patch.object(modal_weighted_train.modal_serve, "require_detached_receipt", return_value=receipt),
    ):
        modal_weighted_train.main.info.raw_f(**training_launch_kwargs(allow_dirty=True))
    assert "--allow-dirty" in capsys.readouterr().out
    assert spawn.call_args.kwargs["allow_dirty"] is True
    assert spawn.call_args.kwargs["dirty_checkout"] is True


def test_entrypoint_uses_initial_adapter_route_detached_caps_and_required_pins():
    source = Path(modal_weighted_train.__file__).read_text(encoding="utf-8")
    assert '"ce": {"loss_mode": "ce"}' in source
    assert '"matched_random"' not in source
    assert '"flw"' not in source
    assert '"competition/initials/scripts/train_stage2.py"' in source
    assert '"--initial-adapter"' in source
    assert "spawn_capped_function(\n        stage3_train_arm" in source
    assert "modal_serve.wait_for_detached_call" in source
    assert "--expected-adapter-config-sha256 and --expected-adapter-weight-sha256 are required" in source
    assert "--data-path, --data-sha256 and --expected-content-sha256 are required" in source
    assert "terminate_process_group(process)" in source
    assert "stage3_train_arm.spawn(" not in source
    assert "stage3_train_arm.remote(" not in source
