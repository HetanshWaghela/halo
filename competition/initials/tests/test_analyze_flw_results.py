"""Seed-averaged paired First Lost Word analysis helpers."""

from competition.initials.evaluation.jsonl import write_jsonl
from competition.initials.scripts.analyze_flw_results import (
    default_models,
    final_gate,
    pair_averaged_panel,
    seed_average_rows,
)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, rows)


def row(row_id, exact, pool, group="g"):
    return {
        "id": row_id,
        "group": group,
        "prompt_sha256": "p" + row_id,
        "target_sha256": "t" + row_id,
        "scores": {"exact_words@3": exact},
        "pool": {"target_in_pool": pool},
    }


def test_seed_average_rows_preserves_per_row_exact_and_pool(tmp_path):
    first = tmp_path / "seed42"
    second = tmp_path / "seed17"
    write_rows(first / "val-long-u" / "scored-items.jsonl", [row("a", True, True), row("b", False, True)])
    write_rows(second / "val-long-u" / "scored-items.jsonl", [row("a", False, True), row("b", True, False)])
    rows = seed_average_rows({42: first, 17: second}, "val-long-u", "fixture")
    assert [value["exact_at_3"] for value in rows] == [0.5, 0.5]
    assert rows[0]["exact_at_3_by_seed"] == {"17": False, "42": True}
    assert rows[1]["pool_at_128_by_seed"] == {"17": False, "42": True}
    paired = pair_averaged_panel("val-long-u", rows, rows)
    assert all(value["diff"] == 0.0 for value in paired)


def test_final_gate_requires_tail_gain_controls_and_general():
    comparison = {
        "comparison": {
            "mean_diff_points": 2.2,
            "ci95_points": (0.4, 4.0),
            "panels": [{"mean_diff_points": 1.0}, {"mean_diff_points": 2.0}, {"mean_diff_points": 3.0}],
        }
    }
    positive = {"comparison": {"ci95_points": (0.1, 1.0)}}
    negative = {"comparison": {"ci95_points": (-0.1, 1.0)}}
    gate = final_gate(comparison, positive, positive, {"adopt_tail": True})
    assert gate["ship_flw"] is True
    assert gate["method_claim"] is True
    assert final_gate(comparison, negative, positive, {"adopt_tail": True})["ship_flw"] is False
    assert final_gate(comparison, positive, positive, {"adopt_tail": False})["ship_flw"] is False


def test_default_models_match_the_prewritten_v1_grid_paths():
    models = default_models("v1")
    assert models["tail"] == "/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024"
    assert models["ce"].endswith("wce-r10-arm-ce-v1/checkpoint-1024")
    assert models["matched_random"].endswith("wce-r10-arm-matched-random-v1/checkpoint-1024")
    assert models["flw"].endswith("wce-r10-arm-flw-v1/checkpoint-1024")
    assert models["flw512"].endswith("wce-r10-arm-flw-v1/checkpoint-512")
