"""CPU tests for the hosted teacher style route."""

import json
import types
from pathlib import Path

import pytest

from competition.initials.evaluation.jsonl import read_jsonl, sha256_file
from competition.initials.teacher.core import TEACHER_MODEL_ID, TEACHER_REVISION, normalize_panel_rows
from competition.initials.teacher.hosted_style import (
    HOSTED_PROVIDER,
    HOSTED_ROUTE,
    expected_style_ids,
    generate_hosted_style_sample,
    hosted_messages_sha256,
    hosted_style_messages,
    validate_hosted_provider_info,
    validate_hosted_style_rows,
    validate_router_model_info,
)

FIXTURES = Path(__file__).with_name("fixtures")


def gate_rows():
    return normalize_panel_rows(read_jsonl(FIXTURES / "gate300u-real-ids.jsonl"), "gate300u rows")


class StubClient:
    def __init__(self):
        self.calls = []

    def chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        index = len(self.calls)
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(content=f"Hosted reply {index}."),
                    finish_reason="stop",
                )
            ],
            usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=5, total_tokens=105),
        )


def test_hosted_style_generation_writes_bound_rows_and_template(tmp_path):
    rows = gate_rows()
    client = StubClient()
    output = tmp_path / "style.jsonl"
    template = tmp_path / "review.json"
    result = generate_hosted_style_sample(rows, client, output, template, seed=42)

    assert result["rows"] == 50
    assert result["prompt_tokens"] == 5000
    assert result["completion_tokens"] == 250
    assert len(client.calls) == 50
    assert client.calls[0]["model"] == TEACHER_MODEL_ID
    assert client.calls[0]["temperature"] == 0.7
    assert client.calls[0]["top_p"] == 0.95
    assert client.calls[0]["max_tokens"] == 80
    assert client.calls[0]["seed"] == 43
    assert "extra_body" not in client.calls[0]

    artifact = read_jsonl(output)
    assert [row["id"] for row in artifact] == expected_style_ids(rows)
    assert artifact[0]["route"] == {
        "kind": HOSTED_ROUTE,
        "provider": HOSTED_PROVIDER,
        "model": TEACHER_MODEL_ID,
        "revision": TEACHER_REVISION,
    }
    assert artifact[0]["messages_sha256"] == hosted_messages_sha256(hosted_style_messages(rows[0]))
    usage = validate_hosted_style_rows(artifact, rows)
    assert usage == {"rows": 50, "prompt_tokens": 5000, "completion_tokens": 250, "total_tokens": 5250}
    review = json.loads(template.read_text(encoding="utf-8"))
    assert review["sample_sha256"] == sha256_file(output)


def test_hosted_style_validation_rejects_route_and_prompt_mutations(tmp_path):
    rows = gate_rows()
    output = tmp_path / "style.jsonl"
    template = tmp_path / "review.json"
    generate_hosted_style_sample(rows, StubClient(), output, template, seed=42)
    artifact = read_jsonl(output)

    artifact[0]["route"]["provider"] = "auto"
    with pytest.raises(ValueError, match="provider"):
        validate_hosted_style_rows(artifact, rows)

    artifact = read_jsonl(output)
    artifact[0]["messages_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="messages"):
        validate_hosted_style_rows(artifact, rows)

    artifact = read_jsonl(output)
    artifact[3]["sampling"]["seed"] = 1
    with pytest.raises(ValueError, match="seed"):
        validate_hosted_style_rows(artifact, rows)


def test_hosted_provider_info_requires_approved_revision_and_live_provider():
    mapping = types.SimpleNamespace(provider=HOSTED_PROVIDER, status="live", task="conversational")
    info = types.SimpleNamespace(sha=TEACHER_REVISION, inference_provider_mapping=[mapping])
    validate_hosted_provider_info(info)

    wrong_revision = types.SimpleNamespace(sha="0" * 40, inference_provider_mapping=[mapping])
    with pytest.raises(ValueError, match="approved revision"):
        validate_hosted_provider_info(wrong_revision)

    missing = types.SimpleNamespace(sha=TEACHER_REVISION, inference_provider_mapping=[])
    with pytest.raises(ValueError, match="does not serve"):
        validate_hosted_provider_info(missing)


def test_router_model_info_requires_reasoning_off_and_sampling_parameters():
    document = {
        "data": [
            {
                "id": TEACHER_MODEL_ID,
                "reasoning": {"mandatory": False, "default_enabled": False},
                "providers": [
                    {
                        "provider": HOSTED_PROVIDER,
                        "status": "live",
                        "supported_parameters": ["max_tokens", "temperature", "top_p", "seed"],
                    }
                ],
            }
        ]
    }
    validate_router_model_info(document)

    missing_seed = json.loads(json.dumps(document))
    missing_seed["data"][0]["providers"][0]["supported_parameters"] = ["max_tokens", "temperature", "top_p"]
    with pytest.raises(ValueError, match="seed"):
        validate_router_model_info(missing_seed)

    reasoning_on = json.loads(json.dumps(document))
    reasoning_on["data"][0]["reasoning"]["default_enabled"] = True
    with pytest.raises(ValueError, match="reasoning"):
        validate_router_model_info(reasoning_on)
