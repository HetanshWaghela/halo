"""Generate the teacher gate's decisional style sample through HF Inference Providers."""

import argparse
import json
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, InferenceClient

from competition.initials.teacher.core import TEACHER_MODEL_ID
from competition.initials.teacher.gate import GATE300U_SHA256
from competition.initials.teacher.hosted_style import (
    HOSTED_PROVIDER,
    generate_hosted_style_sample,
    load_sealed_gate_rows,
    validate_hosted_provider_info,
    validate_router_model_info,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-template", type=Path, required=True)
    parser.add_argument("--prompt-repair", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-cost-usd", type=float, default=0.50)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    rows = load_sealed_gate_rows(args.gate_rows, GATE300U_SHA256)
    validate_hosted_provider_info(
        HfApi().model_info(TEACHER_MODEL_ID, expand=["inferenceProviderMapping"]), HOSTED_PROVIDER
    )
    with urllib.request.urlopen("https://router.huggingface.co/v1/models", timeout=args.timeout) as response:
        validate_router_model_info(json.load(response), HOSTED_PROVIDER)
    client = InferenceClient(provider=HOSTED_PROVIDER, timeout=args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.review_template.parent.mkdir(parents=True, exist_ok=True)
    result = generate_hosted_style_sample(
        rows,
        client,
        args.output,
        args.review_template,
        prompt_repair=args.prompt_repair,
        seed=args.seed,
        max_cost_usd=args.max_cost_usd,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
