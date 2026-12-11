"""Rendered-token counting under the pinned base-model chat template."""

from pathlib import Path


class RenderedLength:
    def __init__(self, tokenizer_dir: Path) -> None:
        try:
            import jinja2  # noqa: PLC0415 - optional data dependency
            from tokenizers import Tokenizer  # noqa: PLC0415 - optional data dependency
        except ImportError as error:
            raise RuntimeError("rendered-token validation needs the tokenizers and jinja2 packages") from error
        self.tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
        environment = jinja2.Environment()

        def raise_exception(message: str) -> None:
            raise ValueError(message)

        environment.globals["raise_exception"] = raise_exception
        self.template = environment.from_string((tokenizer_dir / "chat_template.jinja").read_text(encoding="utf-8"))

    def count(self, messages: list[dict[str, str]]) -> int:
        rendered = self.template.render(
            messages=messages,
            tools=None,
            bos_token="<bos>",
            add_generation_prompt=False,
            enable_thinking=False,
            preserve_thinking=False,
            conversational_mode=False,
        )
        return len(self.tokenizer.encode(rendered, add_special_tokens=False).ids)
