from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

from src.config.settings import settings


T = TypeVar("T", bound=BaseModel)


class BaseAgent(Generic[T]):
    name = "base_agent"
    model_cls: type[T]

    def __init__(self, model: str | None = None) -> None:
        self.model = model or settings.openai_model

    def system_prompt(self) -> str:
        return (
            "You are a rigorous multimodal research assistant. "
            "Return only valid JSON that conforms to the requested schema."
        )

    def user_prompt(self, payload: dict[str, Any]) -> str:
        return json.dumps(payload, ensure_ascii=False)

    def fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def run(self, payload: dict[str, Any], use_llm: bool = True) -> T:
        if use_llm and settings.openai_api_key:
            try:
                raw = self._call_openai(payload)
                parsed = self._parse_json(raw)
                return self.model_cls.model_validate(parsed)
            except Exception:
                pass
        return self.model_cls.model_validate(self.fallback(payload))

    def run_and_save(
        self,
        payload: dict[str, Any],
        output_dir: str | Path | None = None,
        use_llm: bool = True,
    ) -> T:
        result = self.run(payload, use_llm=use_llm)
        destination_dir = Path(output_dir) if output_dir else settings.feature_dir / self.name
        destination_dir.mkdir(parents=True, exist_ok=True)
        video_id = getattr(result, "video_id", "overall")
        destination = destination_dir / f"{video_id}.json"
        destination.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return result

    def _call_openai(self, payload: dict[str, Any]) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        response = client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": self.system_prompt()},
                {"role": "user", "content": self.user_prompt(payload)},
            ],
        )
        return response.choices[0].message.content or "{}"

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not match:
                raise
            return json.loads(match.group(0))


def clipped_score(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
