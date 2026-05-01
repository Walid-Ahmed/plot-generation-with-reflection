from dotenv import load_dotenv
from typing import Any
import os
import openai
import anthropic

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
# Both clients read keys from env by default; explicit is also fine:
openai_client = openai.OpenAI(api_key=openai_api_key) if openai_api_key else openai.OpenAI()
anthropic_client = anthropic.Anthropic(api_key=anthropic_api_key) if anthropic_api_key else anthropic.Anthropic()



def call_model(
    model: str,
    prompt: str,
    image: tuple[str, str] | None = None,
    max_tokens: int = 2000,
    thinking_budget: int | None = None,
    tools: list[dict] | None = None,
) -> dict[str, Any]:
    """
    Unified call. Routes to Claude or OpenAI by model name.

    Args:
        model: Model name (e.g. "claude-opus-4-7", "gpt-5", "o3").
        prompt: User prompt text.
        image: Optional (media_type, b64) tuple for multimodal input.
        max_tokens: Max output tokens.
        thinking_budget: If set, enables extended thinking (Anthropic) or
            reasoning effort (OpenAI). For Anthropic this is the literal token
            budget; for OpenAI it's mapped to "low"/"medium"/"high".
        tools: Optional list of tool definitions in the provider's native format.

    Returns:
        {
            "text":     str,                  # final visible text
            "thinking": str,                  # reasoning/thinking content
            "tools":    list[dict],           # tool calls with name, input, id
            "usage":    dict,                 # token counts
            "raw":      Any,                  # original SDK response object
        }
    """
    # Route by model name prefix — avoids needing separate config flags per provider
    is_anthropic = "claude" in model.lower() or "anthropic" in model.lower()

    if is_anthropic:
        return _call_anthropic(model, prompt, image, max_tokens, thinking_budget, tools)
    return _call_openai(model, prompt, image, max_tokens, thinking_budget, tools)


def _call_anthropic(model, prompt, image, max_tokens, thinking_budget, tools):
    content = []
    if image:
        media_type, b64 = image
        # Image must come before text in the content array for Anthropic's API
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": b64},
        })
    content.append({"type": "text", "text": prompt})

    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": content}],
    }
    if thinking_budget:
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
    if tools:
        kwargs["tools"] = tools

    msg = anthropic_client.messages.create(**kwargs)

    text_parts, thinking_parts, tool_calls = [], [], []
    for block in msg.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "thinking":
            thinking_parts.append(block.thinking)
        elif block.type == "tool_use":
            tool_calls.append({"id": block.id, "name": block.name, "input": block.input})

    return {
        "text": "".join(text_parts),
        "thinking": "".join(thinking_parts),
        "tools": tool_calls,
        "usage": {
            "input_tokens": msg.usage.input_tokens,
            "output_tokens": msg.usage.output_tokens,
        },
        "raw": msg,
    }


def _call_openai(model, prompt, image, max_tokens, thinking_budget, tools):
    if image:
        media_type, b64 = image
        input_payload = [{
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": f"data:{media_type};base64,{b64}"},
                {"type": "input_text", "text": prompt},
            ],
        }]
    else:
        input_payload = prompt

    kwargs = {
        "model": model,
        "input": input_payload,
        "max_output_tokens": max_tokens,
    }
    if thinking_budget:
        # Map a token budget to OpenAI's effort levels (rough heuristic).
        effort = "low" if thinking_budget < 4000 else "medium" if thinking_budget < 16000 else "high"
        kwargs["reasoning"] = {"effort": effort, "summary": "auto"}
    if tools:
        kwargs["tools"] = tools

    response = openai_client.responses.create(**kwargs)

    thinking_parts, tool_calls = [], []
    for item in getattr(response, "output", []) or []:
        itype = getattr(item, "type", None)
        if itype == "reasoning":
            for part in getattr(item, "summary", []) or []:
                t = getattr(part, "text", "")
                if t:
                    thinking_parts.append(t)
        elif itype == "function_call":
            tool_calls.append({
                "id": getattr(item, "call_id", None),
                "name": getattr(item, "name", None),
                "input": getattr(item, "arguments", None),
            })

    return {
        # output_text is a convenience property that joins all text output items
        "text": response.output_text or "",
        "thinking": "".join(thinking_parts),
        "tools": tool_calls,
        "usage": {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        },
        "raw": response,
    }








from pathlib import Path
import base64
import mimetypes
from pathlib import Path


def encode_image_b64(image_path: str) -> tuple[str, str]:
    """
    Read an image file and return (media_type, base64_string).
    media_type is something like 'image/png' or 'image/jpeg'.
    """
    path = Path(image_path)

    # Guess media type from the file extension
    media_type, _ = mimetypes.guess_type(path.name)
    if media_type is None:
        # Fallback: assume PNG since matplotlib defaults to PNG
        media_type = "image/png"

    # Read raw bytes and encode
    with open(path, "rb") as f:
        raw = f.read()
    b64 = base64.standard_b64encode(raw).decode("utf-8")

    return media_type, b64

if __name__ == "__main__":
  pass