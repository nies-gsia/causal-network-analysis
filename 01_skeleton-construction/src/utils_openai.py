# Helper functions for loading OpenAI client and making chat calls.

import os
import json
from dotenv import load_dotenv
from openai import OpenAI

from . import config

# Load environment variables from .env
load_dotenv()


def get_openai_client():
    """
    Return an OpenAI client object using environment variables.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set in environment or .env file.")
    client = OpenAI(api_key=api_key)
    return client



def chat_json(system_prompt, user_prompt, model=None, max_retries=3,
              temperature=None, top_p=None, max_tokens=None):
    """
    Call OpenAI chat completion and expect a JSON object in the response.
    """
    if model is None:
        model = config.OPENAI_CHAT_MODEL

    # Use defaults from config
    if temperature is None:
        temperature = getattr(config, "OPENAI_TEMPERATURE", 0.0)
    if max_tokens is None:
        max_tokens = getattr(config, "OPENAI_MAX_TOKENS", None)

    client = get_openai_client()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    for attempt in range(max_retries):
        try:
            kwargs = dict(
                model=model,
                messages=messages,
                # temperature=temperature,
                max_completion_tokens=max_tokens,
                seed=1234,
                response_format={"type": "json_object"},
            )

            response = client.chat.completions.create(**kwargs)
            msg = response.choices[0].message

            # If SDK/model supports parsed JSON, use it first
            parsed = getattr(msg, "parsed", None)
            if parsed is not None:
                return parsed

            content = msg.content

            # Guard against empty or whitespace-only content
            if not content or not content.strip():
                # Retry by strengthening the prompt and removing response_format
                messages[-1]["content"] = (
                    user_prompt +
                    "\n\nIMPORTANT: Respond with a single valid JSON object only. "
                    "No explanations, no markdown code fences, no trailing commas."
                )
                # On next loop iteration, try without response_format if needed
                if attempt == max_retries - 1:
                    raise ValueError("Model returned empty content; no JSON to parse.")
                continue

            # Strip code fences if the model returns ```json ... ```
            txt = content.strip()
            if txt.startswith("```"):
                # Remove leading fence and language label
                txt = txt.split("```", 1)[1].lstrip("json").strip()
                # Remove trailing fence if present
                if "```" in txt:
                    txt = txt.rsplit("```", 1)[0].strip()

            data = json.loads(txt)
            return data

        except json.JSONDecodeError as je:
            # Strengthen the prompt for strict JSON-only response and retry
            messages[-1]["content"] = (
                user_prompt +
                "\n\nIMPORTANT: Respond with a single valid JSON object only. "
                "No explanations, no markdown code fences, no trailing commas."
            )
            if attempt == max_retries - 1:
                raise je
            continue
        except Exception as e:
            raise(e)

