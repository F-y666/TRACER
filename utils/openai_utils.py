# Reproducibility artifact source file.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# =============================================
# openai_utils.py
# Description: Utility functions for OpenAI API
# =============================================

import os
import time
import json

from exceptions.exceptions import OpenAIModelConfigurationError


# Optional code-level defaults for OpenAI-compatible relay services.
# You can fill these in directly, or leave them empty and use environment variables instead.
DEFAULT_OPENAI_API_KEY = "sk-EnaYV6cHrCfCRtWwDMJNppGjG4JUhxQFCmSG00XO0lnQKlxb"
DEFAULT_OPENAI_BASE_URL = "https://api.bianxie.ai/v1"
DEFAULT_OPENAI_TIMEOUT_SECONDS = 60.0
DEFAULT_OPENAI_MAX_RETRIES = 50
DEFAULT_OPENAI_RETRY_INTERVAL_SECONDS = 10.0


def _import_openai():
    try:
        import openai  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The 'openai' package is required for GPT-based paraphrasing. "
            "Install it with `pip install openai==0.28` or a compatible newer version."
        ) from exc
    return openai


def _resolve_config(explicit_value: str | None, env_names: tuple[str, ...], default_value: str = "") -> str:
    if explicit_value:
        return str(explicit_value).strip()
    for env_name in env_names:
        env_value = os.getenv(env_name, "").strip()
        if env_value:
            return env_value
    return str(default_value).strip()


class OpenAIAPI:
    """API class for OpenAI-compatible chat completion services."""

    def __init__(
        self,
        model: str,
        temperature: float,
        system_content: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int = DEFAULT_OPENAI_MAX_RETRIES,
        retry_interval_seconds: float = DEFAULT_OPENAI_RETRY_INTERVAL_SECONDS,
    ):
        """
        Initialize an OpenAI-compatible client.

        Parameters:
            model (str): Chat model name exposed by the upstream provider or relay.
            temperature (float): Sampling temperature.
            system_content (str): System prompt.
            api_key (str | None): Optional API key override.
            base_url (str | None): Optional relay base URL, e.g. https://your-relay.example.com/v1
            timeout (float | None): Optional request timeout in seconds.
            max_retries (int): Number of retries on transient failures.
            retry_interval_seconds (float): Delay between retries in seconds.
        """

        self.model = str(model).strip()
        if not self.model:
            raise OpenAIModelConfigurationError("OpenAI model name must not be empty.")

        self.temperature = float(temperature)
        self.system_content = str(system_content)
        self.api_key = _resolve_config(
            api_key,
            env_names=("OPENAI_API_KEY",),
            default_value=DEFAULT_OPENAI_API_KEY,
        )
        self.base_url = _resolve_config(
            base_url,
            env_names=("OPENAI_BASE_URL", "OPENAI_API_BASE"),
            default_value=DEFAULT_OPENAI_BASE_URL,
        )
        self.timeout = DEFAULT_OPENAI_TIMEOUT_SECONDS if timeout is None else float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.retry_interval_seconds = max(0.0, float(retry_interval_seconds))

        if not self.api_key:
            raise OpenAIModelConfigurationError(
                "OpenAI API key is not configured. Fill `DEFAULT_OPENAI_API_KEY` in "
                "`utils/openai_utils.py` or set the `OPENAI_API_KEY` environment variable."
            )

        self._openai = _import_openai()
        self._client_mode, self.client = self._build_client()

    def _build_client(self):
        if hasattr(self._openai, "OpenAI"):
            client_kwargs = {
                "api_key": self.api_key,
                "timeout": self.timeout,
            }
            if self.base_url:
                client_kwargs["base_url"] = self.base_url
            return "v1", self._openai.OpenAI(**client_kwargs)

        self._openai.api_key = self.api_key
        if self.base_url:
            self._openai.api_base = self.base_url
        return "legacy", self._openai

    def _create_chat_completion(self, query: str):
        messages = [
            {"role": "system", "content": self.system_content},
            {"role": "user", "content": query},
        ]

        if self._client_mode == "v1":
            return self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=messages,
            )

        return self.client.ChatCompletion.create(
            model=self.model,
            temperature=self.temperature,
            messages=messages,
            request_timeout=self.timeout,
        )

    @staticmethod
    def _extract_message_content(response, client_mode: str) -> str:
        if isinstance(response, str):
            text = response.strip()
            if text.startswith("{") and text.endswith("}"):
                try:
                    response = json.loads(text)
                except Exception:
                    return text
            else:
                return text

        if isinstance(response, dict):
            choices = response.get("choices")
            if isinstance(choices, list) and choices:
                first_choice = choices[0]
                if isinstance(first_choice, dict):
                    message = first_choice.get("message")
                    if isinstance(message, dict):
                        return str(message.get("content", "") or "").strip()
                    if "text" in first_choice:
                        return str(first_choice.get("text", "") or "").strip()
            if "content" in response:
                return str(response.get("content", "") or "").strip()
            raise TypeError(f"Unsupported OpenAI dict response format: keys={list(response.keys())}")

        if client_mode == "v1":
            if hasattr(response, "model_dump") and callable(response.model_dump):
                dumped = response.model_dump()
                return OpenAIAPI._extract_message_content(dumped, client_mode="legacy")

            first_choice = response.choices[0]
            message = getattr(first_choice, "message", None)
            if message is not None and hasattr(message, "content"):
                return str(message.content or "").strip()
            if hasattr(first_choice, "text"):
                return str(first_choice.text or "").strip()

        else:
            choices = getattr(response, "choices", None)
            if choices:
                first_choice = choices[0]
                if isinstance(first_choice, dict):
                    message = first_choice.get("message")
                    if isinstance(message, dict):
                        return str(message.get("content", "") or "").strip()
                    if "text" in first_choice:
                        return str(first_choice.get("text", "") or "").strip()

        raise TypeError(f"Unsupported OpenAI response type: {type(response).__name__}")

    def get_result(self, query: str) -> str:
        """Get a chat completion result with retry handling."""
        last_error: Exception | None = None
        for attempt_idx in range(1, self.max_retries + 1):
            try:
                response = self._create_chat_completion(query)
                return self._extract_message_content(response, self._client_mode)
            except Exception as exc:
                last_error = exc
                print(
                    f"OpenAI API error on attempt {attempt_idx}/{self.max_retries}: {exc}"
                )
                if attempt_idx < self.max_retries:
                    time.sleep(self.retry_interval_seconds)

        raise RuntimeError(
            "Failed to get a response from the OpenAI-compatible API after "
            f"{self.max_retries} attempts."
        ) from last_error


if __name__ == "__main__":
    openai_util = OpenAIAPI(
        model="gpt-4o-mini",
        temperature=0.2,
        system_content="You are a helpful assistant to rewrite the text.",
    )
    sample_text = "Rewrite the following paragraph:\nThis is a sample paragraph."
    result = openai_util.get_result(sample_text)
    print(result)
