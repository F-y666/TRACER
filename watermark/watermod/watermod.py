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

# ======================================================
# watermod.py
# Description: Implementation of WaterMod multi-bit
#              watermarking without DAG gating.
# ======================================================

from __future__ import annotations

import math
import time
from collections import OrderedDict
from typing import Any, Dict, List

import torch

try:
    from transformers import LogitsProcessor, LogitsProcessorList
except ModuleNotFoundError:
    class LogitsProcessor:
        pass

    class LogitsProcessorList(list):
        pass

from ..base import BaseWatermark, BaseConfig
from utils.net_secret import get_net_secret_bit_length, resolve_net_secret_bits
from utils.transformers_config import TransformersConfig
from visualize.data_for_visualization import DataForVisualization


class WaterModConfig(BaseConfig):
    """
    Config for WaterMod.

    This port focuses on the non-DAG multi-bit variant from the reference
    WaterMod repository. The implementation keeps the original rank-mod-k
    embedding rule while allowing MarkLLM users to optionally override the
    embedded base-k digits directly through `message_digits`.
    """

    def initialize_parameters(self) -> None:
        net_secret_bit_length = get_net_secret_bit_length(self.config_dict)
        if net_secret_bit_length is not None:
            self.config_dict["b"] = int(net_secret_bit_length)
            self.config_dict["message_bits"] = resolve_net_secret_bits(
                self.config_dict,
                bit_length=net_secret_bit_length,
            )
            # When net length is explicitly controlled, force bitstring source.
            self.config_dict.pop("message_digits", None)
            self.config_dict.pop("message", None)

        self.mode = str(self.config_dict.get("mode", "multi_bit")).lower()
        if self.mode != "multi_bit":
            raise NotImplementedError(
                "The current MarkLLM WaterMod port supports only mode='multi_bit'."
            )

        self.k = int(self.config_dict.get("k", self.config_dict.get("modulus", 4)))
        if self.k < 2:
            raise ValueError("WaterMod k must be at least 2.")

        self.modulus = self.k
        self.delta = float(self.config_dict["delta"])
        self.z_threshold = float(self.config_dict["z_threshold"])
        self.prefix_length = int(self.config_dict["prefix_length"])
        if self.prefix_length < 1:
            raise ValueError("WaterMod prefix_length must be positive.")

        self.f_scheme = str(self.config_dict.get("f_scheme", "time"))
        if self.f_scheme not in {"additive", "time", "skip", "min"}:
            raise ValueError(
                "WaterMod f_scheme must be one of: additive, time, skip, min."
            )

        self.hash_key = int(self.config_dict["hash_key"])
        self.message_base = int(self.config_dict.get("message_base", self.k))
        if self.message_base != self.k:
            raise ValueError("WaterMod message_base must match k.")

        self.entropy_type = self.config_dict.get("entropy_type", None)
        self.tau = self.config_dict.get("tau", None)
        self.H_scale = self.config_dict.get("H_scale", None)

        explicit_bits = self.config_dict.get("message_bits", None)
        explicit_digits = self.config_dict.get("message_digits", None)
        explicit_message_value = self.config_dict.get("message", None)
        configured_b = self.config_dict.get("b", None)

        explicit_sources = [
            explicit_bits is not None,
            explicit_digits is not None,
            explicit_message_value is not None,
        ]
        if sum(explicit_sources) > 1:
            raise ValueError(
                "Specify at most one of WaterMod message_bits, message_digits, or message."
            )

        if explicit_bits is not None:
            self.message_bits = self._parse_message_bits(explicit_bits)
            self.b = len(self.message_bits)
            self.b_tilde = int(math.ceil(self.b / math.log2(self.k)))
            self.message_value = int(self.message_bits, 2)
            self.message = self._int_to_base_k(self.message_value, self.k, self.b_tilde)
        elif explicit_digits is not None:
            self.message = self._parse_message_digits(explicit_digits, self.k)
            if len(self.message) == 0:
                raise ValueError("WaterMod message_digits must not be empty.")
            self.b_tilde = len(self.message)
            if configured_b is None:
                self.b = int(math.ceil(self.b_tilde * math.log2(self.k)))
            else:
                self.b = int(configured_b)
                expected_b_tilde = int(math.ceil(self.b / math.log2(self.k)))
                if expected_b_tilde != self.b_tilde:
                    raise ValueError(
                        "WaterMod message_digits length must match ceil(b / log2(k))."
                    )
            self.message_value = self._base_k_to_int(self.message, self.k)
            self.message_bits = self._int_to_bits(self.message_value, self.b)
        else:
            self.b = int(16 if configured_b is None else configured_b)
            if self.b < 1:
                raise ValueError("WaterMod b must be positive.")
            self.b_tilde = int(math.ceil(self.b / math.log2(self.k)))
            max_value = self.k ** self.b_tilde
            if explicit_message_value is None:
                explicit_message_value = self.hash_key % max_value
            self.message_value = int(explicit_message_value) % max_value
            self.message = self._int_to_base_k(
                self.message_value, self.k, self.b_tilde
            )
            self.message_bits = self._int_to_bits(self.message_value, self.b)

        self.message_digits = list(self.message)
        self.message_value = self._base_k_to_int(self.message_digits, self.k)
        self.message_base_k_str = "".join(
            self._digit_to_char(digit) for digit in self.message_digits
        )

    @property
    def algorithm_name(self) -> str:
        return "WaterMod"

    @staticmethod
    def _int_to_base_k(value: int, k: int, length: int) -> List[int]:
        digits = [0] * length
        for idx in range(length - 1, -1, -1):
            digits[idx] = value % k
            value //= k
        return digits

    @staticmethod
    def _base_k_to_int(digits: List[int], k: int) -> int:
        value = 0
        for digit in digits:
            value = value * k + int(digit)
        return value

    @staticmethod
    def _int_to_bits(value: int, width: int) -> str:
        width = max(1, int(width))
        return format(int(value), f"0{width}b")

    @classmethod
    def _parse_message_digits(cls, raw_digits: Any, k: int) -> List[int]:
        if isinstance(raw_digits, str):
            digits = [cls._char_to_digit(char) for char in raw_digits.strip()]
        else:
            digits = [int(digit) for digit in raw_digits]

        invalid_digits = [digit for digit in digits if digit < 0 or digit >= k]
        if invalid_digits:
            raise ValueError("WaterMod message digits must be in [0, k).")
        return digits

    @staticmethod
    def _parse_message_bits(raw_bits: Any) -> str:
        if isinstance(raw_bits, str):
            bits = raw_bits.strip().replace(" ", "")
            if bits.startswith("0b"):
                bits = bits[2:]
        else:
            bits = "".join(str(int(bit)) for bit in raw_bits)

        if bits == "":
            raise ValueError("WaterMod message_bits must not be empty.")
        if any(bit not in {"0", "1"} for bit in bits):
            raise ValueError("WaterMod message_bits must contain only 0 or 1.")
        return bits

    @staticmethod
    def _digit_to_char(digit: int) -> str:
        if 0 <= digit <= 9:
            return str(digit)
        return chr(ord("a") + digit - 10)

    @staticmethod
    def _char_to_digit(char: str) -> int:
        if char.isdigit():
            return int(char)
        lowered = char.lower()
        if "a" <= lowered <= "z":
            return 10 + ord(lowered) - ord("a")
        raise ValueError(f"Unsupported WaterMod message digit: {char}")


class WaterModUtils:
    """Utility class for WaterMod multi-bit watermarking."""

    def __init__(self, config: WaterModConfig) -> None:
        self.config = config
        self._f_map = {
            "additive": self._f_additive,
            "time": self._f_time,
            "skip": self._f_skip,
            "min": self._f_min,
        }

    def _f_additive(self, ids: torch.Tensor) -> int:
        return int(ids[-self.config.prefix_length:].sum())

    def _f_time(self, ids: torch.Tensor) -> int:
        return int(torch.prod(ids[-self.config.prefix_length:]))

    def _f_skip(self, ids: torch.Tensor) -> int:
        return int(ids[-self.config.prefix_length].item())

    def _f_min(self, ids: torch.Tensor) -> int:
        return int(ids[-self.config.prefix_length:].min())

    def f(self, ids: torch.Tensor) -> int:
        return self._f_map[self.config.f_scheme](ids)

    def _hash_to_uniform(self, seed: int) -> float:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed ^ self.config.hash_key)
        return float(torch.rand((), generator=generator))

    def choose_position(self, prefix_ids: torch.Tensor) -> tuple[int, int, float]:
        seed = self.f(prefix_ids)
        uniform_sample = self._hash_to_uniform(seed)
        position = min(
            int(uniform_sample * self.config.b_tilde),
            self.config.b_tilde - 1,
        )
        return position, seed, uniform_sample

    def expected_digit(self, prefix_ids: torch.Tensor) -> tuple[int, int, float]:
        position, seed, uniform_sample = self.choose_position(prefix_ids)
        return position, self.config.message_digits[position], uniform_sample

    def observed_digit(self, rank: torch.Tensor, token_id: int) -> int | None:
        position = (rank == int(token_id)).nonzero(as_tuple=True)[0]
        if position.numel() == 0:
            return None
        one_based_rank = int(position.item()) + 1
        return one_based_rank % self.config.k

    def green_token_ids(
        self,
        logits: torch.Tensor,
        prefix_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, int, int]:
        position, expected_digit, _ = self.expected_digit(prefix_ids)
        rank = torch.argsort(logits, descending=True)
        one_based_rank = torch.arange(rank.numel(), device=rank.device) + 1
        green_mask = one_based_rank % self.config.k == expected_digit
        return rank[green_mask], position, expected_digit

    def recover_message(self, counts: List[List[int]]) -> List[int]:
        recovered = []
        for digit_counts in counts:
            recovered.append(int(torch.tensor(digit_counts).argmax().item()))
        return recovered

    def z_score(self, hit_count: int, num_trials: int) -> float:
        if num_trials <= 0:
            return 0.0
        null_prob = 1.0 / self.config.k
        mean = null_prob * num_trials
        std = math.sqrt(null_prob * (1.0 - null_prob) * num_trials)
        if std == 0.0:
            return 0.0
        return (hit_count - mean) / std


class WaterModLogitsProcessor(LogitsProcessor):
    """Bias the target rank-mod-k color for each decoding step."""

    def __init__(self, config: WaterModConfig, utils: WaterModUtils) -> None:
        self.config = config
        self.utils = utils

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        if input_ids.size(-1) < self.config.prefix_length:
            return scores

        for batch_index in range(scores.size(0)):
            green_token_ids, _, _ = self.utils.green_token_ids(
                scores[batch_index],
                input_ids[batch_index],
            )
            scores[batch_index, green_token_ids] += self.config.delta

        return scores


class WaterMod(BaseWatermark):
    """Top-level WaterMod class for the non-DAG multi-bit variant."""

    def __init__(
        self,
        algorithm_config: str | WaterModConfig,
        transformers_config: TransformersConfig | None = None,
        *args,
        **kwargs,
    ) -> None:
        if isinstance(algorithm_config, str):
            self.config = WaterModConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, WaterModConfig):
            self.config = algorithm_config
        else:
            raise TypeError(
                "algorithm_config must be either a path string or a WaterModConfig instance"
            )

        self.utils = WaterModUtils(self.config)
        self.logits_processor = WaterModLogitsProcessor(self.config, self.utils)
        self.processor = self.logits_processor
        self._generation_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._last_prompt: str | None = None
        self._last_generated_text: str | None = None
        self._last_completion_text: str | None = None

    def _remember_generation(
        self,
        prompt: str,
        encoded_sequence: torch.Tensor,
        full_text: str,
        prompt_length: int,
    ) -> None:
        full_ids = encoded_sequence.detach().cpu().tolist()
        if getattr(self.config.generation_model.config, "is_encoder_decoder", False):
            prompt_length = 0
        completion_ids = full_ids[prompt_length:]
        completion_text = self.config.generation_tokenizer.decode(
            completion_ids,
            skip_special_tokens=True,
        )

        self._generation_cache[full_text] = {
            "full_ids": full_ids,
            "prompt_length": int(prompt_length),
            "completion_text": completion_text,
            "prompt": prompt,
        }
        while len(self._generation_cache) > 4:
            self._generation_cache.popitem(last=False)

        self._last_prompt = prompt
        self._last_generated_text = full_text
        self._last_completion_text = completion_text

    def _tokenize_to_ids(self, text: str, add_special_tokens: bool = False) -> List[int]:
        encoded = self.config.generation_tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=add_special_tokens,
        )["input_ids"][0]
        return encoded.tolist()

    def _prepare_detection_ids(
        self,
        text: str,
        prompt: str | None = None,
        use_cached_ids: bool = True,
    ) -> tuple[List[int], int, bool]:
        if use_cached_ids and text in self._generation_cache:
            cached = self._generation_cache[text]
            return (
                list(cached["full_ids"]),
                int(cached["prompt_length"]),
                True,
            )

        text_ids = self._tokenize_to_ids(text, add_special_tokens=False)
        if getattr(self.config.generation_model.config, "is_encoder_decoder", False):
            forced_bos_token_id = self.config.gen_kwargs.get("forced_bos_token_id", None)
            if forced_bos_token_id is not None:
                bos_token_id = int(forced_bos_token_id)
                if not text_ids or text_ids[0] != bos_token_id:
                    text_ids = [bos_token_id] + text_ids
            return text_ids, 0, False

        if not prompt:
            return text_ids, 0, False

        prompt_ids = self._tokenize_to_ids(prompt, add_special_tokens=False)
        if len(prompt_ids) > 0 and len(text_ids) >= len(prompt_ids):
            if text_ids[: len(prompt_ids)] == prompt_ids:
                return text_ids, len(prompt_ids), True

            search_limit = min(len(text_ids) - len(prompt_ids), 32)
            for start in range(search_limit + 1):
                if text_ids[start: start + len(prompt_ids)] == prompt_ids:
                    return text_ids, start + len(prompt_ids), True

        # Fallback: treat `text` as continuation-only and prepend the prompt
        # token ids so logits are recomputed with the prompt context.
        return prompt_ids + text_ids, len(prompt_ids), True

    def generate_watermarked_text(self, prompt: str, *args, **kwargs) -> str:
        logits_processor = LogitsProcessorList([self.logits_processor])
        encoded_prompt = self.config.generation_tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=True,
        ).to(self.config.device)

        generated = self.config.generation_model.generate(
            logits_processor=logits_processor,
            **encoded_prompt,
            **self.config.gen_kwargs,
        )
        raw_generated_text = self.config.generation_tokenizer.decode(
            generated[0], skip_special_tokens=True
        )
        generated_text = self._ensure_prompt_prefixed_text(prompt, raw_generated_text)
        self._remember_generation(
            prompt=prompt,
            encoded_sequence=generated[0],
            full_text=generated_text,
            prompt_length=int(encoded_prompt["input_ids"].shape[-1]),
        )
        return generated_text

    def generate_unwatermarked_text(self, prompt: str, *args, **kwargs) -> str:
        encoded_prompt = self.config.generation_tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=True,
        ).to(self.config.device)

        generated = self.config.generation_model.generate(
            **encoded_prompt,
            **self.config.gen_kwargs,
        )
        raw_generated_text = self.config.generation_tokenizer.decode(
            generated[0], skip_special_tokens=True
        )
        generated_text = self._ensure_prompt_prefixed_text(prompt, raw_generated_text)
        self._remember_generation(
            prompt=prompt,
            encoded_sequence=generated[0],
            full_text=generated_text,
            prompt_length=int(encoded_prompt["input_ids"].shape[-1]),
        )
        return generated_text

    def _model_logits(self, encoded_text: torch.Tensor, prompt: str | None = None) -> torch.Tensor:
        with torch.no_grad():
            if getattr(self.config.generation_model.config, "is_encoder_decoder", False):
                prompt_text = prompt if prompt is not None else self._last_prompt
                if not prompt_text:
                    raise ValueError("WaterMod detection for encoder-decoder models requires the source prompt.")
                encoded_prompt = self.config.generation_tokenizer(
                    prompt_text,
                    return_tensors="pt",
                    add_special_tokens=True,
                ).to(self.config.device)
                outputs = self.config.generation_model(
                    **encoded_prompt,
                    decoder_input_ids=encoded_text.unsqueeze(0),
                )
            else:
                outputs = self.config.generation_model(encoded_text.unsqueeze(0))
        if isinstance(outputs, dict):
            return outputs["logits"][0]
        return outputs.logits[0]

    def _compute_detection_details(
        self,
        encoded_text: torch.Tensor,
        score_start_index: int = 0,
        prompt: str | None = None,
        detection_mode: str = "verification",
        blind_threshold: float | None = None,
    ) -> Dict[str, Any]:
        effective_blind_threshold = (
            float(self.config.z_threshold)
            if blind_threshold is None
            else float(blind_threshold)
        )
        effective_start = max(int(score_start_index), self.config.prefix_length)
        if len(encoded_text) <= effective_start:
            return {
                "is_watermarked": False,
                "score": 0.0,
                "threshold": float(effective_blind_threshold if detection_mode == "blind" else self.config.z_threshold),
                "detection_mode": str(detection_mode),
                "blind_score": 0.0,
                "blind_z_score": 0.0,
                "blind_threshold": float(effective_blind_threshold),
                "blind_is_watermarked": False,
                "verification_is_watermarked": None if detection_mode == "blind" else False,
                "recovered_message": [],
                "recovered_message_base_k_str": "",
                "recovered_message_bits": "",
                "T": 0,
                "counts": [],
                "hit_flags": [-1] * len(encoded_text),
                "score_start_index": effective_start,
                "prompt_stripped": bool(score_start_index > 0),
            }

        logits_per_step = self._model_logits(encoded_text, prompt=prompt)
        counts: List[List[int]] = [
            [0] * self.config.k for _ in range(self.config.b_tilde)
        ]
        hit_flags = [-1] * effective_start
        num_trials = 0

        for token_index in range(effective_start, len(encoded_text)):
            prefix = encoded_text[:token_index]
            logits = logits_per_step[token_index - 1]
            rank = torch.argsort(logits, descending=True)

            position, _, _ = self.utils.choose_position(prefix)
            observed_digit = self.utils.observed_digit(rank, int(encoded_text[token_index]))
            if observed_digit is None:
                hit_flags.append(0)
                continue

            counts[position][observed_digit] += 1
            if detection_mode == "blind":
                hit_flags.append(-1)
            else:
                expected_digit = self.config.message_digits[position]
                hit_flags.append(int(observed_digit == expected_digit))
            num_trials += 1

        recovered_message = self.utils.recover_message(counts) if counts else []
        blind_hit_count = 0
        for position, digit_counts in enumerate(counts):
            if position < len(recovered_message):
                blind_hit_count += digit_counts[int(recovered_message[position])]
        blind_z_score = self.utils.z_score(blind_hit_count, num_trials)

        verification_z_score = None
        if detection_mode != "blind":
            verification_hit_count = 0
            for position, digit_counts in enumerate(counts):
                verification_hit_count += digit_counts[self.config.message_digits[position]]
            verification_z_score = self.utils.z_score(verification_hit_count, num_trials)

        decision_z_score = blind_z_score if detection_mode == "blind" else float(verification_z_score or 0.0)
        blind_is_watermarked = bool(blind_z_score >= effective_blind_threshold)
        verification_is_watermarked = (
            None
            if verification_z_score is None
            else bool(verification_z_score > self.config.z_threshold)
        )
        recovered_message_base_k_str = "".join(
            self.config._digit_to_char(digit) for digit in recovered_message
        )
        recovered_message_value = self.config._base_k_to_int(
            recovered_message, self.config.k
        ) if recovered_message else 0
        recovered_message_bits = self.config._int_to_bits(
            recovered_message_value,
            int(self.config.b),
        ) if recovered_message else ""

        return {
            "is_watermarked": bool(blind_is_watermarked if detection_mode == "blind" else verification_is_watermarked),
            "score": float(decision_z_score),
            "threshold": float(effective_blind_threshold if detection_mode == "blind" else self.config.z_threshold),
            "detection_mode": str(detection_mode),
            "blind_score": float(blind_z_score),
            "blind_z_score": float(blind_z_score),
            "blind_threshold": float(effective_blind_threshold),
            "z_score": float(decision_z_score),
            "blind_is_watermarked": bool(blind_is_watermarked),
            "verification_is_watermarked": verification_is_watermarked,
            "verification_z_score": float("nan") if verification_z_score is None else float(verification_z_score),
            "blind_hit_count": int(blind_hit_count),
            "recovered_message": recovered_message,
            "recovered_message_base_k_str": recovered_message_base_k_str,
            "recovered_message_bits": recovered_message_bits,
            "T": int(num_trials),
            "counts": counts,
            "hit_flags": hit_flags,
            "score_start_index": effective_start,
            "prompt_stripped": bool(score_start_index > 0),
        }

    def detect_watermark(
        self,
        text: str,
        return_dict: bool = True,
        *args,
        **kwargs,
    ):
        t0 = time.perf_counter()
        prompt = kwargs.pop("prompt", None)
        use_cached_ids = bool(kwargs.pop("use_cached_ids", True))
        detection_mode = str(kwargs.pop("detection_mode", "verification")).strip().lower()
        if detection_mode not in {"verification", "blind"}:
            raise ValueError("WaterMod detection_mode must be either 'verification' or 'blind'.")
        blind_threshold = kwargs.pop("blind_threshold", None)
        prepared_ids, score_start_index, prompt_stripped = self._prepare_detection_ids(
            text=text,
            prompt=prompt,
            use_cached_ids=use_cached_ids,
        )
        encoded_text = torch.tensor(prepared_ids, device=self.config.device)

        result = self._compute_detection_details(
            encoded_text,
            score_start_index=score_start_index,
            prompt=prompt,
            detection_mode=detection_mode,
            blind_threshold=blind_threshold,
        )
        result["prompt_stripped"] = prompt_stripped
        expected_bits = "" if detection_mode == "blind" else self.config.message_bits
        extracted_bits = str(result.get("recovered_message_bits", ""))
        result["expected_bits"] = expected_bits
        result["extracted_bits"] = extracted_bits
        result["bit_match_rate"] = (
            None
            if detection_mode == "blind"
            else self._bit_match_rate(expected_bits, extracted_bits)
        )
        result["detection_time_sec"] = float(time.perf_counter() - t0)
        result["detection_time"] = result["detection_time_sec"]
        if return_dict:
            return result
        return result["is_watermarked"], result["score"]

    def get_data_for_visualization(
        self,
        text: str,
        *args,
        **kwargs,
    ) -> DataForVisualization:
        prompt = kwargs.pop("prompt", None)
        use_cached_ids = bool(kwargs.pop("use_cached_ids", True))
        prepared_ids, score_start_index, _ = self._prepare_detection_ids(
            text=text,
            prompt=prompt,
            use_cached_ids=use_cached_ids,
        )
        encoded_text = torch.tensor(prepared_ids, device=self.config.device)
        detection_details = self._compute_detection_details(
            encoded_text,
            score_start_index=score_start_index,
            prompt=prompt,
        )
        display_start = score_start_index if prompt else 0
        decoded_tokens = [
            self.config.generation_tokenizer.decode([token_id.item()])
            for token_id in encoded_text
        ]
        return DataForVisualization(
            decoded_tokens[display_start:],
            detection_details["hit_flags"][display_start:],
        )
