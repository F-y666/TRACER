from __future__ import annotations

import math
from functools import partial
from typing import Any, Sequence
import time

from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, LogitsProcessorList

from ..base import BaseConfig, BaseWatermark
from utils.net_secret import (
    chunk_bitstring_to_ints,
    get_net_secret_bit_length,
    largest_divisor_leq,
    resolve_net_secret_bits,
)
from .core import LMMessageModel, RepetitionPenaltyLogitsProcessor, SuppressEosProcessor, WmProcessorMessageModel
from utils.transformers_config import TransformersConfig


class BalanceMarkConfig(BaseConfig):
    """Configuration adapter for the official Balance-Marking implementation."""

    def initialize_parameters(self) -> None:
        cfg = self.config_dict

        net_secret_bit_length = get_net_secret_bit_length(cfg)
        if net_secret_bit_length is None:
            raise ValueError(
                "BalanceMark now requires net_secret_bit_length to derive message, "
                "message_code_len, and encode_ratio."
            )

        max_new_tokens = self.gen_kwargs.get("max_new_tokens", None)
        if max_new_tokens is None:
            raise ValueError(
                "BalanceMark requires max_new_tokens in generation kwargs to derive encode_ratio."
            )

        net_secret_bit_length = int(net_secret_bit_length)
        message_code_len = largest_divisor_leq(
            value=net_secret_bit_length,
            upper_bound=20,
        )
        net_secret_bits = resolve_net_secret_bits(cfg, bit_length=net_secret_bit_length)
        effective_encode_ratio = float(
            max(
                10,
                int(math.ceil(float(max_new_tokens) / float(net_secret_bit_length))),
            )
        )
        effective_encode_len = int(message_code_len * effective_encode_ratio)

        cfg["message_code_len"] = int(message_code_len)
        cfg["encode_ratio"] = float(effective_encode_ratio)
        cfg["net_secret_bit_length"] = int(net_secret_bit_length)
        cfg["net_secret_bits"] = str(net_secret_bits)
        cfg["secret_bits"] = str(net_secret_bits)
        cfg["message"] = chunk_bitstring_to_ints(
            net_secret_bits,
            chunk_size=message_code_len,
        )
        cfg["effective_message_code_len"] = int(message_code_len)
        cfg["effective_encode_ratio"] = float(effective_encode_ratio)
        cfg["effective_encode_len"] = int(effective_encode_len)
        cfg["message_capacity_tokens"] = int(net_secret_bit_length * effective_encode_ratio)

        self.delta = float(cfg.get("delta", 1.5))
        self.repeat_penalty = float(cfg.get("repeat_penalty", 1.5))
        self.seed = int(cfg.get("seed", 42))

        self.net_secret_bit_length = int(cfg["net_secret_bit_length"])
        self.net_secret_bits = str(cfg["net_secret_bits"])
        self.secret_bits = str(cfg["secret_bits"])
        self.effective_message_code_len = int(cfg["effective_message_code_len"])
        self.effective_encode_ratio = float(cfg["effective_encode_ratio"])
        self.effective_encode_len = int(cfg["effective_encode_len"])
        self.message_capacity_tokens = int(cfg["message_capacity_tokens"])

        self.message_code_len = int(self.effective_message_code_len)
        self.encode_ratio = float(self.effective_encode_ratio)
        self.encode_len = int(self.effective_encode_len)
        self.message = self._normalize_message(cfg.get("message", []))

        self.lm_prefix_len = int(cfg.get("lm_prefix_len", 10))
        self.lm_top_k = int(cfg.get("lm_top_k", -1))
        self.top_k = int(cfg.get("top_k", 1000))
        self.random_permutation_num = int(cfg.get("random_permutation_num", 100))
        self.max_confidence_lbd = float(cfg.get("max_confidence_lbd", 0.5))
        self.message_model_strategy = str(cfg.get("message_model_strategy", "vanilla"))
        self.hash_prefix_len = int(cfg.get("hash_prefix_len", 1))
        self.decode_batch_size = int(cfg.get("decode_batch_size", 16))

        self.public_lm_model_name = str(cfg.get("public_lm_model_name", "gpt2"))
        self.public_lm_tokenizer_name = str(cfg.get("public_lm_tokenizer_name", self.public_lm_model_name))
        self.public_lm_model = cfg.get("public_lm_model", None)
        self.public_lm_tokenizer = cfg.get("public_lm_tokenizer", None)
        self.public_lm_model_kwargs = dict(cfg.get("public_lm_model_kwargs", {}))
        self.public_lm_tokenizer_kwargs = dict(cfg.get("public_lm_tokenizer_kwargs", {}))

        self.suppress_eos = bool(cfg.get("suppress_eos", True))
        self.min_eos_suppression_length = int(cfg.get("min_eos_suppression_length", 10000))

        self._validate_message_values(self.message)

    @property
    def algorithm_name(self) -> str:
        return "BalanceMark"

    @staticmethod
    def _normalize_message(raw_message) -> list[int]:
        if raw_message is None:
            return []
        if isinstance(raw_message, str):
            stripped = raw_message.strip()
            if not stripped:
                return []
            return [int(part.strip()) for part in stripped.split(",") if part.strip()]
        if isinstance(raw_message, Sequence):
            return [int(item) for item in raw_message]
        raise TypeError("BalanceMark `message` must be a sequence of integers or a comma-separated string.")

    def _validate_message_values(self, message: Sequence[int]) -> None:
        max_message_value = 2 ** self.message_code_len
        for item in message:
            if item < 0 or item >= max_message_value:
                raise ValueError(
                    f"BalanceMark message ids must be in [0, {max_message_value}), but got {item}."
                )


class BalanceMark(BaseWatermark):
    """MarkLLM wrapper around the official Balance-Marking implementation."""

    def __init__(
        self,
        algorithm_config: str | BalanceMarkConfig,
        transformers_config: TransformersConfig | None = None,
        *args,
        **kwargs,
    ) -> None:
        if isinstance(algorithm_config, str):
            self.config = BalanceMarkConfig(algorithm_config, transformers_config, *args, **kwargs)
        elif isinstance(algorithm_config, BalanceMarkConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a BalanceMarkConfig instance")

        self.public_lm_model, self.public_lm_tokenizer = self._load_public_lm_components()
        self.message_model = LMMessageModel(
            tokenizer=self.config.generation_tokenizer,
            lm_model=self.public_lm_model,
            lm_tokenizer=self.public_lm_tokenizer,
            delta=self.config.delta,
            lm_prefix_len=self.config.lm_prefix_len,
            seed=self.config.seed,
            lm_topk=self.config.lm_top_k,
            message_code_len=self.config.message_code_len,
            random_permutation_num=self.config.random_permutation_num,
            hash_prefix_len=self.config.hash_prefix_len,
        )
        self.logits_processor = WmProcessorMessageModel(
            message=self.config.message,
            message_model=self.message_model,
            tokenizer=self.config.generation_tokenizer,
            encode_ratio=self.config.effective_encode_ratio,
            seed=self.config.seed,
            strategy=self.config.message_model_strategy,
            max_confidence_lbd=self.config.max_confidence_lbd,
            top_k=self.config.top_k,
        )
        self._sync_runtime_encoding_schedule()

        self._last_prompt = None
        self._last_message = list(self.config.message)
        self._last_generated_text = None
        self._last_completion_text = None
        self.last_generation_metadata = {}

        forced_bos_token_id = self.config.gen_kwargs.get("forced_bos_token_id", None)
        if hasattr(self.message_model, "set_forced_bos_token_id"):
            self.message_model.set_forced_bos_token_id(forced_bos_token_id)

    def _is_encoder_decoder_model(self) -> bool:
        model_config = getattr(self.config.generation_model, "config", None)
        return bool(getattr(model_config, "is_encoder_decoder", False))

    def _load_public_lm_components(self):
        if self.config.public_lm_model_name == "same":
            model = self.config.generation_model
            tokenizer = self.config.generation_tokenizer
        else:
            model = self.config.public_lm_model
            tokenizer = self.config.public_lm_tokenizer

            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(
                    self.config.public_lm_tokenizer_name,
                    **self.config.public_lm_tokenizer_kwargs,
                )
            if model is None:
                public_config = AutoConfig.from_pretrained(self.config.public_lm_model_name)
                public_model_loader = AutoModelForSeq2SeqLM if getattr(public_config, "is_encoder_decoder", False) else AutoModelForCausalLM
                model = public_model_loader.from_pretrained(
                    self.config.public_lm_model_name,
                    config=public_config,
                    **self.config.public_lm_model_kwargs,
                )

            should_move_model = not hasattr(model, "hf_device_map") and "device_map" not in self.config.public_lm_model_kwargs
            if should_move_model and hasattr(model, "to"):
                model = model.to(self.config.device)

        if hasattr(model, "eval"):
            model.eval()
        return model, tokenizer

    def _normalize_message(self, message) -> list[int]:
        normalized = self.config._normalize_message(self.config.message if message is None else message)
        self.config._validate_message_values(normalized)
        if len(normalized) == 0:
            raise ValueError("BalanceMark requires a non-empty message sequence.")
        return normalized

    def _set_active_message(self, message) -> list[int]:
        active_message = self._normalize_message(message)
        self.logits_processor.set_message(active_message)
        self._last_message = list(active_message)
        return active_message

    def _build_generation_processors(self):
        processors = []
        eos_token_id = getattr(self.config.generation_tokenizer, "eos_token_id", None)
        if self.config.suppress_eos and eos_token_id is not None:
            processors.append(
                SuppressEosProcessor(
                    min_length=self.config.min_eos_suppression_length,
                    eos_token_id=eos_token_id,
                )
            )
        processors.append(RepetitionPenaltyLogitsProcessor(float(self.config.repeat_penalty)))
        processors.append(self.logits_processor)
        return LogitsProcessorList(processors)

    def _sync_runtime_encoding_schedule(self) -> None:
        effective_encode_ratio = float(
            getattr(self.config, "effective_encode_ratio", self.config.encode_ratio)
        )
        effective_encode_len = int(
            getattr(
                self.config,
                "effective_encode_len",
                int(self.config.message_code_len * effective_encode_ratio),
            )
        )
        self.config.encode_ratio = effective_encode_ratio
        self.config.encode_len = effective_encode_len
        self.config.config_dict["encode_ratio"] = float(effective_encode_ratio)
        self.config.config_dict["effective_encode_ratio"] = float(effective_encode_ratio)
        self.config.config_dict["effective_encode_len"] = int(effective_encode_len)
        self.logits_processor.encode_ratio = effective_encode_ratio
        self.logits_processor.encode_len = effective_encode_len

    def _validate_message_capacity(self, active_message: Sequence[int], generation_kwargs: dict[str, Any]) -> None:
        max_new_tokens = generation_kwargs.get("max_new_tokens")
        if max_new_tokens is None:
            return
        effective_encode_len = int(
            getattr(self.logits_processor, "encode_len", getattr(self.config, "effective_encode_len", self.config.encode_len))
        )
        required_message_num = max(
            1,
            int(math.ceil(float(max_new_tokens) / float(effective_encode_len))),
        )
        if len(active_message) < required_message_num:
            raise ValueError(
                f"BalanceMark message length ({len(active_message)}) is smaller than the number of "
                f"message blocks implied by max_new_tokens ({required_message_num})."
            )

    def _strip_prompt_prefix(self, text: str, prompt: str | None = None) -> str:
        if self._last_generated_text is not None and text == self._last_generated_text and self._last_completion_text is not None:
            return self._last_completion_text
        for candidate in (prompt, self._last_prompt):
            if candidate and text.startswith(candidate):
                return text[len(candidate) :]
        return text

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        if not values:
            return 0.0
        return float(sum(values) / len(values))

    def generate_watermarked_text(self, prompt: str, *args, **kwargs) -> str:
        del args
        self._sync_runtime_encoding_schedule()
        active_message = self._set_active_message(kwargs.pop("message", None))
        generation_kwargs = dict(self.config.gen_kwargs)
        generation_kwargs.update(kwargs)
        generation_kwargs.pop("min_length", None)
        self._validate_message_capacity(active_message, generation_kwargs)
        is_encoder_decoder = self._is_encoder_decoder_model()
        if hasattr(self.message_model, "set_source_context"):
            self.message_model.set_source_context(prompt)

        generate_with_watermark = partial(
            self.config.generation_model.generate,
            logits_processor=self._build_generation_processors(),
            **generation_kwargs,
        )

        encoded_prompt = self.config.generation_tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=True,
        ).to(self.config.device)

        prompt_length = 0 if is_encoder_decoder else encoded_prompt["input_ids"].shape[-1]
        decoder_prefix_length = getattr(self.message_model, "decoder_prefix_length", 0) if is_encoder_decoder else prompt_length
        self.logits_processor.reset_state(start_length=prompt_length)
        if is_encoder_decoder:
            self.logits_processor.reset_state(start_length=decoder_prefix_length)

        encoded_watermarked_text = generate_with_watermark(**encoded_prompt)
        raw_watermarked_text = self.config.generation_tokenizer.batch_decode(
            encoded_watermarked_text,
            skip_special_tokens=True,
        )[0]
        if is_encoder_decoder:
            completion_text = raw_watermarked_text
        else:
            completion_text = self.config.generation_tokenizer.batch_decode(
                encoded_watermarked_text[:, prompt_length:],
                skip_special_tokens=True,
            )[0]
        watermarked_text = self._ensure_prompt_prefixed_text(prompt, raw_watermarked_text)

        self._last_prompt = prompt
        self._last_generated_text = watermarked_text
        self._last_completion_text = completion_text
        self.last_generation_metadata = {
            "message": active_message,
            "prompt_length": prompt_length,
            "generated_length": encoded_watermarked_text.shape[-1] - (0 if is_encoder_decoder else prompt_length),
            "completion_text": completion_text,
        }
        return watermarked_text

    def generate_unwatermarked_text(self, prompt: str, *args, **kwargs) -> str:
        del args
        generation_kwargs = dict(self.config.gen_kwargs)
        generation_kwargs.update(kwargs)
        is_encoder_decoder = self._is_encoder_decoder_model()
        if hasattr(self.message_model, "set_source_context"):
            self.message_model.set_source_context(prompt)

        encoded_prompt = self.config.generation_tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=True,
        ).to(self.config.device)
        prompt_length = 0 if is_encoder_decoder else encoded_prompt["input_ids"].shape[-1]

        encoded_unwatermarked_text = self.config.generation_model.generate(
            **encoded_prompt,
            **generation_kwargs,
        )
        raw_unwatermarked_text = self.config.generation_tokenizer.batch_decode(
            encoded_unwatermarked_text,
            skip_special_tokens=True,
        )[0]
        if is_encoder_decoder:
            completion_text = raw_unwatermarked_text
        else:
            completion_text = self.config.generation_tokenizer.batch_decode(
                encoded_unwatermarked_text[:, prompt_length:],
                skip_special_tokens=True,
            )[0]
        unwatermarked_text = self._ensure_prompt_prefixed_text(prompt, raw_unwatermarked_text)

        self._last_prompt = prompt
        self._last_generated_text = unwatermarked_text
        self._last_completion_text = completion_text
        self.last_generation_metadata = {
            "message": None,
            "prompt_length": prompt_length,
            "generated_length": encoded_unwatermarked_text.shape[-1] - prompt_length,
            "completion_text": completion_text,
        }
        return unwatermarked_text

    def detect_watermark(self, text: str, return_dict: bool = True, *args, **kwargs):
        t0 = time.perf_counter()
        del args
        self._sync_runtime_encoding_schedule()
        detection_mode = str(kwargs.pop("detection_mode", "verification")).strip().lower()
        if detection_mode not in {"verification", "blind"}:
            raise ValueError("BalanceMark detection_mode must be either 'verification' or 'blind'.")
        raw_message = kwargs.pop("message", self._last_message)
        target_message = [] if detection_mode == "blind" else self._normalize_message(raw_message)
        candidate_messages = kwargs.pop("candidate_messages", None)
        batch_size = int(kwargs.pop("batch_size", self.config.decode_batch_size))
        disable_tqdm = bool(kwargs.pop("disable_tqdm", True))
        non_analyze = bool(kwargs.pop("non_analyze", False))
        profile_decode = bool(kwargs.pop("profile_decode", False))
        prompt = kwargs.pop("prompt", None)
        include_raw = bool(kwargs.pop("include_raw", False))
        blind_threshold = float(kwargs.pop("blind_threshold", getattr(self.config, "blind_threshold", 4.0)))

        text_for_decode = self._strip_prompt_prefix(text, prompt=prompt)
        if hasattr(self.message_model, "set_source_context"):
            self.message_model.set_source_context(prompt if prompt is not None else self._last_prompt)

        decoded_messages, other_information = self.logits_processor.decode(
            text_for_decode,
            messages=candidate_messages,
            batch_size=batch_size,
            disable_tqdm=disable_tqdm,
            non_analyze=non_analyze,
            return_profile=profile_decode,
        )

        decode_profile = None
        if profile_decode:
            raw_log_probs, decoded_confidences, decode_profile = other_information
        else:
            raw_log_probs, decoded_confidences = other_information
        decoded_message_num = len(decoded_messages)
        available_message_num = (
            decoded_message_num
            if detection_mode == "blind"
            else min(decoded_message_num, len(target_message))
        )
        matched_flags = [
            decoded_messages[idx] == target_message[idx]
            for idx in range(available_message_num)
            if detection_mode != "blind"
        ]
        match_rate = float(sum(matched_flags) / available_message_num) if available_message_num > 0 else 0.0
        bit_width = int(self.config.message_code_len)
        compared_decoded = [int(x) for x in decoded_messages[:available_message_num]]
        compared_target = [] if detection_mode == "blind" else [int(x) for x in target_message[:available_message_num]]
        extracted_bits = "".join(format(item, f"0{bit_width}b") for item in compared_decoded)
        expected_bits = "".join(format(item, f"0{bit_width}b") for item in compared_target)
        bit_match_rate = None if detection_mode == "blind" else self._bit_match_rate(expected_bits, extracted_bits)
        avg_confidence = self._mean([float(item[2]) for item in decoded_confidences[:available_message_num]])
        margins = [float(item[1]) for item in decoded_confidences[:available_message_num]]
        top1_counts = [float(item[0]) for item in decoded_confidences[:available_message_num]]
        denom = math.sqrt(float(max(1, available_message_num) * max(1, int(self.config.encode_len))))
        blind_score = float(sum(margins) / denom) if available_message_num > 0 else 0.0
        blind_is_watermarked = bool(available_message_num > 0 and blind_score >= blind_threshold)
        verification_is_watermarked = bool(available_message_num > 0 and all(matched_flags)) if detection_mode != "blind" else None
        is_watermarked = bool(blind_is_watermarked if detection_mode == "blind" else verification_is_watermarked)
        detection_time_sec = float(time.perf_counter() - t0)

        result = {
            "is_watermarked": is_watermarked,
            "score": float(blind_score if detection_mode == "blind" else match_rate),
            "threshold": float(blind_threshold) if detection_mode == "blind" else 1.0,
            "detection_mode": detection_mode,
            "blind_score": float(blind_score),
            "blind_z_score": float(blind_score),
            "blind_threshold": float(blind_threshold),
            "blind_is_watermarked": bool(blind_is_watermarked),
            "verification_is_watermarked": verification_is_watermarked,
            "expected_bits": expected_bits,
            "extracted_bits": extracted_bits,
            "bit_match_rate": bit_match_rate,
            "detection_time_sec": detection_time_sec,
            "detection_time": detection_time_sec,
            "match_rate": match_rate,
            "avg_decoded_probability": avg_confidence,
            "blind_margin_sum": float(sum(margins)),
            "blind_margin_mean": self._mean(margins),
            "blind_margin_min": min(margins) if margins else 0.0,
            "blind_top1_count_mean": self._mean(top1_counts),
            "blind_top1_count_min": min(top1_counts) if top1_counts else 0.0,
            "decoded_message": decoded_messages,
            "target_message": target_message,
            "compared_target_message": target_message[:available_message_num],
            "decoded_message_confidence": decoded_confidences,
            "available_message_num": available_message_num,
            "decoded_message_num": decoded_message_num,
            "decoded_text": text_for_decode,
        }
        if decode_profile is not None:
            result["decode_profile"] = decode_profile
        if include_raw:
            result["raw_log_probs"] = raw_log_probs

        if return_dict:
            return result
        return is_watermarked, match_rate

    def get_data_for_visualization(self, text: str, *args, **kwargs):
        raise NotImplementedError(
            "BalanceMark visualization is not implemented yet. The official repository focuses on "
            "generation and message decoding rather than token-level visualization."
        )
