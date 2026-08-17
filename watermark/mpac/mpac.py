from functools import partial
from math import ceil, floor
import time

from transformers import LogitsProcessorList

from ..base import BaseConfig, BaseWatermark
from utils.net_secret import get_net_secret_bit_length, resolve_net_secret_bits
from .core import WatermarkDetector, WatermarkLogitsProcessor
from utils.transformers_config import TransformersConfig
from visualize.data_for_visualization import DataForVisualization


class MPACConfig(BaseConfig):
    """Configuration adapter for the official MPAC implementation."""

    def initialize_parameters(self) -> None:
        cfg = self.config_dict

        net_secret_bit_length = get_net_secret_bit_length(cfg)
        if net_secret_bit_length is not None:
            old_message_length = int(cfg.get("message_length", net_secret_bit_length))
            old_code_length = int(cfg.get("code_length", old_message_length))
            code_ratio = float(old_code_length) / float(max(1, old_message_length))
            cfg["message_length"] = int(net_secret_bit_length)
            cfg["code_length"] = max(
                int(net_secret_bit_length),
                int(ceil(net_secret_bit_length * code_ratio)),
            )
            cfg["message"] = resolve_net_secret_bits(
                cfg,
                bit_length=net_secret_bit_length,
            )

        self.gamma = float(cfg["gamma"])
        self.delta = float(cfg["delta"])
        self.z_threshold = float(cfg.get("z_threshold", 4.0))
        self.hash_key = int(cfg.get("hash_key", 15485863))
        self.seeding_scheme = str(cfg.get("seeding_scheme", "lefthash"))
        self.select_green_tokens = bool(cfg.get("select_green_tokens", True))
        self.message_length = int(cfg.get("message_length", 4))
        self.code_length = int(cfg.get("code_length", self.message_length))
        self.base = int(cfg.get("base", 4))
        self.use_position_prf = bool(cfg.get("use_position_prf", True))
        self.use_fixed_position = bool(cfg.get("use_fixed_position", False))
        self.ignore_repeated_ngrams = bool(cfg.get("ignore_repeated_ngrams", False))
        self.normalizers = list(cfg.get("normalizers", ["unicode"]))
        self.store_spike_ents = bool(cfg.get("store_spike_ents", False))
        self.use_feedback = bool(cfg.get("use_feedback", False))
        self.feedback_args = dict(cfg.get("feedback_args", {}))

        raw_message = cfg.get("message", "0" * self.message_length)
        if isinstance(raw_message, list):
            raw_message = "".join(str(int(bit)) for bit in raw_message)
        self.message = str(raw_message).strip()
        if len(self.message) != self.message_length or any(bit not in "01" for bit in self.message):
            raise ValueError("MPAC `message` must be a binary string with length `message_length`.")

        max_partitions = floor(1 / self.gamma)
        effective_base = 2 if self.message_length <= 2 else self.base
        if max_partitions < effective_base:
            raise ValueError(
                f"MPAC requires floor(1 / gamma) >= base, but got gamma={self.gamma} and base={effective_base}."
            )

        decimal = int("1" * self.message_length, 2)
        self.converted_message_length = len(self._number_to_base(decimal, self.base))
        self.converted_message = self._convert_binary_to_base(self.message)

    @property
    def algorithm_name(self) -> str:
        return "MPAC"

    def _convert_binary_to_base(self, binary_message: str) -> str:
        decimal = int(binary_message, 2)
        converted = self._number_to_base(decimal, self.base)
        return converted.zfill(self.converted_message_length)

    @staticmethod
    def _number_to_base(number: int, base: int) -> str:
        if number == 0:
            return "0"

        digits = []
        while number:
            digits.append(str(number % base))
            number //= base
        return "".join(reversed(digits))


class MPAC(BaseWatermark):
    """MarkLLM wrapper around the official MPAC processor and detector."""

    def __init__(
        self,
        algorithm_config: str | MPACConfig,
        transformers_config: TransformersConfig | None = None,
        *args,
        **kwargs,
    ) -> None:
        if isinstance(algorithm_config, str):
            self.config = MPACConfig(algorithm_config, transformers_config, *args, **kwargs)
        elif isinstance(algorithm_config, MPACConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a MPACConfig instance")

        self.vocab = self._build_vocab()
        processor_kwargs = self._build_processor_kwargs()
        detector_kwargs = self._build_detector_kwargs()

        self.logits_processor = WatermarkLogitsProcessor(**processor_kwargs)
        self.detector = WatermarkDetector(**detector_kwargs)

        self._last_message = None
        self._last_sampled_positions = None
        self._last_generated_text = None
        self.last_generation_metadata = {}
        self._set_active_message(self.config.message)

    def _build_vocab(self) -> list[int]:
        tokenizer = self.config.generation_tokenizer
        if hasattr(tokenizer, "get_vocab"):
            try:
                vocab = list(tokenizer.get_vocab().values())
            except Exception:
                vocab = None
            else:
                if len(vocab) == self.config.vocab_size:
                    return vocab
        return list(range(self.config.vocab_size))

    def _build_processor_kwargs(self) -> dict:
        return {
            "vocab": self.vocab,
            "gamma": self.config.gamma,
            "delta": self.config.delta,
            "seeding_scheme": self.config.seeding_scheme,
            "select_green_tokens": self.config.select_green_tokens,
            "base": self.config.base,
            "message_length": self.config.message_length,
            "code_length": self.config.code_length,
            "use_position_prf": self.config.use_position_prf,
            "use_fixed_position": self.config.use_fixed_position,
            "device": self.config.device,
            "store_spike_ents": self.config.store_spike_ents,
            "use_feedback": self.config.use_feedback,
            "feedback_args": self.config.feedback_args,
        }

    def _build_detector_kwargs(self) -> dict:
        return {
            "vocab": self.vocab,
            "gamma": self.config.gamma,
            "seeding_scheme": self.config.seeding_scheme,
            "device": self.config.device,
            "tokenizer": self.config.generation_tokenizer,
            "z_threshold": self.config.z_threshold,
            "normalizers": self.config.normalizers,
            "ignore_repeated_ngrams": self.config.ignore_repeated_ngrams,
            "message_length": self.config.message_length,
            "base": self.config.base,
            "code_length": self.config.code_length,
            "use_position_prf": self.config.use_position_prf,
            "use_fixed_position": self.config.use_fixed_position,
        }

    def _normalize_message(self, message: str | list[int] | None) -> str:
        if message is None:
            return self.config.message
        if isinstance(message, list):
            message = "".join(str(int(bit)) for bit in message)
        message = str(message).strip()
        if len(message) != self.config.message_length or any(bit not in "01" for bit in message):
            raise ValueError(
                f"MPAC message must be a binary string of length {self.config.message_length}."
            )
        return message

    def _set_active_message(self, message: str | list[int] | None) -> str:
        active_message = self._normalize_message(message)
        self.logits_processor.set_message(active_message)
        self._last_message = active_message
        return active_message

    def _decode_pred_message(self, pred_message: str) -> str:
        decimal = int(pred_message, self.detector.base)
        decimal = min(decimal, 2 ** self.config.message_length - 1)
        return format(decimal, f"0{self.config.message_length}b")

    def _to_builtin(self, value):
        if isinstance(value, dict):
            return {key: self._to_builtin(val) for key, val in value.items()}
        if isinstance(value, list):
            return [self._to_builtin(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._to_builtin(item) for item in value)
        if hasattr(value, "item") and callable(getattr(value, "item")):
            try:
                return value.item()
            except Exception:
                return value
        return value

    def _resolve_cached_metadata_usage(self, text: str | None, requested):
        if requested in (True, False):
            return requested
        return bool(text is not None and text == self._last_generated_text)

    def generate_watermarked_text(self, prompt: str, *args, **kwargs) -> str:
        active_message = self._set_active_message(kwargs.pop("message", None))

        self.logits_processor.position_increment = 0
        generate_with_watermark = partial(
            self.config.generation_model.generate,
            logits_processor=LogitsProcessorList([self.logits_processor]),
            **self.config.gen_kwargs,
        )

        encoded_prompt = self.config.generation_tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True
        ).to(self.config.device)
        encoded_watermarked_text = generate_with_watermark(**encoded_prompt)
        watermarked_text = self.config.generation_tokenizer.batch_decode(
            encoded_watermarked_text, skip_special_tokens=True
        )[0]
        watermarked_text = self._ensure_prompt_prefixed_text(prompt, watermarked_text)

        sampled_positions_list = self.logits_processor.flush_position()
        sampled_positions = sampled_positions_list[0] if sampled_positions_list else ""
        self.logits_processor.position_increment = 0

        self.last_generation_metadata = {
            "message": active_message,
            "converted_message": self.logits_processor.converted_message,
            "sampled_positions": sampled_positions,
        }
        self._last_generated_text = watermarked_text
        self._last_sampled_positions = sampled_positions
        return watermarked_text

    def generate_unwatermarked_text(self, prompt: str, *args, **kwargs) -> str:
        del args
        generation_kwargs = dict(self.config.gen_kwargs)
        generation_kwargs.update(kwargs)
        encoded_prompt = self.config.generation_tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=True,
        ).to(self.config.device)
        encoded_unwatermarked_text = self.config.generation_model.generate(
            **encoded_prompt,
            **generation_kwargs,
        )
        unwatermarked_text = self.config.generation_tokenizer.batch_decode(
            encoded_unwatermarked_text,
            skip_special_tokens=True,
        )[0]
        return self._ensure_prompt_prefixed_text(prompt, unwatermarked_text)

    def detect_watermark(self, text: str, return_dict: bool = True, *args, **kwargs):
        t0 = time.perf_counter()
        detect_kwargs = dict(kwargs)
        include_raw_output = bool(detect_kwargs.pop("include_raw_output", False))
        detection_mode = str(detect_kwargs.pop("detection_mode", "verification")).strip().lower()
        if detection_mode not in {"verification", "blind"}:
            raise ValueError("MPAC detection_mode must be either 'verification' or 'blind'.")
        blind_threshold = float(detect_kwargs.pop("blind_threshold", self.config.z_threshold))
        use_cached_metadata = self._resolve_cached_metadata_usage(
            text, detect_kwargs.pop("use_cached_metadata", "auto")
        )
        if detection_mode == "blind":
            use_cached_metadata = False

        message = detect_kwargs.pop("message", None)
        if detection_mode == "blind":
            message = None
        if message is None and use_cached_metadata:
            message = self._last_message
        if message is not None:
            message = self._normalize_message(message)

        position = detect_kwargs.pop("position", None)
        if detection_mode == "blind":
            position = None
        if position is None and use_cached_metadata:
            position = self._last_sampled_positions

        self.detector.position_increment = 0
        if message is not None:
            detect_kwargs["message"] = message
        if position:
            detect_kwargs["position"] = position

        output = self.detector.detect(
            text=text,
            return_prediction=True,
            return_scores=True,
            convert_to_float=True,
            **detect_kwargs,
        )

        result = {
            "is_watermarked": bool(output.get("prediction", False)),
            "score": output.get("z_score"),
            "threshold": self.config.z_threshold,
            "detection_mode": detection_mode,
        }
        for key in ["z_score", "p_value", "confidence", "green_fraction", "num_tokens_scored", "num_green_tokens"]:
            if key in output:
                result[key] = output[key]

        pred_message = output.get("pred_message")
        if pred_message:
            result["pred_message_base_r"] = pred_message
            result["extracted_message"] = self._decode_pred_message(pred_message)
        if message is not None:
            result["expected_message"] = message
            extracted_message = result.get("extracted_message")
            if extracted_message is not None:
                result["message_match"] = extracted_message == message
            if "bit_acc" in output:
                result["bit_acc"] = output["bit_acc"]
        if position:
            result["expected_positions"] = position
        if "position_acc" in output:
            result["position_acc"] = output["position_acc"]
        if "sampled_positions" in output:
            result["sampled_positions"] = output["sampled_positions"]
        if "confidence_per_position" in output:
            result["confidence_per_position"] = output["confidence_per_position"]
        if "decoding_time" in output:
            result["decoding_time"] = output["decoding_time"]
        result["used_cached_metadata"] = use_cached_metadata

        expected_bits = "" if detection_mode == "blind" else (message if message is not None else self.config.message)
        extracted_bits = result.get("extracted_message", "")
        bit_match_rate = (
            None
            if detection_mode == "blind"
            else float(output.get("bit_acc", self._bit_match_rate(expected_bits, extracted_bits)))
        )
        blind_score = float(output.get("z_score", 0.0))
        blind_is_watermarked = bool(blind_score >= blind_threshold)
        if detection_mode == "blind":
            result["is_watermarked"] = bool(blind_is_watermarked)
            result["score"] = blind_score
            result["threshold"] = blind_threshold
        result["expected_bits"] = expected_bits
        result["extracted_bits"] = extracted_bits
        result["bit_match_rate"] = bit_match_rate
        result["blind_score"] = blind_score
        result["blind_z_score"] = blind_score
        result["blind_threshold"] = blind_threshold
        result["blind_is_watermarked"] = blind_is_watermarked
        result["verification_is_watermarked"] = (
            None if detection_mode == "blind" else bool(result["is_watermarked"])
        )
        result["detection_time_sec"] = float(time.perf_counter() - t0)
        result["detection_time"] = result["detection_time_sec"]

        if include_raw_output:
            result["raw_detection"] = output

        result = self._to_builtin(result)

        if return_dict:
            return result
        return result["is_watermarked"], result["score"]

    def get_data_for_visualization(self, text: str, *args, **kwargs):
        detect_kwargs = dict(kwargs)
        use_cached_metadata = self._resolve_cached_metadata_usage(
            text, detect_kwargs.pop("use_cached_metadata", "auto")
        )

        message = detect_kwargs.pop("message", None)
        if message is None and use_cached_metadata:
            message = self._last_message
        if message is not None:
            message = self._normalize_message(message)

        position = detect_kwargs.pop("position", None)
        if position is None and use_cached_metadata:
            position = self._last_sampled_positions

        self.detector.position_increment = 0
        if message is not None:
            detect_kwargs["message"] = message
        if position:
            detect_kwargs["position"] = position

        score_dict = self.detector.detect(
            text=text,
            return_prediction=False,
            return_scores=True,
            return_green_token_mask=True,
            **detect_kwargs,
        )

        encoded_text = self.config.generation_tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0].to(self.config.device)
        decoded_tokens = [
            self.config.generation_tokenizer.decode(token_id.item()) for token_id in encoded_text
        ]

        prefix_length = self.detector.context_width - int(self.detector.self_salt)
        green_mask = [int(flag) for flag in score_dict.get("green_token_mask", [])]
        highlight_values = [-1] * max(prefix_length, 0) + green_mask

        if len(highlight_values) < len(decoded_tokens):
            highlight_values.extend([-1] * (len(decoded_tokens) - len(highlight_values)))
        elif len(highlight_values) > len(decoded_tokens):
            highlight_values = highlight_values[: len(decoded_tokens)]

        return DataForVisualization(decoded_tokens, highlight_values)
