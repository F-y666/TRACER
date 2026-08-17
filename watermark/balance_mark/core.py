from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import time
from typing import Iterable, Optional, Union

import torch
from tqdm import tqdm
from transformers import LogitsProcessor, PreTrainedTokenizer, PreTrainedTokenizerFast

HfTokenizer = Union[PreTrainedTokenizerFast, PreTrainedTokenizer]


def _sync_device_if_needed(device) -> None:
    if device is None:
        return
    resolved = device if isinstance(device, torch.device) else torch.device(device)
    if resolved.type == "cuda":
        torch.cuda.synchronize(resolved)
    elif resolved.type == "mps" and bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available():
        try:
            torch.mps.synchronize()
        except Exception:
            pass


def Hash1(key: torch.Tensor) -> torch.Tensor:
    key = (~key) + (key << 21)
    key = key ^ (key >> 24)
    key = (key + (key << 3)) + (key << 8)
    key = key ^ (key >> 14)
    key = (key + (key << 2)) + (key << 4)
    key = key ^ (key >> 28)
    key = key + (key << 31)
    return key


def random_shuffle(key, n: int, device) -> torch.Tensor:
    idxs = torch.arange(n, device=device)
    if not isinstance(key, int) and len(key) > 1:
        key = key.unsqueeze(1)
        idxs = idxs.unsqueeze(0)
    values = Hash1(key * n + idxs)
    idxs = torch.sort(values, stable=True, dim=-1)[1]
    return idxs


class TextTooShortError(Exception):
    pass


class BaseMessageModelFast(ABC):
    def __init__(self, seed: int, message_code_len: int = 10):
        self.seed = seed
        self.message_code_len = message_code_len

    @property
    def seed(self) -> int:
        return self._seed

    @seed.setter
    def seed(self, value: int):
        self._seed = value
        self.set_random_state()

    def set_random_state(self):
        warnings.warn("set_random_state is not implemented for this processor")

    @abstractmethod
    def cal_log_Ps(self, x_prefix: torch.LongTensor, x_cur: torch.Tensor, messages: torch.Tensor) -> torch.Tensor:
        pass


class RepetitionPenaltyLogitsProcessor(LogitsProcessor):
    """Official codable-watermarking repetition penalty variant."""

    def __init__(self, penalty: float):
        if not isinstance(penalty, float) or penalty < 0:
            raise ValueError(f"`penalty` has to be a non-negative float, but is {penalty}")
        self.penalty = penalty

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        score = torch.gather(scores, 1, input_ids)
        score = score - self.penalty
        scores.scatter_(1, input_ids, score)
        return scores


class SuppressEosProcessor(LogitsProcessor):
    """
    Lightweight EOS suppression used to mirror the official repo's
    `MinLengthLogitsProcessor(min_length=10000, eos_token_id=...)`
    behavior without relying on `torch.isin`, which can break on MPS.
    """

    def __init__(self, min_length: int, eos_token_id):
        self.min_length = int(min_length)
        if eos_token_id is None:
            self.eos_token_ids = []
        elif isinstance(eos_token_id, int):
            self.eos_token_ids = [int(eos_token_id)]
        else:
            self.eos_token_ids = [int(token_id) for token_id in eos_token_id]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[-1] >= self.min_length or len(self.eos_token_ids) == 0:
            return scores
        scores[:, self.eos_token_ids] = -float("inf")
        return scores


def _tokenizer_vocab_items(tokenizer: HfTokenizer):
    if hasattr(tokenizer, "vocab") and getattr(tokenizer, "vocab") is not None:
        return tokenizer.vocab.items()
    return tokenizer.get_vocab().items()


class LMPredictions:
    def __init__(self, public_lm_probs: torch.Tensor, delta: float, top_k: int = -1, cache_A: bool = True):
        assert public_lm_probs.dim() == 2

        self.public_lm_probs = public_lm_probs
        self.top_k = top_k
        if self.top_k > 0:
            raise NotImplementedError
        self.vocab_size = public_lm_probs.shape[-1]
        self.cache_A = cache_A
        self.delta = delta

    @property
    def topk_indices(self) -> torch.Tensor:
        if self.top_k == -1:
            raise ValueError("topk is not set")
        if hasattr(self, "_topk_indices"):
            return self._topk_indices
        self._topk_indices = torch.topk(self.public_lm_probs, self.top_k, dim=-1).indices
        return self._topk_indices

    @property
    def topk_public_lm_probs(self) -> torch.Tensor:
        if self.top_k == -1:
            raise ValueError("topk is not set")
        if hasattr(self, "_topk_public_lm_probs"):
            return self._topk_public_lm_probs
        self._topk_public_lm_probs = torch.gather(self.public_lm_probs, -1, self.topk_indices)
        self._topk_public_lm_probs = self._topk_public_lm_probs / self._topk_public_lm_probs.sum(
            -1, keepdim=True
        )
        return self._topk_public_lm_probs

    def P_message_single(self, seeds: torch.Tensor) -> torch.Tensor:
        single_lm_probs = self.topk_public_lm_probs if self.top_k > 0 else self.public_lm_probs

        assert seeds.dim() == 1 and seeds.numel() == single_lm_probs.shape[0]

        shuffle_idxs = random_shuffle(
            key=seeds,
            n=self.top_k if self.top_k > 0 else self.vocab_size,
            device=self.public_lm_probs.device,
        )

        if shuffle_idxs.dim() == 1:
            shuffle_idxs = shuffle_idxs.unsqueeze(0)
        shuffled_lm_probs = single_lm_probs.gather(-1, shuffle_idxs)

        shuffled_lm_probs_black_mask = (
            (shuffled_lm_probs.cumsum(-1) < 0.5).to(dtype=single_lm_probs.dtype)
            * single_lm_probs.new_tensor(-self.delta)
        )
        p_message = single_lm_probs.scatter_(dim=-1, index=shuffle_idxs, src=shuffled_lm_probs_black_mask)

        return p_message

    def is_in_As_for_message(self, batch_idx: int, seeds: torch.Tensor, x_cur_idx: int) -> torch.Tensor:
        assert seeds.dim() == 1

        shuffle_idxs = random_shuffle(
            key=seeds,
            n=self.top_k if self.top_k > 0 else self.vocab_size,
            device=self.public_lm_probs.device,
        )

        if shuffle_idxs.dim() == 1:
            shuffle_idxs = shuffle_idxs.unsqueeze(0)

        single_lm_probs = self.topk_public_lm_probs[batch_idx : batch_idx + 1] if self.top_k > 0 else self.public_lm_probs[batch_idx : batch_idx + 1]
        single_lm_probs = single_lm_probs.expand(shuffle_idxs.shape[0], -1)
        shuffled_lm_probs = single_lm_probs.gather(-1, shuffle_idxs)

        eq_mask = torch.eq(shuffle_idxs, x_cur_idx)
        left_mask = 1 - eq_mask.cumsum(-1) + eq_mask
        isinAs = (shuffled_lm_probs * left_mask).sum(-1) >= 0.5
        return isinAs


class SeedCacher:
    def __init__(self):
        self._cache = []
        self._curs = []

    def add(self, seeds):
        self._cache.extend(seeds)

    def add_cur(self, cur):
        self._curs.extend(cur)

    def clear(self):
        self._cache = []
        self._curs = []

    def data(self):
        return self._cache, self._curs


class LMMessageModel(BaseMessageModelFast):
    def __init__(
        self,
        tokenizer: HfTokenizer,
        lm_model,
        lm_tokenizer: HfTokenizer,
        delta: float,
        lm_prefix_len: int,
        seed: int = 42,
        lm_topk: int = 1000,
        message_code_len: int = 10,
        random_permutation_num: int = 100,
        hash_prefix_len: int = 1,
        hash_fn=Hash1,
    ):
        super().__init__(seed, message_code_len)
        self.tokenizer = tokenizer
        self.lm_model = lm_model
        self.lm_tokenizer = lm_tokenizer
        if self.lm_tokenizer.pad_token is None:
            self.lm_tokenizer.pad_token = self.lm_tokenizer.eos_token
        self.delta = delta
        self.lm_prefix_len = lm_prefix_len
        self.message_code_len = message_code_len
        self.lm_top_k = lm_topk
        if self.lm_top_k > 0:
            raise NotImplementedError
        self.hash_prefix_len = hash_prefix_len
        self.hash_fn = hash_fn
        self.random_permutation_num = random_permutation_num
        self.is_encoder_decoder = bool(getattr(getattr(self.lm_model, "config", None), "is_encoder_decoder", False))
        self.forced_bos_token_id = None
        self.tokenizer_id_2_lm_tokenizer_id_list = self.construct_tokenizer_id_2_lm_tokenizer_id_list()
        self.random_permutation_idxs = torch.arange(self.random_permutation_num).unsqueeze(0)
        self.max_vocab_size = 100000
        self.seed_cacher = SeedCacher()
        self.source_context = None
        self.decoder_prefix_ids = self._default_decoder_prefix_ids()

    @property
    def random_delta(self):
        return self.delta * 1.0

    @property
    def device(self):
        return self.lm_model.device

    def set_random_state(self):
        pass

    def _default_decoder_prefix_ids(self):
        if not self.is_encoder_decoder:
            return []
        model_config = getattr(self.lm_model, "config", None)
        decoder_start_token_id = getattr(model_config, "decoder_start_token_id", None)
        if decoder_start_token_id is None:
            decoder_start_token_id = getattr(self.lm_tokenizer, "bos_token_id", None)
        if decoder_start_token_id is None:
            decoder_start_token_id = getattr(self.lm_tokenizer, "eos_token_id", None)
        if decoder_start_token_id is None:
            raise ValueError("BalanceMark seq2seq mode requires decoder_start_token_id, bos_token_id, or eos_token_id.")
        prefix_ids = [int(decoder_start_token_id)]
        if self.forced_bos_token_id is not None and int(self.forced_bos_token_id) != prefix_ids[-1]:
            prefix_ids.append(int(self.forced_bos_token_id))
        return prefix_ids

    @property
    def decoder_prefix_length(self) -> int:
        if not self.is_encoder_decoder:
            return 0
        return max(1, len(self.decoder_prefix_ids))

    def set_forced_bos_token_id(self, forced_bos_token_id):
        self.forced_bos_token_id = None if forced_bos_token_id is None else int(forced_bos_token_id)
        self.decoder_prefix_ids = self._default_decoder_prefix_ids()

    def set_source_context(self, source_text: Optional[str]):
        if not self.is_encoder_decoder:
            self.source_context = None
            return
        if not source_text:
            self.source_context = None
            return
        encodings = self.lm_tokenizer(
            source_text,
            return_tensors="pt",
            add_special_tokens=True,
        )
        self.source_context = {key: value.to(self.lm_model.device) for key, value in encodings.items()}

    def construct_tokenizer_id_2_lm_tokenizer_id_list(self):
        tokenizer_id_2_lm_tokenizer_id_list = torch.zeros(len(self.tokenizer), dtype=torch.long)
        for token, token_id in _tokenizer_vocab_items(self.tokenizer):
            tokenizer_id_2_lm_tokenizer_id_list[token_id] = self.lm_tokenizer.convert_tokens_to_ids(token)
        return tokenizer_id_2_lm_tokenizer_id_list.to(self.lm_model.device)

    def check_x_prefix_x_cur_messages(
        self,
        x_prefix: Optional[torch.Tensor] = None,
        x_cur: Optional[torch.Tensor] = None,
        messages: Optional[torch.Tensor] = None,
    ):
        if x_prefix is not None:
            assert x_prefix.dim() == 2
        if x_cur is not None:
            assert x_cur.dim() == 2
        if messages is not None:
            assert messages.dim() == 1
        if x_prefix is not None and x_cur is not None:
            assert x_prefix.shape[0] == x_cur.shape[0]

    def _left_pad_and_truncate_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be a 2D tensor.")
        if input_ids.shape[1] < self.lm_prefix_len:
            warnings.warn("TextTooShortError")
        input_ids = input_ids[:, -self.lm_prefix_len :]
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        else:
            attention_mask = attention_mask[:, -self.lm_prefix_len :]
        if self.lm_tokenizer.pad_token_id is None:
            pad_token_id = self.lm_tokenizer.eos_token_id
        else:
            pad_token_id = self.lm_tokenizer.pad_token_id
        return {
            "input_ids": input_ids.to(self.lm_model.device),
            "attention_mask": attention_mask.to(self.lm_model.device),
            "pad_token_id": int(pad_token_id),
        }

    def get_lm_predictions(self, strings, return_log_softmax: bool = False, input_lm_token_ids: bool = False):
        if input_lm_token_ids:
            if isinstance(strings, torch.Tensor):
                encodings = self._left_pad_and_truncate_ids(strings.to(dtype=torch.long))
            else:
                input_ids = torch.tensor(strings, dtype=torch.long, device=self.lm_model.device)
                if input_ids.dim() == 1:
                    input_ids = input_ids.unsqueeze(0)
                encodings = self._left_pad_and_truncate_ids(input_ids)
        else:
            original_padding_side = self.lm_tokenizer.padding_side
            self.lm_tokenizer.padding_side = "left"
            tokenized = self.lm_tokenizer(strings, return_tensors="pt", padding=True, add_special_tokens=False)
            self.lm_tokenizer.padding_side = original_padding_side
            encodings = self._left_pad_and_truncate_ids(tokenized["input_ids"], tokenized["attention_mask"])

        input_ids = encodings["input_ids"]
        attention_mask = encodings["attention_mask"]

        if self.is_encoder_decoder:
            if self.source_context is None:
                raise ValueError("BalanceMark seq2seq decoding requires source context. Pass prompt=source_text.")
            prefix_ids = torch.tensor(
                self.decoder_prefix_ids,
                device=input_ids.device,
                dtype=input_ids.dtype,
            ).unsqueeze(0).expand(input_ids.shape[0], -1)
            decoder_input_ids = torch.cat([prefix_ids, input_ids], dim=1)
            decoder_attention_mask = torch.ones_like(decoder_input_ids, dtype=torch.long)

            source_input_ids = self.source_context["input_ids"].expand(input_ids.shape[0], -1)
            source_attention_mask = self.source_context.get("attention_mask")
            if source_attention_mask is not None:
                source_attention_mask = source_attention_mask.expand(input_ids.shape[0], -1)
            with torch.no_grad():
                logits = self.lm_model(
                    input_ids=source_input_ids,
                    attention_mask=source_attention_mask,
                    decoder_input_ids=decoder_input_ids,
                    decoder_attention_mask=decoder_attention_mask,
                ).logits
            final_pos = decoder_attention_mask.sum(dim=1) - 1
        else:
            causal_encodings = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            with torch.no_grad():
                logits = self.lm_model(**causal_encodings).logits
            final_pos = attention_mask.sum(dim=1) - 1
        logits = logits[torch.arange(logits.shape[0], device=logits.device), final_pos]
        if return_log_softmax:
            return torch.log_softmax(logits, dim=-1)
        return torch.softmax(logits, dim=-1)

    def get_x_prefix_seed_element(self, x_prefix, transform: bool):
        self.check_x_prefix_x_cur_messages(x_prefix=x_prefix)
        if x_prefix.shape[1] < self.hash_prefix_len:
            raise TextTooShortError
        x_prefix = x_prefix[:, -self.hash_prefix_len :]
        if transform:
            x_prefix = self.tokenizer_id_2_lm_tokenizer_id_list[x_prefix]
        seed_elements = [tuple(_.tolist()) for _ in x_prefix]
        return seed_elements

    def get_x_prefix_seeds(self, x_prefix, transform: bool):
        self.check_x_prefix_x_cur_messages(x_prefix=x_prefix)
        seed_elements = self.get_x_prefix_seed_element(x_prefix, transform=transform)
        seeds = torch.tensor([hash(seed_element + (self.seed,)) for seed_element in seed_elements], device=x_prefix.device)
        self.seed_cacher.add(seeds.tolist())
        return seeds

    def get_x_prefix_A_seeds(self, x_prefix_seeds: torch.Tensor, random_permutation_idxs: torch.Tensor = None):
        assert x_prefix_seeds.dim() == 1
        if random_permutation_idxs is not None:
            assert random_permutation_idxs.dim() == 2
            assert random_permutation_idxs.shape[0] == 1 or x_prefix_seeds.shape[0] == random_permutation_idxs.shape[0]

        if random_permutation_idxs is None:
            self.random_permutation_idxs = self.random_permutation_idxs.to(x_prefix_seeds.device)
            random_permutation_idxs = self.random_permutation_idxs
        else:
            random_permutation_idxs = random_permutation_idxs.to(x_prefix_seeds.device)
        seeds = self.hash_fn(x_prefix_seeds.unsqueeze(1) * self.random_permutation_num + random_permutation_idxs)
        return seeds

    def get_x_prefix_and_message_seeds(self, messages: torch.Tensor, x_prefix_seeds: torch.Tensor):
        seeds = (x_prefix_seeds % (2 ** (32 - self.message_code_len))).unsqueeze(1)
        seeds = seeds * (2 ** self.message_code_len) + messages.unsqueeze(0)
        seeds = self.hash_fn(seeds)
        return seeds

    def get_x_prefix_and_message_and_x_cur_seeds(
        self,
        x_prefix: torch.Tensor,
        messages: torch.Tensor,
        x_cur: torch.Tensor,
        x_prefix_seeds: torch.Tensor,
        x_prefix_and_message_seeds: torch.Tensor = None,
    ):
        assert x_cur.dim() == 2 and x_prefix.dim() == 2
        if x_prefix_and_message_seeds is None:
            x_prefix_and_message_seeds = self.get_x_prefix_and_message_seeds(messages, x_prefix_seeds)
        x_prefix_and_message_and_x_cur_seeds = self.hash_fn(
            x_prefix_and_message_seeds.unsqueeze(-1) * self.max_vocab_size + x_cur.unsqueeze(1)
        )
        return x_prefix_and_message_and_x_cur_seeds

    def cal_log_P_with_single_message(
        self,
        x_prefix: torch.LongTensor,
        x_cur: torch.Tensor,
        messages: torch.Tensor,
        lm_predictions: Optional[torch.Tensor],
        transform_x_cur: bool = True,
    ) -> torch.Tensor:
        assert messages.numel() == 1
        self.check_x_prefix_x_cur_messages(x_prefix=x_prefix, x_cur=x_cur, messages=messages)

        if transform_x_cur:
            x_cur = self.tokenizer_id_2_lm_tokenizer_id_list[x_cur]

        x_prefix_seeds = self.get_x_prefix_seeds(x_prefix, transform=True)
        x_prefix_and_message_seeds = self.get_x_prefix_and_message_seeds(messages, x_prefix_seeds=x_prefix_seeds)

        lm_predictions = LMPredictions(lm_predictions, delta=self.delta, top_k=self.lm_top_k, cache_A=False)
        x_prefix_and_message_idxs = x_prefix_and_message_seeds % self.random_permutation_num
        x_prefix_and_A_seeds = self.get_x_prefix_A_seeds(
            x_prefix_seeds=x_prefix_seeds, random_permutation_idxs=x_prefix_and_message_idxs
        )

        if self.lm_top_k > 0:
            raise NotImplementedError
        assert x_prefix_and_A_seeds.shape[1] == 1
        all_log_Ps = lm_predictions.P_message_single(seeds=x_prefix_and_A_seeds[:, 0])
        log_Ps = all_log_Ps.gather(dim=1, index=x_cur)
        log_Ps = log_Ps.unsqueeze(1)
        return log_Ps

    def cal_log_P_with_single_x_cur(
        self,
        x_prefix: torch.LongTensor,
        x_cur: torch.Tensor,
        messages: torch.Tensor,
        lm_predictions: Optional[torch.Tensor],
    ):
        assert x_cur.shape[1] == 1

        x_prefix_seeds = self.get_x_prefix_seeds(x_prefix, transform=False)

        lm_predictions = LMPredictions(lm_predictions, delta=self.delta, top_k=self.lm_top_k, cache_A=False)
        x_prefix_and_A_seeds = self.get_x_prefix_A_seeds(x_prefix_seeds=x_prefix_seeds)
        x_prefix_and_message_seeds = self.get_x_prefix_and_message_seeds(messages, x_prefix_seeds=x_prefix_seeds)
        x_prefix_and_message_idxs = x_prefix_and_message_seeds % self.random_permutation_num
        log_Ps = []
        for batch_idx in range(x_prefix.shape[0]):
            if self.lm_top_k < 0:
                x_cur_idx = int(x_cur[batch_idx, 0])
            else:
                x_cur_idx = torch.where(lm_predictions.topk_indices[batch_idx] == x_cur[batch_idx, 0])[0]
                if len(x_cur_idx) > 0:
                    x_cur_idx = int(x_cur_idx[0])
                else:
                    x_cur_idx = None
            if x_cur_idx is not None:
                in_A_s = lm_predictions.is_in_As_for_message(
                    batch_idx=batch_idx, seeds=x_prefix_and_A_seeds[batch_idx], x_cur_idx=x_cur_idx
                )
                is_in_certain_A = torch.gather(in_A_s, 0, x_prefix_and_message_idxs[batch_idx])
                single_log_Ps = (
                    is_in_certain_A.to(dtype=lm_predictions.public_lm_probs.dtype)
                    * lm_predictions.public_lm_probs.new_tensor(self.delta)
                )
                single_log_Ps = single_log_Ps.reshape(1, -1, 1)
            else:
                raise NotImplementedError
            log_Ps.append(single_log_Ps)
        log_Ps = torch.cat(log_Ps, dim=0)
        return log_Ps

    def cal_log_Ps(self, x_prefix: torch.LongTensor, x_cur: torch.Tensor, messages: torch.Tensor, lm_predictions: torch.Tensor):
        self.check_x_prefix_x_cur_messages(x_prefix, x_cur, messages)
        assert x_prefix.shape[0] == lm_predictions.shape[0]

        if messages.numel() == 1:
            return self.cal_log_P_with_single_message(x_prefix, x_cur, messages, lm_predictions)
        if x_cur.shape[1] == 1:
            return self.cal_log_P_with_single_x_cur(x_prefix, x_cur, messages, lm_predictions)
        raise NotImplementedError


def convert_input_ids_to_key(input_ids):
    if len(input_ids.shape) == 2:
        assert input_ids.shape[0] == 1
        input_ids = input_ids[0]
    return tuple(input_ids.tolist())


@dataclass
class SeqState:
    input_ids: torch.LongTensor = None
    log_probs: torch.FloatTensor = None
    next_lm_predictions: torch.FloatTensor = None

    def key(self):
        return convert_input_ids_to_key(self.input_ids)


@dataclass
class SeqStateDict:
    message_model: LMMessageModel
    messages: torch.LongTensor
    seq_states: Iterable[SeqState] = field(default_factory=list)

    def __post_init__(self):
        self.seq_states_dict = {seq_state.key(): seq_state for seq_state in self.seq_states}

    def find(self, input_ids):
        if len(input_ids.shape) == 2:
            assert input_ids.shape[0] == 1
            input_ids = input_ids[0]
        key = convert_input_ids_to_key(input_ids)
        return self.seq_states_dict.get(key, None)

    def clear(self):
        self.seq_states_dict.clear()

    def refresh(self):
        if len(self.seq_states_dict) == 0:
            return
        cur_length = max(len(seq_state.input_ids) for seq_state in self.seq_states_dict.values())
        self.seq_states_dict = {
            key: seq_state
            for key, seq_state in self.seq_states_dict.items()
            if len(seq_state.input_ids) >= cur_length - 1
        }

    def update(self, input_ids, next_lm_predictions):
        if self.messages.device != input_ids.device:
            self.messages = self.messages.to(input_ids.device)
        if len(input_ids.shape) == 2:
            assert input_ids.shape[0] == 1
            input_ids = input_ids[0]
        key = convert_input_ids_to_key(input_ids[:-1])
        seq_state = self.seq_states_dict.get(key, SeqState())
        if seq_state.next_lm_predictions is not None:
            try:
                new_log_probs = self.message_model.cal_log_Ps(
                    input_ids.unsqueeze(0)[:, :-1],
                    messages=self.messages,
                    x_cur=input_ids[-1].reshape(1, 1),
                    lm_predictions=seq_state.next_lm_predictions,
                )
                new_log_probs = new_log_probs.squeeze()
                log_probs = seq_state.log_probs + new_log_probs if seq_state.log_probs is not None else new_log_probs
            except TextTooShortError:
                log_probs = None
        else:
            log_probs = None
        new_seq_state = SeqState(input_ids=input_ids, log_probs=log_probs, next_lm_predictions=next_lm_predictions)
        self.seq_states_dict[new_seq_state.key()] = new_seq_state


class WmProcessorBase(ABC):
    def __init__(self, seed: int = 42):
        self.seed = seed

    def set_random_state(self):
        warnings.warn("set_random_state is not implemented for this processor")

    @property
    def seed(self):
        return self._seed

    @seed.setter
    def seed(self, value: int):
        self._seed = value
        self.set_random_state()

    @abstractmethod
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        pass


class WmProcessorMessageModel(WmProcessorBase):
    def __init__(
        self,
        message,
        message_model: LMMessageModel,
        tokenizer,
        encode_ratio: float = 10.0,
        seed: int = 42,
        strategy: str = "vanilla",
        max_confidence_lbd: float = 0.2,
        top_k: int = 1000,
    ):
        super().__init__(seed=seed)
        self.message_model: LMMessageModel = message_model
        self.message_code_len = self.message_model.message_code_len
        self.encode_ratio = encode_ratio
        self.encode_len = int(self.message_code_len * self.encode_ratio)
        self.start_length = 0
        self.tokenizer = tokenizer
        self.top_k = top_k
        self.lm_prefix_len = self.message_model.lm_prefix_len
        if hasattr(self.message_model, "tokenizer"):
            assert self.message_model.tokenizer == tokenizer
        self.strategy = strategy
        if self.strategy in ["max_confidence", "max_confidence_updated"]:
            self.seq_state_dict = SeqStateDict(
                seq_states=[],
                message_model=self.message_model,
                messages=torch.arange(2 ** self.message_code_len),
            )
            self.max_confidence_lbd = max_confidence_lbd
        self.set_message(message)

    def set_random_state(self):
        pass

    def set_message(self, message):
        if not isinstance(message, torch.Tensor):
            message = torch.tensor(message)
        self.message = message

    def reset_state(self, start_length: Optional[int] = None):
        if start_length is not None:
            self.start_length = int(start_length)
        if hasattr(self.message_model, "seed_cacher"):
            self.message_model.seed_cacher.clear()
        if hasattr(self, "seq_state_dict"):
            self.seq_state_dict.clear()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.message.device != input_ids.device:
            self.message = self.message.to(input_ids.device)
        try:
            input_ids = input_ids[:, self.start_length :]
            if input_ids.shape[1] < self.lm_prefix_len:
                raise TextTooShortError
            message_len = input_ids.shape[1] - self.lm_prefix_len
            cur_message = self.message[message_len // self.encode_len]
            cur_message = cur_message.reshape(-1)
            if message_len % self.encode_len == 0 and self.strategy in ["max_confidence", "max_confidence_updated"]:
                self.seq_state_dict.clear()

            topk_scores, topk_indices = torch.topk(scores, self.top_k, dim=1)

            if self.message_model.tokenizer == self.message_model.lm_tokenizer:
                public_lm_probs = self.message_model.get_lm_predictions(input_ids, input_lm_token_ids=True)
            else:
                input_texts = self.tokenizer.batch_decode(input_ids, skip_special_tokens=True)
                public_lm_probs = self.message_model.get_lm_predictions(input_texts)

            log_Ps = self.message_model.cal_log_Ps(
                input_ids,
                x_cur=topk_indices,
                messages=cur_message,
                lm_predictions=public_lm_probs,
            )

            if self.strategy in ["max_confidence", "max_confidence_updated"]:
                for i in range(input_ids.shape[0]):
                    self.seq_state_dict.update(input_ids[i], public_lm_probs[i : i + 1])
                for i in range(input_ids.shape[0]):
                    seq_state = self.seq_state_dict.find(input_ids[i])
                    if seq_state is None or seq_state.log_probs is None:
                        continue
                    message_log_probs = seq_state.log_probs.detach().clone()
                    message_log_probs[cur_message] = -torch.inf
                    second_max_message = torch.argmax(message_log_probs)
                    seconde_max_log_probs = self.message_model.cal_log_Ps(
                        input_ids[i : i + 1],
                        x_cur=topk_indices[i : i + 1],
                        messages=second_max_message.reshape(-1),
                        lm_predictions=public_lm_probs[i : i + 1],
                    )
                    log_Ps[i : i + 1] = log_Ps[i : i + 1] - seconde_max_log_probs * self.max_confidence_lbd

                if self.strategy == "max_confidence_updated":
                    log_Ps.clamp_(min=-0.5 * self.message_model.delta, max=self.message_model.delta * 0.5)
                elif self.strategy == "max_confidence":
                    log_Ps.clamp_(min=-self.message_model.delta, max=self.message_model.delta)

            log_Ps = log_Ps[:, 0, :].to(dtype=scores.dtype)
            if hasattr(scores, "scatter_reduce_"):
                scores.scatter_reduce_(1, topk_indices, log_Ps, reduce="sum", include_self=True)
            else:
                scores.scatter_(1, topk_indices, log_Ps, reduce="add")

            max_cur = torch.argmax(scores, dim=1)
            self.message_model.seed_cacher.add_cur(max_cur.tolist())
            del topk_scores
        except TextTooShortError:
            pass
        if self.strategy in ["max_confidence", "max_confidence_updated"]:
            self.seq_state_dict.refresh()
        return scores

    @property
    def decode_messages(self):
        if not hasattr(self, "_decode_messages"):
            self._decode_messages = torch.arange(2 ** self.message_code_len, device=self.message_model.device)
        return self._decode_messages

    @staticmethod
    def _top_two(values: torch.Tensor):
        if values.numel() == 1:
            return values[0], torch.tensor(0, device=values.device), values[0], torch.tensor(0, device=values.device)
        top_values, top_indices = torch.topk(values, 2)
        return top_values[0], top_indices[0], top_values[1], top_indices[1]

    def decode_with_input_ids(
        self,
        input_ids,
        messages=None,
        batch_size: int = 16,
        disable_tqdm: bool = False,
        non_analyze: bool = False,
        return_profile: bool = False,
    ):
        if messages is None:
            messages = self.decode_messages
        elif not isinstance(messages, torch.Tensor):
            messages = torch.tensor(messages, device=input_ids.device)
        elif messages.device != input_ids.device:
            messages = messages.to(input_ids.device)

        if input_ids.shape[1] <= self.lm_prefix_len:
            empty_profile = None
            if return_profile:
                empty_profile = {
                    "decode_input_device": str(input_ids.device),
                    "message_model_device": str(self.message_model.device),
                    "candidate_message_count": int(messages.numel()),
                    "input_token_count": int(input_ids.shape[1]),
                    "lm_prefix_len": int(self.lm_prefix_len),
                    "encode_len": int(self.encode_len),
                    "batch_size": int(batch_size),
                    "batch_count": 0,
                    "get_lm_predictions_sec": 0.0,
                    "cal_log_ps_sec": 0.0,
                    "aggregate_sec": 0.0,
                    "log_probs_to_cpu_sec": 0.0,
                }
            if return_profile:
                return [], (None, [], empty_profile)
            return [], (None, [])

        all_log_Ps = []
        assert input_ids.shape[0] == 1
        self.message_model.seed_cacher.clear()
        profile = None
        if return_profile:
            profile = {
                "decode_input_device": str(input_ids.device),
                "message_model_device": str(self.message_model.device),
                "candidate_message_count": int(messages.numel()),
                "input_token_count": int(input_ids.shape[1]),
                "lm_prefix_len": int(self.lm_prefix_len),
                "encode_len": int(self.encode_len),
                "batch_size": int(batch_size),
                "batch_count": 0,
                "get_lm_predictions_sec": 0.0,
                "cal_log_ps_sec": 0.0,
                "aggregate_sec": 0.0,
                "log_probs_to_cpu_sec": 0.0,
            }
        for i in tqdm(range(0, input_ids.shape[1] - self.lm_prefix_len - 1, batch_size), disable=disable_tqdm):
            batch_input_ids = []
            for j in range(i, min(i + batch_size, input_ids.shape[1] - self.lm_prefix_len - 1)):
                batch_input_ids.append(input_ids[:, j : j + self.lm_prefix_len + 1])
            batch_input_ids = torch.cat(batch_input_ids, dim=0)
            x_prefix = batch_input_ids[:, :-1]
            x_cur = batch_input_ids[:, -1:]
            if profile is not None:
                profile["batch_count"] += 1

            t0 = time.perf_counter()
            lm_predictions = self.message_model.get_lm_predictions(x_prefix, input_lm_token_ids=True)
            _sync_device_if_needed(getattr(lm_predictions, "device", self.message_model.device))
            if profile is not None:
                profile["get_lm_predictions_sec"] += float(time.perf_counter() - t0)
                profile.setdefault("lm_predictions_device", str(lm_predictions.device))

            t0 = time.perf_counter()
            log_Ps = self.message_model.cal_log_Ps(x_prefix, x_cur, messages=messages, lm_predictions=lm_predictions)
            _sync_device_if_needed(getattr(log_Ps, "device", x_prefix.device))
            if profile is not None:
                profile["cal_log_ps_sec"] += float(time.perf_counter() - t0)
                profile.setdefault("log_ps_device", str(log_Ps.device))
            self.message_model.seed_cacher.add_cur(x_cur.flatten().tolist())
            all_log_Ps.append(log_Ps)

        if len(all_log_Ps) == 0:
            if return_profile:
                return [], (None, [], profile)
            return [], (None, [])

        # Keep the time-step axis intact when there is only one decoded step.
        # Using plain `.squeeze()` would collapse `[1, num_messages, 1]` into
        # `[num_messages]`, which later gets misread as `num_messages` time
        # steps and produces thousands of spurious decoded messages.
        t0 = time.perf_counter()
        all_log_Ps = torch.cat(all_log_Ps, dim=0).squeeze(-1)
        if all_log_Ps.dim() == 1:
            all_log_Ps = all_log_Ps.unsqueeze(0)

        decoded_messages = []
        decoded_confidences = []
        for i in range(0, all_log_Ps.shape[0], self.encode_len):
            nums = (all_log_Ps[i : i + self.encode_len] > 0).sum(0)
            max_value, max_index, second_value, _ = self._top_two(nums)

            if not non_analyze:
                decoded_message = messages[max_index]
                decoded_confidence = int(max_value)
                decoded_probs = float(torch.softmax(nums.float(), dim=-1)[max_index])
                relative_decoded_confidence = int(max_value) - int(second_value)
                decoded_messages.append(decoded_message)
                decoded_confidences.append((decoded_confidence, relative_decoded_confidence, decoded_probs))
            else:
                decoded_probs = torch.softmax(nums.float(), dim=-1)
                decoded_prob, decoded_message = decoded_probs.max(0)
                decoded_messages.append(int(decoded_message))
                decoded_confidences.append((-1, -1, float(decoded_prob)))
        if profile is not None:
            _sync_device_if_needed(all_log_Ps.device)
            profile["aggregate_sec"] = float(time.perf_counter() - t0)
            profile["decoded_message_blocks"] = int(len(decoded_messages))
            profile["non_analyze"] = bool(non_analyze)

        decoded_messages = [int(_) for _ in decoded_messages]
        if non_analyze:
            if return_profile:
                return decoded_messages, (None, decoded_confidences, profile)
            return decoded_messages, (None, decoded_confidences)

        t0 = time.perf_counter()
        _sync_device_if_needed(all_log_Ps.device)
        all_log_Ps_cpu = all_log_Ps.cpu()
        if profile is not None:
            profile["log_probs_to_cpu_sec"] = float(time.perf_counter() - t0)
        if return_profile:
            return decoded_messages, (all_log_Ps_cpu, decoded_confidences, profile)
        return decoded_messages, (all_log_Ps_cpu, decoded_confidences)

    def decode(
        self,
        text,
        messages=None,
        batch_size: int = 16,
        disable_tqdm: bool = False,
        non_analyze: bool = False,
        return_profile: bool = False,
    ):
        input_ids = self.message_model.lm_tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"].to(self.message_model.device)
        return self.decode_with_input_ids(
            input_ids,
            messages,
            batch_size,
            disable_tqdm,
            non_analyze=non_analyze,
            return_profile=return_profile,
        )
