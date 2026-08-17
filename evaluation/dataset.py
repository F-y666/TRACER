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

# ===========================================
# dataset.py
# Description: Dataset classes for evaluation
# ===========================================

import csv
import json
import sys
from typing import Any, Optional


class BaseDataset:
    """Base class for dataset."""

    def __init__(self, max_samples: int = 200):
        """
        Initialize the dataset.
        
        Parameters:
            max_samples (int): Maximum number of samples to load. Default is 200.
        """
        self.max_samples = max_samples
        self.prompts = []
        self.references = []

    @property
    def prompt_nums(self):
        """Return the number of prompts."""
        return len(self.prompts)

    @property
    def reference_nums(self):
        """Return the number of references."""
        return len(self.references)

    @property
    def reference_text_nums(self):
        """Return the number of reference texts."""
        return len(self.references)

    def get_prompt(self, index):
        """Return the prompt at the specified index."""
        return self.prompts[index]

    def get_reference(self, index):
        """Return the reference at the specified index."""
        return self.references[index]

    def get_reference_text(self, index):
        """Return a plain-text reference view for detection-oriented tasks."""
        if index < self.reference_nums:
            ref = self.references[index]
            if isinstance(ref, list):
                return str(ref[0]) if ref else ""
            if isinstance(ref, dict):
                for key in ("canonical_solution", "reference", "text"):
                    value = ref.get(key, None)
                    if value is not None:
                        return str(value)
                return ""
            if ref is None:
                return ""
            return str(ref)
        return ""

    def get_sample(self, index: int) -> dict[str, Any]:
        """Return a normalized sample dict for unified data loading."""
        reference_text = self.get_reference_text(index)
        sample = {
            "prompt": self.get_prompt(index),
            "reference_text": reference_text,
        }
        if index < self.reference_nums:
            sample["reference"] = self.get_reference(index)
        return sample

    def load_data(self):
        """Load and process data to populate prompts and references."""
        pass


class C4Dataset(BaseDataset):
    """Dataset class for C4 dataset."""

    def __init__(self, data_source: str, max_samples: int = 200):
        """
            Initialize the C4 dataset.

            Parameters:
                data_source (str): The path to the C4 dataset file.
        """
        super().__init__(max_samples)
        self.data_source = data_source
        self.load_data()
    
    def load_data(self):
        """Load data from the C4 dataset file."""
        with open(self.data_source, 'r') as f:
           lines = f.readlines()
        for line in lines[:self.max_samples]:
            item = json.loads(line)
            self.prompts.append(item['prompt'])
            self.references.append(item['reference_text'])


class WMT16DE_ENDataset(BaseDataset):
    """Dataset class for WMT16 DE-EN dataset."""

    def __init__(self, data_source: str, max_samples: int = 200) -> None:
        """
            Initialize the WMT16 DE-EN dataset.

            Parameters:
                data_source (str): The path to the WMT16 DE-EN dataset file.
        """
        super().__init__(max_samples)
        self.data_source = data_source
        self.load_data()
    
    def load_data(self):
        """Load data from the WMT16 DE-EN dataset file."""
        with open(self.data_source, 'r') as f:
            lines = f.readlines()
        for line in lines[:self.max_samples]:
            item = json.loads(line)
            self.prompts.append(item['de'])
            self.references.append(item['en'])


class E2EDataset(BaseDataset):
    """Dataset class for the E2E NLG Challenge dataset."""

    def __init__(
        self,
        data_source: str,
        max_samples: int = 200,
        global_prompt: str = (
            "Generate a natural English restaurant description from the following meaning representation. "
            "Include all relevant attributes and output only the description.\n"
            "Meaning representation: "
        ),
        prompt_suffix: str = "\nDescription:",
    ) -> None:
        super().__init__(max_samples)
        self.data_source = data_source
        self.global_prompt = global_prompt
        self.prompt_suffix = prompt_suffix
        self.load_data()

    def load_data(self):
        """Load data from the E2E dataset CSV file."""
        grouped_refs = {}
        with open(self.data_source, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mr = row.get("mr", "").strip()
                ref = row.get("ref", "").strip()
                if not mr:
                    continue
                if mr not in grouped_refs:
                    grouped_refs[mr] = []
                if ref:
                    grouped_refs[mr].append(ref)

        for mr, refs in list(grouped_refs.items())[: self.max_samples]:
            self.prompts.append(f"{self.global_prompt}{mr}{self.prompt_suffix}")
            if len(refs) == 0:
                self.references.append("")
            elif len(refs) == 1:
                self.references.append(refs[0])
            else:
                self.references.append(refs)

class CNN_DailyMailDataset(BaseDataset):
    """Dataset class for CNN/DailyMail dataset."""

    def __init__(self, data_source: str, max_samples: int = 200, global_prompt="Please summarize the following article: ") -> None:
        """
            Initialize the CNN/DailyMail dataset.

            Parameters:
                data_source (str): The path to the CNN/DailyMail dataset file.
        """
        super().__init__(max_samples)
        self.data_source = data_source
        self.global_prompt = global_prompt
        self.load_data()
    
    def load_data(self):
        """Load data from the CNN/DailyMail dataset file."""
        with open(self.data_source, 'r') as f:
            lines = f.readlines()
        for line in lines[:self.max_samples]:
            item = json.loads(line)
            self.prompts.append(f"{self.global_prompt}{item['article']}")
            self.references.append(item['highlights'])


class BookSumDataset(BaseDataset):
    """BookSum chapter-level long-form summarization samples."""

    def __init__(
        self,
        data_source: str,
        max_samples: int = 200,
        global_prompt: str = (
            "Write a detailed, coherent summary of the following book chapter. "
            "Preserve the important events, participants, causes, and outcomes:\n\n"
        ),
        max_source_chars: int = 12000,
    ) -> None:
        super().__init__(max_samples)
        self.data_source = data_source
        self.global_prompt = global_prompt
        self.max_source_chars = int(max_source_chars)
        self.load_data()

    def load_data(self):
        # Windows' CSV extension accepts a signed C long (32 bit), whereas
        # sys.maxsize is 64 bit.  This remains far above BookSum's chapter
        # fields and is portable across the local and server environments.
        csv.field_size_limit(min(sys.maxsize, 2_147_483_647))
        with open(self.data_source, "r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                content = str(row.get("content") or row.get("chapter") or "").strip()
                if not content:
                    continue
                reference = str(
                    row.get("summary_text") or row.get("summary") or ""
                ).strip()
                self.prompts.append(
                    f"{self.global_prompt}{content[: self.max_source_chars]}"
                )
                self.references.append(reference)
                if len(self.prompts) >= self.max_samples:
                    break


class HumanEvalDataset(BaseDataset):
    """Dataset class for HumanEval dataset."""

    def __init__(self, data_source: str, max_samples: int = 200) -> None:
        """
            Initialize the HumanEval dataset.

            Parameters:
                data_source (str): The path to the HumanEval dataset file.
        """
        super().__init__(max_samples)
        self.data_source = data_source
        self.load_data()
    
    def load_data(self):
        """Load data from the HumanEval dataset file."""
        with open(self.data_source, 'r') as f:
            lines = f.readlines()
        for line in lines[:self.max_samples]:
            item = json.loads(line)
            # process prompt
            prompt = item['prompt']
            sections = prompt.split(">>>")
            prompt = sections[0]
            if len(sections) > 1:
                prompt += '\"\"\"'

            self.prompts.append(prompt)
            self.references.append({
                'task': prompt,
                'test': item['test'],
                'entry_point': item['entry_point'],
                'canonical_solution': str(item.get("canonical_solution", "")),
            })


DATASET_SPECS = {
    "booksum": {
        "dataset_class": BookSumDataset,
        "model_path": "models/Qwen2.5-7B-Instruct",
        "data_path": "dataset/booksum/test.csv",
        "prompted_generation": True,
        "reference_label": "Reference summary",
        "dataset_kwargs": {"max_source_chars": 12000},
    },
    "c4": {
        "dataset_class": C4Dataset,
        "model_path": "models/Llama-3.1-8B",
        "data_path": "dataset/c4/processed_c4.json",
        "prompted_generation": False,
        "reference_label": "Reference text",
        "dataset_kwargs": {},
    },
    "humaneval": {
        "dataset_class": HumanEvalDataset,
        "model_path": "models/starcoder2-7b",
        "data_path": "dataset/human_eval/test.jsonl",
        "prompted_generation": False,
        "reference_label": "Canonical solution",
        "dataset_kwargs": {},
    },
    "e2e": {
        "dataset_class": E2EDataset,
        "model_path": "models/Qwen2.5-7B-Instruct",
        "data_path": "dataset/e2e/testset_w_refs.csv",
        "prompted_generation": True,
        "reference_label": "Reference realization",
        "dataset_kwargs": {
            "global_prompt": "Please describe the following restaurant: ",
            "prompt_suffix": "",
        },
    },
    "cnn_dailymail": {
        "dataset_class": CNN_DailyMailDataset,
        "model_path": "models/Qwen2.5-7B-Instruct",
        "data_path": "dataset/cnn_dailymail/test-00000-of-00001.jsonl",
        "prompted_generation": True,
        "reference_label": "Reference summary",
        "dataset_kwargs": {
            "global_prompt": "Please summarize the following article: ",
        },
    },
}

PROMPTED_GENERATION_DATASETS = {
    name for name, spec in DATASET_SPECS.items() if bool(spec["prompted_generation"])
}


def infer_dataset_name(data_path: str) -> str:
    """Infer dataset name from data path."""
    normalized = str(data_path).lower()
    if "booksum" in normalized:
        return "booksum"
    if "human_eval" in normalized or "humaneval" in normalized:
        return "humaneval"
    if "e2e" in normalized:
        return "e2e"
    if "cnn_dailymail" in normalized:
        return "cnn_dailymail"
    return "c4"


def resolve_dataset_defaults(
    dataset: str,
    model_path: Optional[str] = None,
    data_path: Optional[str] = None,
) -> tuple[str, dict[str, Any], str, str]:
    """Resolve dataset name and default model/data paths."""
    if dataset == "auto":
        dataset_name = infer_dataset_name(data_path) if data_path else "c4"
    else:
        dataset_name = dataset

    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    spec = DATASET_SPECS[dataset_name]
    resolved_model_path = model_path if model_path is not None else str(spec["model_path"])
    resolved_data_path = data_path if data_path is not None else str(spec["data_path"])
    return dataset_name, spec, resolved_model_path, resolved_data_path


def build_dataset(
    dataset_name: str,
    data_source: str,
    max_samples: int = 200,
    **overrides,
) -> BaseDataset:
    """Build a dataset instance by standardized dataset name."""
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    spec = DATASET_SPECS[dataset_name]
    dataset_class = spec["dataset_class"]
    dataset_kwargs = dict(spec.get("dataset_kwargs", {}))
    dataset_kwargs.update(overrides)
    return dataset_class(data_source=data_source, max_samples=max_samples, **dataset_kwargs)


if __name__ == '__main__':
    d1 = C4Dataset('dataset/c4/processed_c4.json', max_samples=100)
    d2 = WMT16DE_ENDataset('dataset/wmt16_de_en/validation.jsonl', max_samples=100)
    d3 = HumanEvalDataset('dataset/HumanEval/test.jsonl', max_samples=100)
