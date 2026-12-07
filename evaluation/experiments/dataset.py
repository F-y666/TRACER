# Copyright 2024 THU-BPM MarkLLM.
# SPDX-License-Identifier: Apache-2.0
# Modified for TRACER.

import json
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


DATASET_SPECS = {
    "c4": {
        "dataset_class": C4Dataset,
        "model_path": "models/Llama-3.1-8B",
        "data_path": "dataset/c4/processed_c4.json",
        "prompted_generation": False,
        "reference_label": "Reference text",
        "dataset_kwargs": {},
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
