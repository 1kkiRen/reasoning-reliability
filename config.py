"""
Configuration system for experiments.
Supports multiple models, datasets, and experiment settings.
"""
import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Any
from pathlib import Path
import os


@dataclass
class ModelConfig:
    """Configuration for a model."""
    name: str
    base_url: str = "http://0.0.0.0:5042/v1"
    api_key: str = "token-abc123"
    supports_logprobs: bool = True
    max_tokens: int = 512
    temperature: float = 0.6
    top_p: float = 0.95
    use_chat: bool = False  # Whether to use chat/completions endpoint
    
    def to_dict(self):
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict):
        return cls(**data)


@dataclass
class DatasetConfig:
    """Configuration for a dataset."""
    name: str
    hf_path: str  # HuggingFace dataset path
    hf_config: Optional[str] = None  # Dataset config name
    split: str = "test"
    question_col: str = "question"
    answer_col: str = "answer"
    answer_extractor: str = "gsm8k"  # "gsm8k" or "custom"
    
    def to_dict(self):
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict):
        return cls(**data)


@dataclass
class PromptConfig:
    """Configuration for prompts."""
    template: str
    name: str = "default"
    
    def to_dict(self):
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict):
        return cls(**data)


@dataclass
class EstimatorConfig:
    """Configuration for confidence/uncertainty estimator."""
    name: str  # "seq", "EM", "perplexity", "max_sequence_probability"
    use_lm_polygraph: bool = False  # Whether to use lm_polygraph estimators
    
    def to_dict(self):
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict):
        return cls(**data)


@dataclass
class ExperimentConfig:
    """Configuration for an experiment."""
    model: ModelConfig
    dataset: DatasetConfig
    prompt: PromptConfig
    confidence_level: str = "seq"  # "seq" or "EM" (deprecated, use estimator instead)
    estimator: Optional[EstimatorConfig] = None  # Estimator configuration
    n_samples: Optional[int] = None  # None means use all samples
    output_dir: str = "results"
    experiment_name: Optional[str] = None
    
    def to_dict(self):
        result = {
            "model": self.model.to_dict(),
            "dataset": self.dataset.to_dict(),
            "prompt": self.prompt.to_dict(),
            "confidence_level": self.confidence_level,
            "n_samples": self.n_samples,
            "output_dir": self.output_dir,
            "experiment_name": self.experiment_name,
        }
        if self.estimator:
            result["estimator"] = self.estimator.to_dict()
        return result
    
    @classmethod
    def from_dict(cls, data: Dict):
        estimator_data = data.get("estimator")
        estimator = EstimatorConfig.from_dict(estimator_data) if estimator_data else None
        
        # Backward compatibility: if estimator not specified, use confidence_level
        if not estimator:
            confidence_level = data.get("confidence_level", "seq")
            estimator = EstimatorConfig(
                name=confidence_level,
                use_lm_polygraph=False
            )
        
        return cls(
            model=ModelConfig.from_dict(data["model"]),
            dataset=DatasetConfig.from_dict(data["dataset"]),
            prompt=PromptConfig.from_dict(data["prompt"]),
            confidence_level=data.get("confidence_level", "seq"),  # Keep for backward compatibility
            estimator=estimator,
            n_samples=data.get("n_samples", None),
            output_dir=data.get("output_dir", "results"),
            experiment_name=data.get("experiment_name", None),
        )
    
    def save(self, path: str):
        """Save configuration to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: str):
        """Load configuration from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)


# Default configurations
DEFAULT_MODELS = {
    "qwen-1.5b": ModelConfig(
        name="Qwen/Qwen2.5-Math-1.5B-Instruct",
        base_url="http://0.0.0.0:5042/v1",
        supports_logprobs=True,
    ),
    "qwen-7b": ModelConfig(
        name="Qwen/Qwen2.5-Math-7B-Instruct",
        base_url="http://0.0.0.0:5042/v1",
        supports_logprobs=True,
    ),
}

DEFAULT_DATASETS = {
    "gsm8k": DatasetConfig(
        name="gsm8k",
        hf_path="openai/gsm8k",
        hf_config="main",
        split="test",
        question_col="question",
        answer_col="answer",
        answer_extractor="gsm8k",
    ),
}

DEFAULT_PROMPTS = {
    "qwen_math": PromptConfig(
        name="qwen_math",
        template="You are an expert mathematitian. Solve the following math problem step by step. Conclude the answer by putting your final answer within \\boxed\\.\n\nProblem: {question}",
    ),
}


def load_prompt_from_json(path: str = "prompt.json", key: str = "Qwen_prompt") -> str:
    """Load prompt template from JSON file."""
    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
            return data.get(key, "")
    return ""


# Default estimator configurations
DEFAULT_ESTIMATORS = {
    "seq": EstimatorConfig(name="seq", use_lm_polygraph=False),
    "EM": EstimatorConfig(name="EM", use_lm_polygraph=False),
    "perplexity": EstimatorConfig(name="perplexity", use_lm_polygraph=True),
    "max_sequence_probability": EstimatorConfig(name="max_sequence_probability", use_lm_polygraph=True),
}


