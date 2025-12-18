"""
Experiment runner for evaluating Expected Calibration Error (ECE) 
on different models and datasets.
"""
import os
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np
from tqdm import tqdm

from datasets import load_dataset
from config import ExperimentConfig, ModelConfig, DatasetConfig, PromptConfig
from utils import (
    collect_qa_from_dataset,
    construct_prompt,
    prompt_api,
    extract_golden_answer,
    extract_boxed_number,
    tokens_to_text,
    find_answer_token_indices,
)
from metrics import compute_ece, compute_self_consistency, plot_calibration, plot_confidence_distribution

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# Try to import lm_polygraph - it's optional
try:
    from lm_polygraph import BlackboxModel
    from lm_polygraph.estimators import Perplexity, MaximumSequenceProbability, Eccentricity, Focus, ClaimConditionedProbability
    from lm_polygraph.utils import estimate_uncertainty
    LM_POLYGRAPH_AVAILABLE = True
except ImportError:
    LM_POLYGRAPH_AVAILABLE = False
    logger.warning("lm_polygraph not available. Install it to use Perplexity and MaximumSequenceProbability estimators.")


class ExperimentRunner:
    """Runner for calibration experiments."""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.output_dir = self._create_output_dir()
        self.results = []
        
        # Initialize lm_polygraph model if using lm_polygraph estimators
        self.lm_polygraph_model = None
        if self.config.estimator and self.config.estimator.use_lm_polygraph:
            if not LM_POLYGRAPH_AVAILABLE:
                raise ImportError("lm_polygraph is required for Perplexity and MaximumSequenceProbability estimators. "
                                "Please install it: pip install lm-polygraph")
            self.lm_polygraph_model = BlackboxModel.from_vllm(
                base_url=self.config.model.base_url,
                model_name=self.config.model.name,
                api_key=self.config.model.api_key,
                supports_logprobs=self.config.model.supports_logprobs,
            )
            estimator_name = self.config.estimator.name.lower()
            
            # Initialize estimator
            if estimator_name == "perplexity":
                self.estimator = Perplexity()
            elif estimator_name in ["max_sequence_probability", "maximumsequenceprobability"]:
                self.estimator = MaximumSequenceProbability()
            elif estimator_name == "eccentricity":
                self.estimator = Eccentricity()
            else:
                raise ValueError(f"Unknown lm_polygraph estimator: {estimator_name}")
        
    def _create_output_dir(self) -> Path:
        """Create output directory for this experiment."""
        if self.config.experiment_name:
            exp_name = self.config.experiment_name
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = self.config.model.name.split("/")[-1].replace("-", "_")
            dataset_name = self.config.dataset.name
            exp_name = f"{model_name}_{dataset_name}_{timestamp}"
        
        output_dir = Path(self.config.output_dir) / exp_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save configuration
        config_path = output_dir / "config.json"
        self.config.save(str(config_path))
        
        logger.info(f"Created experiment directory: {output_dir}")
        return output_dir
    
    def load_dataset(self) -> Tuple[List[str], List[str]]:
        """Load dataset and extract questions and answers."""
        logger.info(f"Loading dataset: {self.config.dataset.hf_path}")
        
        if self.config.dataset.hf_config:
            ds = load_dataset(
                self.config.dataset.hf_path,
                self.config.dataset.hf_config
            )
        else:
            ds = load_dataset(self.config.dataset.hf_path)
        
        df = ds[self.config.dataset.split].to_pandas()
        
        questions = df[self.config.dataset.question_col].tolist()
        answers = df[self.config.dataset.answer_col].tolist()
        
        if self.config.n_samples:
            questions = questions[:self.config.n_samples]
            answers = answers[:self.config.n_samples]
        
        logger.info(f"Loaded {len(questions)} samples from dataset")
        return questions, answers
    
    def extract_answer(self, text: str, raw_answer: str) -> str:
        """Extract answer from text based on dataset type."""
        if self.config.dataset.answer_extractor == "gsm8k":
            # For GSM8K, extract from \boxed{} in text, or from #### in raw_answer
            answer = extract_boxed_number(text)
            if answer is None:
                answer = extract_golden_answer(raw_answer)
                answer = ""
            return str(answer)
        elif self.config.dataset.answer_extractor == "math":
            ...
        else:
            # Default: extract from raw_answer
            return str(extract_golden_answer(raw_answer))
    
    def convert_uncertainty_to_confidence(self, uncertainty: float) -> float:
        """
        Convert uncertainty score to confidence score.
        Lower uncertainty = higher confidence.
        Uses exponential transformation to map uncertainty to [0, 1] range.
        """
        # Convert uncertainty (usually negative log probabilities) to confidence
        # Using exponential of negative uncertainty, clamped to [0, 1]
        confidence = min(1.0, max(0.0, np.exp(-uncertainty)))
        return confidence
    
    def calculate_confidence_with_lm_polygraph(self, prompt: str) -> Tuple[float, str, List]:
        """
        Calculate confidence using lm_polygraph estimators.
        
        Returns:
            Tuple of (confidence, generated_text, tokens)
        """
        
        # Estimate uncertainty
        try:
            output = estimate_uncertainty(
                self.lm_polygraph_model,
                self.estimator,
                input_text=prompt
            )
            
            # Convert uncertainty to confidence
            # Note: lower uncertainty = higher confidence
            uncertainty = output.uncertainty
            if isinstance(uncertainty, (list, np.ndarray)):
                uncertainty = float(uncertainty[0]) if len(uncertainty) > 0 else 0.0
            else:
                uncertainty = float(uncertainty)
            
            # Convert to confidence (exponential transformation)
            confidence = self.convert_uncertainty_to_confidence(uncertainty)
            
            # Get generated text and tokens
            generated_text = output.generation_text
            tokens = output.generation_tokens if output.generation_tokens else []
            
            return confidence, generated_text, tokens
            
        except Exception as e:
            logger.error(f"Error calculating confidence with lm_polygraph: {str(e)}")
            return 0.0, "", []
    
    def get_logprobs_from_response(self, response: Dict) -> Tuple[List[str], List[float]]:
        """Extract tokens and logprobs from API response."""
        if "choices" not in response or len(response["choices"]) == 0:
            return [], []
        
        choice = response["choices"][0]
        
        # Handle chat completions format
        if "message" in choice:
            # Chat completions endpoint
            message = choice["message"]
            if "logprobs" in choice and choice["logprobs"]:
                logprobs = choice["logprobs"]
                if "content" in logprobs:
                    content = logprobs["content"]
                    tokens = [item.get("token", "") for item in content]
                    token_logprobs = [item.get("logprob", 0.0) for item in content]
                else:
                    tokens = []
                    token_logprobs = []
            else:
                # No logprobs available
                tokens = []
                token_logprobs = []
        elif "logprobs" in choice and choice["logprobs"]:
            # Completions endpoint
            logprobs = choice["logprobs"]
            if "tokens" in logprobs:
                tokens = logprobs["tokens"]
                token_logprobs = logprobs.get("token_logprobs", [])
            elif "content" in logprobs:
                # Alternative format
                content = logprobs["content"]
                tokens = [item.get("token", "") for item in content]
                token_logprobs = [item.get("logprob", 0.0) for item in content]
            else:
                tokens = []
                token_logprobs = []
        else:
            # No logprobs available
            tokens = []
            token_logprobs = []
        
        return tokens, token_logprobs
    
    def run_experiment(self) -> Dict:
        """Run the experiment and collect results."""
        logger.info("Starting experiment...")
        
        questions, answers = self.load_dataset()
        
        results = []
        confidences = []
        correctness = []
        pred_answers = []
        
        for i in tqdm(range(len(questions)), desc="Running experiment"):
            try:
                gold_answer = self.extract_answer("", answers[i])
                question = questions[i]
                final_prompt = construct_prompt(self.config.prompt.template, question)
                
                # Calculate confidence using appropriate method
                if self.config.estimator and self.config.estimator.use_lm_polygraph:
                    # Use lm_polygraph estimators
                    conf, text, tokens = self.calculate_confidence_with_lm_polygraph(final_prompt)
                    token_logprobs = []  # Not available from lm_polygraph
                else:
                    # Use direct API calls with logprobs
                    response = prompt_api(
                        final_prompt,
                        model_name=self.config.model.name,
                        base_url=self.config.model.base_url,
                        max_tokens=self.config.model.max_tokens,
                        temperature=self.config.model.temperature,
                        top_p=self.config.model.top_p,
                        use_chat=self.config.model.use_chat,
                    )
                    
                    # Extract tokens and logprobs
                    tokens, token_logprobs = self.get_logprobs_from_response(response)
                    
                    # Get generated text
                    if "choices" in response and len(response["choices"]) > 0:
                        choice = response["choices"][0]
                        if "text" in choice:
                            # Completions endpoint
                            text = choice["text"]
                        elif "message" in choice:
                            # Chat completions endpoint
                            text = choice["message"]["content"]
                        else:
                            # Fallback to tokens
                            text = tokens_to_text(tokens)
                    else:
                        # Fallback to tokens
                        text = tokens_to_text(tokens) if tokens else ""
                    
                    # Calculate confidence based on confidence_level or estimator
                    estimator_name = (self.config.estimator.name if self.config.estimator 
                                    else self.config.confidence_level)
                    
                    if estimator_name == "EM":
                        answer_indices = find_answer_token_indices(tokens)
                        answer_logprobs = [
                            token_logprobs[idx] 
                            for idx in answer_indices 
                            if idx < len(token_logprobs)
                        ]
                    else:  # "seq" or default
                        answer_logprobs = token_logprobs
                    
                    if answer_logprobs:
                        conf = float(np.exp(np.mean(answer_logprobs)))
                    else:
                        conf = 0.0
                
                pred_answer = self.extract_answer(text, answers[i])
                
                correct = int(pred_answer == gold_answer)
                
                # Store results
                results.append({
                    "question": question,
                    "raw_gold_answer": answers[i],
                    "raw_pred_answer": text,
                    "gold_answer": gold_answer,
                    "pred_answer": pred_answer,
                    "pred_tokens": tokens,
                    "pred_logprobs": token_logprobs,
                    "confidence": conf,
                    "correctness": correct,
                })
                
                confidences.append(conf)
                correctness.append(correct)
                pred_answers.append(pred_answer)
                
            except Exception as e:
                logger.error(f"Error processing sample {i}: {str(e)}")
                results.append({
                    "question": questions[i] if i < len(questions) else "",
                    "raw_gold_answer": answers[i] if i < len(answers) else "",
                    "raw_pred_answer": "",
                    "gold_answer": "",
                    "pred_answer": "",
                    "pred_tokens": [],
                    "pred_logprobs": [],
                    "confidence": 0.0,
                    "correctness": 0,
                    "error": str(e),
                })
                confidences.append(0.0)
                correctness.append(0)
                pred_answers.append("")
        
        # Save results
        self.results = results
        self.save_results()
        
        # Calculate metrics
        metrics = self.calculate_metrics(confidences, correctness, pred_answers)
        
        # Save metrics
        self.save_metrics(metrics)
        
        # Create visualizations
        self.create_visualizations(confidences, correctness, metrics)
        
        logger.info(f"Experiment completed. Results saved to {self.output_dir}")
        return metrics
    
    def calculate_metrics(self, confidences: List[float], 
                         correctness: List[int],
                         pred_answers: List[str]) -> Dict:
        """Calculate evaluation metrics."""
        confidences = np.array(confidences)
        correctness = np.array(correctness)
        
        # Basic statistics
        accuracy = float(np.mean(correctness))
        avg_confidence = float(np.mean(confidences))
        
        # ECE
        ece, bin_accs, bin_confs, bins = compute_ece(confidences, correctness, n_bins=10)
        
        # Additional metrics
        n_correct = int(np.sum(correctness))
        n_total = len(correctness)
        
        estimator_name = (self.config.estimator.name if self.config.estimator 
                         else self.config.confidence_level)
        estimator_type = ("lm_polygraph" if (self.config.estimator and 
                                           self.config.estimator.use_lm_polygraph)
                         else "custom")
        
        metrics = {
            "model": self.config.model.name,
            "dataset": self.config.dataset.name,
            "confidence_level": self.config.confidence_level,  # Keep for backward compatibility
            "estimator": estimator_name,
            "estimator_type": estimator_type,
            "accuracy": accuracy,
            "average_confidence": avg_confidence,
            "ece": float(ece),
            "n_correct": n_correct,
            "n_total": n_total,
            "bin_accuracies": bin_accs.tolist(),
            "bin_confidences": bin_confs.tolist(),
            "bins": bins.tolist(),
        }
        
        return metrics
    
    def save_results(self):
        """Save results to JSONL file."""
        results_path = self.output_dir / "results.jsonl"
        with open(results_path, "w", encoding="utf-8") as f:
            for result in self.results:
                # Convert non-serializable types
                result_copy = result.copy()
                # Ensure pred_tokens and pred_logprobs are serializable
                if "pred_tokens" in result_copy:
                    result_copy["pred_tokens"] = result_copy["pred_tokens"]
                if "pred_logprobs" in result_copy:
                    result_copy["pred_logprobs"] = [float(x) if x is not None else 0.0 
                                                     for x in result_copy["pred_logprobs"]]
                json.dump(result_copy, f, ensure_ascii=False)
                f.write("\n")
        
        logger.info(f"Saved results to {results_path}")
    
    def save_metrics(self, metrics: Dict):
        """Save metrics to JSON file."""
        metrics_path = self.output_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Saved metrics to {metrics_path}")
        
        # Also save as a summary table
        self.create_summary_table(metrics)
    
    def create_summary_table(self, metrics: Dict):
        """Create a summary table of results."""
        summary_path = self.output_dir / "summary.txt"
        with open(summary_path, "w") as f:
            f.write("=" * 60 + "\n")
            f.write("EXPERIMENT SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Model: {self.config.model.name}\n")
            f.write(f"Dataset: {self.config.dataset.name}\n")
            estimator_name = (self.config.estimator.name if self.config.estimator 
                             else self.config.confidence_level)
            estimator_type = ("lm_polygraph" if (self.config.estimator and 
                                               self.config.estimator.use_lm_polygraph)
                             else "custom")
            f.write(f"Estimator: {estimator_name} ({estimator_type})\n")
            f.write(f"Confidence Level: {self.config.confidence_level}\n")  # Backward compatibility
            f.write(f"Number of Samples: {metrics['n_total']}\n")
            f.write(f"\n")
            f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"Average Confidence: {metrics['average_confidence']:.4f}\n")
            f.write(f"ECE (Expected Calibration Error): {metrics['ece']:.4f}\n")
            f.write(f"\n")
            f.write(f"Correct: {metrics['n_correct']}/{metrics['n_total']}\n")
        
        logger.info(f"Saved summary to {summary_path}")
    
    def create_visualizations(self, confidences: List[float], 
                             correctness: List[int], metrics: Dict):
        """Create visualization plots."""
        # Calibration plot
        calibration_path = self.output_dir / "calibration_plot.png"
        model_name = self.config.model.name.split("/")[-1]
        dataset_name = self.config.dataset.name
        estimator_name = (self.config.estimator.name if self.config.estimator 
                         else self.config.confidence_level)
        title = f"Calibration: {model_name} on {dataset_name} ({estimator_name})"
        plot_calibration(
            confidences, 
            correctness, 
            title=title,
            n_bins=10,
            save_path=str(calibration_path)
        )
        
        # Confidence distribution
        dist_path = self.output_dir / "confidence_distribution.png"
        plot_confidence_distribution(
            confidences,
            title=f"Confidence Distribution: {model_name} on {dataset_name}",
            n_bins=20,
            save_path=str(dist_path)
        )
        
        logger.info(f"Saved visualizations to {self.output_dir}")


def run_experiment_from_config(config_path: str) -> ExperimentRunner:
    """Run experiment from a configuration file."""
    config = ExperimentConfig.load(config_path)
    runner = ExperimentRunner(config)
    runner.run_experiment()
    return runner


if __name__ == "__main__":
    # Example usage
    from config import DEFAULT_MODELS, DEFAULT_DATASETS, DEFAULT_PROMPTS
    
    config = ExperimentConfig(
        model=DEFAULT_MODELS["qwen-1.5b"],
        dataset=DEFAULT_DATASETS["gsm8k"],
        prompt=DEFAULT_PROMPTS["qwen_math"],
        confidence_level="seq",
        n_samples=100,
    )
    
    runner = ExperimentRunner(config)
    runner.run_experiment()

