#!/usr/bin/env python3
"""
Script to run calibration experiments.
Usage:
    python run_experiment.py --config example_config.json
    python run_experiment.py --model qwen-1.5b --dataset gsm8k --n-samples 100
"""
import argparse
import sys
from pathlib import Path
from config import (
    ExperimentConfig, ModelConfig, DatasetConfig, PromptConfig, EstimatorConfig,
    DEFAULT_MODELS, DEFAULT_DATASETS, DEFAULT_PROMPTS, DEFAULT_ESTIMATORS, load_prompt_from_json
)
from experiment_runner import ExperimentRunner


def main():
    parser = argparse.ArgumentParser(description="Run calibration experiments")
    parser.add_argument("--config", type=str, help="Path to config JSON file")
    parser.add_argument("--model", type=str, choices=list(DEFAULT_MODELS.keys()), 
                       help="Model name (from defaults)")
    parser.add_argument("--dataset", type=str, choices=list(DEFAULT_DATASETS.keys()),
                       help="Dataset name (from defaults)")
    parser.add_argument("--n-samples", type=int, default=None,
                       help="Number of samples to evaluate (None for all)")
    parser.add_argument("--confidence-level", type=str, choices=["seq", "EM"], 
                       default="seq", help="Confidence level: seq or EM (deprecated, use --estimator)")
    parser.add_argument("--estimator", type=str, 
                       choices=["seq", "EM", "perplexity", "max_sequence_probability"],
                       default=None, help="Estimator: seq, EM, perplexity, or max_sequence_probability")
    parser.add_argument("--output-dir", type=str, default="results",
                       help="Output directory for results")
    parser.add_argument("--experiment-name", type=str, default=None,
                       help="Experiment name (auto-generated if not provided)")
    parser.add_argument("--prompt-file", type=str, default="prompt.json",
                       help="Path to prompt JSON file")
    parser.add_argument("--prompt-key", type=str, default="Qwen_prompt",
                       help="Key in prompt JSON file")
    parser.add_argument("--base-url", type=str, default=None,
                       help="Base URL for vLLM server (overrides config)")
    parser.add_argument("--use-chat", action="store_true",
                       help="Use chat/completions endpoint")
    
    args = parser.parse_args()
    
    # Load config from file or create from arguments
    if args.config:
        config = ExperimentConfig.load(args.config)
        if args.base_url:
            config.model.base_url = args.base_url
        if args.use_chat:
            config.model.use_chat = True
        if args.n_samples is not None:
            config.n_samples = args.n_samples
        if args.experiment_name:
            config.experiment_name = args.experiment_name
    else:
        if not args.model or not args.dataset:
            print("Error: Either --config or --model and --dataset must be provided")
            sys.exit(1)
        
        # Create config from defaults
        model = DEFAULT_MODELS[args.model]
        dataset = DEFAULT_DATASETS[args.dataset]
        
        # Override base_url if provided
        if args.base_url:
            model = ModelConfig(**{**model.to_dict(), "base_url": args.base_url})
        
        # Override use_chat if provided
        if args.use_chat:
            model = ModelConfig(**{**model.to_dict(), "use_chat": True})
        
        # Load prompt
        prompt_template = load_prompt_from_json(args.prompt_file, args.prompt_key)
        if not prompt_template:
            if "qwen_math" in DEFAULT_PROMPTS:
                prompt_template = DEFAULT_PROMPTS["qwen_math"].template
            else:
                prompt_template = "You are an expert mathematitian. Solve the following math problem step by step. Conclude the answer by putting your final answer within \\boxed\\.\n\nProblem: {question}"
        
        prompt = PromptConfig(name="qwen_math", template=prompt_template)
        
        # Set estimator
        estimator = None
        if args.estimator:
            estimator = DEFAULT_ESTIMATORS.get(args.estimator)
            if not estimator:
                # Create custom estimator config
                estimator = EstimatorConfig(
                    name=args.estimator,
                    use_lm_polygraph=args.estimator in ["perplexity", "max_sequence_probability"]
                )
        elif args.confidence_level:
            # Use confidence_level for backward compatibility
            estimator = DEFAULT_ESTIMATORS.get(args.confidence_level, 
                                              EstimatorConfig(name=args.confidence_level, use_lm_polygraph=False))
        
        config = ExperimentConfig(
            model=model,
            dataset=dataset,
            prompt=prompt,
            confidence_level=args.confidence_level,
            estimator=estimator,
            n_samples=args.n_samples,
            output_dir=args.output_dir,
            experiment_name=args.experiment_name,
        )
    
    # Run experiment
    print(f"Running experiment with config:")
    print(f"  Model: {config.model.name}")
    print(f"  Dataset: {config.dataset.name}")
    estimator_name = (config.estimator.name if config.estimator else config.confidence_level)
    estimator_type = ("lm_polygraph" if (config.estimator and config.estimator.use_lm_polygraph) else "custom")
    print(f"  Estimator: {estimator_name} ({estimator_type})")
    print(f"  Samples: {config.n_samples if config.n_samples else 'all'}")
    print(f"  Output Directory: {config.output_dir}")
    print()
    
    runner = ExperimentRunner(config)
    metrics = runner.run_experiment()
    
    print(f"\nExperiment completed!")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Average Confidence: {metrics['average_confidence']:.4f}")
    print(f"  ECE: {metrics['ece']:.4f}")
    print(f"  Results saved to: {runner.output_dir}")


if __name__ == "__main__":
    main()

