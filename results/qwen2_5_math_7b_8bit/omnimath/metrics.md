| Model                         | Dataset  | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | -------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | omnimath | f1            | 500 | Perplexity                 | 0.2220   | 0.3936      | 0.7047 | 0.5612 | 0.5572 | 0.4625   |
| Qwen/Qwen2.5-Math-7B-Instruct | omnimath | f1            | 500 | MaximumSequenceProbability | 0.2220   | 0.3936      | 0.7120 | 0.5689 | 0.5700 | 0.4984   |
| Qwen/Qwen2.5-Math-7B-Instruct | omnimath | f1            | 500 | AttentionScore (layer=0)   | 0.2220   | 0.3936      | 0.6738 | 0.2717 | 0.5303 | 0.3864   |
| Qwen/Qwen2.5-Math-7B-Instruct | omnimath | f1            | 500 | PTrue(final_answer)        | 0.2220   | 0.3936      | 0.5555 | 0.1508 | 0.3969 | 0.0100   |
