| Model                      | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.0288   | 0.0288      | 0.5797 | 0.6202 | 0.0310 | 0.0195   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.0288   | 0.0288      | 0.7899 | 0.7400 | 0.0557 | 0.2626   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.0288   | 0.0288      | 0.8221 | 0.6598 | 0.0673 | 0.3769   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.0288   | 0.0288      | 0.9355 | 0.3396 | 0.0884 | 0.5843   |
