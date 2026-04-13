| Model                         | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.7566   | 0.7568      | 0.6317 | 0.1938 | 0.8165 | 0.2845   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.7566   | 0.7568      | 0.6995 | 0.2070 | 0.8499 | 0.4430   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.7566   | 0.7568      | 0.7303 | 0.1729 | 0.8597 | 0.4890   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.7566   | 0.7568      | 0.7147 | 0.1948 | 0.8636 | 0.5077   |
