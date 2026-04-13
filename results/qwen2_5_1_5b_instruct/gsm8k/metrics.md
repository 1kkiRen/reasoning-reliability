| Model                      | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.2805   | 0.2856      | 0.6595 | 0.4490 | 0.3763 | 0.2538   |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.2805   | 0.2856      | 0.7096 | 0.5219 | 0.4065 | 0.3382   |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.2805   | 0.2856      | 0.6422 | 0.3331 | 0.3602 | 0.2087   |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.2805   | 0.2856      | 0.6325 | 0.3659 | 0.3426 | 0.1596   |
