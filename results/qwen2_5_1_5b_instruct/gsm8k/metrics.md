| Model                      | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | accuracy      | 1319 | Perplexity                 | 0.2805   | 0.2805      | 0.6677 | 0.4566 | 0.3734 | 0.2607   |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | accuracy      | 1319 | MaximumSequenceProbability | 0.2805   | 0.2805      | 0.7184 | 0.5295 | 0.4041 | 0.3469   |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | accuracy      | 1319 | AttentionScore (layer=0)   | 0.2805   | 0.2805      | 0.6458 | 0.3407 | 0.3561 | 0.2121   |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | accuracy      | 1319 | PTrue                      | 0.2805   | 0.2805      | 0.3608 | 0.1730 | 0.1928 | -0.2463  |
