| Model                           | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | accuracy      | 1319 | Perplexity                 | 0.2828   | 0.2828      | 0.5974 | 0.4492 | 0.3424 | 0.1680   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | accuracy      | 1319 | MaximumSequenceProbability | 0.2828   | 0.2828      | 0.6562 | 0.5098 | 0.3976 | 0.3224   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | accuracy      | 1319 | AttentionScore (layer=0)   | 0.2828   | 0.2828      | 0.6759 | 0.3382 | 0.3976 | 0.3226   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | accuracy      | 1319 | PTrue                      | 0.2828   | 0.2828      | 0.5086 | 0.1962 | 0.2642 | -0.0506  |
