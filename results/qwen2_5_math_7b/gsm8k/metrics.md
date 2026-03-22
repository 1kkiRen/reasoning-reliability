| Model                         | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | accuracy      | 1319 | Perplexity                 | 0.8992   | 0.8992      | 0.6614 | 0.0898 | 0.9304 | 0.3295   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | accuracy      | 1319 | MaximumSequenceProbability | 0.8992   | 0.8992      | 0.7744 | 0.0926 | 0.9596 | 0.6343   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | accuracy      | 1319 | AttentionScore (layer=0)   | 0.8992   | 0.8992      | 0.7553 | 0.3481 | 0.9505 | 0.5395   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | accuracy      | 1319 | p_true                     | 0.8992   | 0.8992      | N/A    | N/A    | N/A    | N/A      |
