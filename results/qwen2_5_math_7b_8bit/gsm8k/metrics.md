| Model                         | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | accuracy      | 1319 | Perplexity                 | 0.9075   | 0.9075      | 0.6423 | 0.0839 | 0.9288 | 0.2469   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | accuracy      | 1319 | MaximumSequenceProbability | 0.9075   | 0.9075      | 0.7615 | 0.0859 | 0.9583 | 0.5797   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | accuracy      | 1319 | AttentionScore (layer=0)   | 0.9075   | 0.9075      | 0.7558 | 0.3891 | 0.9489 | 0.4737   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | accuracy      | 1319 | p_true                     | 0.9075   | 0.9075      | N/A    | N/A    | N/A    | N/A      |
