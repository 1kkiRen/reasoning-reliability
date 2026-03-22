| Model                           | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | accuracy      | 1319 | Perplexity                 | 0.2540   | 0.2540      | 0.6266 | 0.4349 | 0.3403 | 0.2486   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | accuracy      | 1319 | MaximumSequenceProbability | 0.2540   | 0.2540      | 0.6877 | 0.5183 | 0.3794 | 0.3611   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | accuracy      | 1319 | AttentionScore (layer=0)   | 0.2540   | 0.2540      | 0.6698 | 0.2519 | 0.3496 | 0.2753   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | accuracy      | 1319 | PTrue                      | 0.2540   | 0.2540      | 0.5236 | 0.1787 | 0.2502 | -0.0104  |
