| Model                           | Dataset  | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | -------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | omnimath | f1            | 500 | Perplexity                 | 0.0760   | 0.2364      | 0.4544 | 0.3866 | 0.2054 | -0.0980  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | omnimath | f1            | 500 | MaximumSequenceProbability | 0.0760   | 0.2364      | 0.6811 | 0.4787 | 0.3390 | 0.3248   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | omnimath | f1            | 500 | AttentionScore (layer=0)   | 0.0760   | 0.2364      | 0.6888 | 0.5009 | 0.3473 | 0.3510   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | omnimath | f1            | 500 | PTrue(final_answer)        | 0.0760   | 0.2364      | 0.5553 | 0.3838 | 0.2511 | 0.0466   |
