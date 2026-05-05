| Model                           | Dataset  | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | -------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | omnimath | f1            | 500 | Perplexity                 | 0.0680   | 0.2185      | 0.4442 | 0.4609 | 0.1574 | -0.1951  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | omnimath | f1            | 500 | MaximumSequenceProbability | 0.0680   | 0.2185      | 0.6574 | 0.4379 | 0.2957 | 0.2523   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | omnimath | f1            | 500 | AttentionScore (layer=0)   | 0.0680   | 0.2185      | 0.6800 | 0.4646 | 0.3188 | 0.3269   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | omnimath | f1            | 500 | PTrue(final_answer)        | 0.0680   | 0.2185      | 0.4966 | 0.4120 | 0.2037 | -0.0454  |
