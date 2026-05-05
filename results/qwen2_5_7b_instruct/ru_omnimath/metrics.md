| Model                    | Dataset     | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ----------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | ru_omnimath | f1            | 1000 | Perplexity                 | 0.0680   | 0.2577      | 0.5940 | 0.4229 | 0.2899 | 0.1008   |
| Qwen/Qwen2.5-7B-Instruct | ru_omnimath | f1            | 1000 | MaximumSequenceProbability | 0.0680   | 0.2577      | 0.6217 | 0.4650 | 0.3358 | 0.2468   |
| Qwen/Qwen2.5-7B-Instruct | ru_omnimath | f1            | 1000 | AttentionScore (layer=0)   | 0.0680   | 0.2577      | 0.5481 | 0.5137 | 0.2766 | 0.0584   |
| Qwen/Qwen2.5-7B-Instruct | ru_omnimath | f1            | 1000 | PTrue(final_answer)        | 0.0680   | 0.2577      | 0.5059 | 0.1621 | 0.2625 | 0.0136   |
