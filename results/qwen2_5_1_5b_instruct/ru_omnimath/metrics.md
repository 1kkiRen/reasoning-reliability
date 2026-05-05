| Model                      | Dataset     | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ----------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | ru_omnimath | f1            | 1000 | Perplexity                 | 0.0070   | 0.0729      | 0.4115 | 0.6785 | 0.0422 | -0.1776  |
| Qwen/Qwen2.5-1.5B-Instruct | ru_omnimath | f1            | 1000 | MaximumSequenceProbability | 0.0070   | 0.0729      | 0.6052 | 0.8360 | 0.0820 | 0.0523   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_omnimath | f1            | 1000 | AttentionScore (layer=0)   | 0.0070   | 0.0729      | 0.6641 | 0.5718 | 0.0882 | 0.0877   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_omnimath | f1            | 1000 | PTrue(final_answer)        | 0.0070   | 0.0729      | 0.4968 | 0.4822 | 0.0785 | 0.0319   |
