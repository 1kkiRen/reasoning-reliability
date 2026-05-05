| Model                           | Dataset     | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ----------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_omnimath | f1            | 1000 | Perplexity                 | 0.0590   | 0.2071      | 0.5321 | 0.5673 | 0.2128 | 0.0181   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_omnimath | f1            | 1000 | MaximumSequenceProbability | 0.0590   | 0.2071      | 0.5653 | 0.5278 | 0.2445 | 0.1248   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_omnimath | f1            | 1000 | AttentionScore (layer=0)   | 0.0590   | 0.2071      | 0.5493 | 0.5572 | 0.2088 | 0.0049   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_omnimath | f1            | 1000 | PTrue(final_answer)        | 0.0590   | 0.2071      | 0.3880 | 0.4534 | 0.1575 | -0.1680  |
