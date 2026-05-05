| Model                           | Dataset     | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ----------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_omnimath | f1            | 1000 | Perplexity                 | 0.0200   | 0.1320      | 0.4019 | 0.5965 | 0.0785 | -0.2263  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_omnimath | f1            | 1000 | MaximumSequenceProbability | 0.0200   | 0.1320      | 0.5758 | 0.5787 | 0.1386 | 0.0259   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_omnimath | f1            | 1000 | AttentionScore (layer=0)   | 0.0200   | 0.1320      | 0.6649 | 0.5068 | 0.1692 | 0.1540   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_omnimath | f1            | 1000 | PTrue(final_answer)        | 0.0200   | 0.1320      | 0.4276 | 0.4585 | 0.1176 | -0.0623  |
