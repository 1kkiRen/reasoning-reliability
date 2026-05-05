| Model                           | Dataset     | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ----------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_omnimath | f1            | 1000 | Perplexity                 | 0.0870   | 0.2512      | 0.5466 | 0.3371 | 0.2577 | 0.0189   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_omnimath | f1            | 1000 | MaximumSequenceProbability | 0.0870   | 0.2512      | 0.6177 | 0.5754 | 0.3094 | 0.1810   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_omnimath | f1            | 1000 | AttentionScore (layer=0)   | 0.0870   | 0.2512      | 0.5776 | 0.4891 | 0.2765 | 0.0779   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_omnimath | f1            | 1000 | PTrue(final_answer)        | 0.0870   | 0.2512      | 0.3675 | 0.3653 | 0.1899 | -0.1936  |
