| Model                      | Dataset  | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | -------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | omnimath | f1            | 500 | Perplexity                 | 0.0720   | 0.2247      | 0.5052 | 0.4503 | 0.1926 | -0.1020  |
| Qwen/Qwen2.5-1.5B-Instruct | omnimath | f1            | 500 | MaximumSequenceProbability | 0.0720   | 0.2247      | 0.6087 | 0.3790 | 0.2974 | 0.2323   |
| Qwen/Qwen2.5-1.5B-Instruct | omnimath | f1            | 500 | AttentionScore (layer=0)   | 0.0720   | 0.2247      | 0.6133 | 0.5288 | 0.2904 | 0.2100   |
| Qwen/Qwen2.5-1.5B-Instruct | omnimath | f1            | 500 | PTrue(final_answer)        | 0.0720   | 0.2247      | 0.4277 | 0.4456 | 0.1862 | -0.1223  |
