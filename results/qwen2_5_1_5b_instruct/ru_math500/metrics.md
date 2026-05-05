| Model                      | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.0500   | 0.1099      | 0.5878 | 0.4844 | 0.1093 | -0.0032  |
| Qwen/Qwen2.5-1.5B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.0500   | 0.1099      | 0.6579 | 0.6355 | 0.1602 | 0.2125   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.0500   | 0.1099      | 0.6263 | 0.7057 | 0.1505 | 0.1714   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.0500   | 0.1099      | 0.6502 | 0.4347 | 0.1698 | 0.2532   |
