| Model                           | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.1460   | 0.2725      | 0.4549 | 0.4234 | 0.2142 | -0.1683  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.1460   | 0.2725      | 0.5713 | 0.4756 | 0.3055 | 0.0957   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.1460   | 0.2725      | 0.6181 | 0.4860 | 0.3255 | 0.1537   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.1460   | 0.2725      | 0.4511 | 0.3498 | 0.2750 | 0.0075   |
