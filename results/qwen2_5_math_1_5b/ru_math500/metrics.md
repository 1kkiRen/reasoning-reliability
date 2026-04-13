| Model                           | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.1440   | 0.2679      | 0.4131 | 0.6014 | 0.1835 | -0.2455  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.1440   | 0.2679      | 0.6327 | 0.6326 | 0.3564 | 0.2581   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.1440   | 0.2679      | 0.6875 | 0.4501 | 0.3851 | 0.3416   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.1440   | 0.2679      | 0.4390 | 0.3680 | 0.2506 | -0.0500  |
