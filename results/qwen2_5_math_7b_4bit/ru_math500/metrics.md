| Model                         | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.6600   | 0.7731      | 0.6776 | 0.1887 | 0.8486 | 0.3848   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.6600   | 0.7731      | 0.7269 | 0.1949 | 0.8724 | 0.5047   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.6600   | 0.7731      | 0.7126 | 0.0668 | 0.8628 | 0.4566   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.6600   | 0.7731      | 0.6814 | 0.1679 | 0.8408 | 0.3459   |
