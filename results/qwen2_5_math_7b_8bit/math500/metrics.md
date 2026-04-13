| Model                         | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.7140   | 0.8308      | 0.7468 | 0.1492 | 0.9086 | 0.5107   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.7140   | 0.8308      | 0.7901 | 0.1541 | 0.9300 | 0.6502   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.7140   | 0.8308      | 0.7419 | 0.0700 | 0.9212 | 0.5927   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.7140   | 0.8308      | 0.5519 | 0.2205 | 0.8410 | 0.0685   |
