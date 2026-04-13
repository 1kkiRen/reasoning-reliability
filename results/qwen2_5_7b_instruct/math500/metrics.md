| Model                    | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.3540   | 0.4907      | 0.5540 | 0.2330 | 0.4798 | -0.0294  |
| Qwen/Qwen2.5-7B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.3540   | 0.4907      | 0.6889 | 0.1901 | 0.6398 | 0.4350   |
| Qwen/Qwen2.5-7B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.3540   | 0.4907      | 0.6901 | 0.2917 | 0.6372 | 0.4275   |
| Qwen/Qwen2.5-7B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.3540   | 0.4907      | 0.4282 | 0.2053 | 0.4503 | -0.1151  |
