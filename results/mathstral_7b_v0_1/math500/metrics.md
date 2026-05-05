| Model                       | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | math500 | f1            | 500 | Perplexity                 | 0.4220   | 0.5922      | 0.5566 | 0.1211 | 0.5810 | -0.0331  |
| mistralai/Mathstral-7B-v0.1 | math500 | f1            | 500 | MaximumSequenceProbability | 0.4220   | 0.5922      | 0.7253 | 0.1882 | 0.7445 | 0.5029   |
| mistralai/Mathstral-7B-v0.1 | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.4220   | 0.5922      | 0.6762 | 0.2318 | 0.7155 | 0.4079   |
| mistralai/Mathstral-7B-v0.1 | math500 | f1            | 500 | PTrue(final_answer)        | 0.4220   | 0.5922      | 0.4351 | 0.1895 | 0.5428 | -0.1583  |
