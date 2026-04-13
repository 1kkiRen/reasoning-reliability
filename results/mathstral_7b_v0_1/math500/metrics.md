| Model                       | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | math500 | f1            | 500 | Perplexity                 | 0.4260   | 0.5849      | 0.5724 | 0.1032 | 0.5834 | -0.0017  |
| mistralai/Mathstral-7B-v0.1 | math500 | f1            | 500 | MaximumSequenceProbability | 0.4260   | 0.5849      | 0.7312 | 0.2204 | 0.7474 | 0.5289   |
| mistralai/Mathstral-7B-v0.1 | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.4260   | 0.5849      | 0.6816 | 0.2359 | 0.7129 | 0.4175   |
| mistralai/Mathstral-7B-v0.1 | math500 | f1            | 500 | PTrue(final_answer)        | 0.4260   | 0.5849      | 0.4354 | 0.1953 | 0.5417 | -0.1366  |
