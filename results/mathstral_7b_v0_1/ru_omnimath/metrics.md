| Model                       | Dataset     | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ----------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | ru_omnimath | f1            | 1000 | Perplexity                 | 0.0340   | 0.2284      | N/A    | 0.5657 | 0.1969 | -0.1133  |
| mistralai/Mathstral-7B-v0.1 | ru_omnimath | f1            | 1000 | MaximumSequenceProbability | 0.0340   | 0.2284      | 0.5755 | 0.4120 | 0.2499 | 0.0736   |
| mistralai/Mathstral-7B-v0.1 | ru_omnimath | f1            | 1000 | AttentionScore (layer=0)   | 0.0340   | 0.2284      | N/A    | 0.4997 | 0.2489 | 0.0701   |
| mistralai/Mathstral-7B-v0.1 | ru_omnimath | f1            | 1000 | PTrue(final_answer)        | 0.0340   | 0.2284      | 0.4769 | 0.3709 | 0.1968 | -0.1135  |
