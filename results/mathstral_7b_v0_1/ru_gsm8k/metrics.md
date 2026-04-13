| Model                       | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.5118   | 0.5752      | 0.4898 | 0.1738 | 0.5707 | -0.0144  |
| mistralai/Mathstral-7B-v0.1 | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.5118   | 0.5752      | 0.6553 | 0.1550 | 0.6924 | 0.3749   |
| mistralai/Mathstral-7B-v0.1 | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.5118   | 0.5752      | 0.6834 | 0.0565 | 0.7098 | 0.4307   |
| mistralai/Mathstral-7B-v0.1 | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.5118   | 0.5752      | 0.5118 | 0.1447 | 0.5842 | 0.0287   |
