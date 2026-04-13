| Model                       | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | f1            | 1319 | Perplexity                 | 0.7331   | 0.7538      | 0.6279 | 0.0606 | 0.8022 | 0.2289   |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.7331   | 0.7538      | 0.7078 | 0.0326 | 0.8466 | 0.4370   |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.7331   | 0.7538      | 0.6255 | 0.1167 | 0.8111 | 0.2705   |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.7331   | 0.7538      | 0.5927 | 0.1796 | 0.7925 | 0.1831   |
