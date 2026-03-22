| Model                       | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | accuracy      | 1319 | Perplexity                 | 0.7331   | 0.7331      | 0.6088 | 0.0524 | 0.7789 | 0.2031   |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | accuracy      | 1319 | MaximumSequenceProbability | 0.7331   | 0.7331      | 0.6992 | 0.0540 | 0.8309 | 0.4310   |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | accuracy      | 1319 | AttentionScore (layer=0)   | 0.7331   | 0.7331      | 0.6333 | 0.0857 | 0.7964 | 0.2797   |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | accuracy      | 1319 | p_true                     | 0.7331   | 0.7331      | N/A    | N/A    | N/A    | N/A      |
