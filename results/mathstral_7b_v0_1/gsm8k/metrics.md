| Model                       | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | bertscore     | 1319 | Perplexity                 | 0.7331   | 0.9687      | 0.5861 | 0.2532 | 0.9684 | -0.0114  |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | bertscore     | 1319 | MaximumSequenceProbability | 0.7331   | 0.9687      | 0.9423 | 0.2036 | 0.9855 | 0.5632   |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | bertscore     | 1319 | AttentionScore (layer=0)   | 0.7331   | 0.9687      | 0.9982 | 0.3340 | 0.9860 | 0.5795   |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | bertscore     | 1319 | PTrue                      | 0.7331   | 0.9687      | 0.9854 | 0.4008 | 0.9851 | 0.5496   |
