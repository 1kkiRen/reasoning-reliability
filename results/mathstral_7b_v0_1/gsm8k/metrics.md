| Model                       | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | f1            | 1319 | Perplexity                 | 0.7574   | 0.7797      | 0.6294 | 0.1003 | 0.8239 | 0.2293   |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.7574   | 0.7797      | 0.7348 | 0.0382 | 0.8814 | 0.5260   |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.7574   | 0.7797      | 0.6630 | 0.1442 | 0.8508 | 0.3679   |
| mistralai/Mathstral-7B-v0.1 | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.7574   | 0.7797      | 0.6189 | 0.2032 | 0.8270 | 0.2452   |
