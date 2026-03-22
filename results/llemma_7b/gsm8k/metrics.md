| Model                | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| EleutherAI/llemma_7b | gsm8k   | accuracy      | 1319 | Perplexity                 | 0.0174   | 0.0174      | 0.3371 | 0.6883 | 0.0083 | -0.1294  |
| EleutherAI/llemma_7b | gsm8k   | accuracy      | 1319 | MaximumSequenceProbability | 0.0174   | 0.0174      | 0.3371 | 0.6883 | 0.0083 | -0.1294  |
| EleutherAI/llemma_7b | gsm8k   | accuracy      | 1319 | AttentionScore (layer=0)   | 0.0174   | 0.0174      | 0.6717 | 0.8123 | 0.0277 | 0.1456   |
| EleutherAI/llemma_7b | gsm8k   | accuracy      | 1319 | p_true                     | 0.0174   | 0.0174      | N/A    | N/A    | N/A    | N/A      |
