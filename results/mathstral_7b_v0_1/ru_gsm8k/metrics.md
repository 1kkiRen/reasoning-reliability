| Model                       | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.5155   | 0.5787      | 0.5010 | 0.1709 | 0.5827 | 0.0134   |
| mistralai/Mathstral-7B-v0.1 | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.5155   | 0.5787      | 0.6549 | 0.1720 | 0.7004 | 0.3916   |
| mistralai/Mathstral-7B-v0.1 | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.5155   | 0.5787      | 0.6758 | 0.0624 | 0.7113 | 0.4266   |
| mistralai/Mathstral-7B-v0.1 | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.5155   | 0.5787      | 0.5131 | 0.1437 | 0.5892 | 0.0343   |
