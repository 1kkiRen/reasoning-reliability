| Model                           | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.0546   | 0.0558      | 0.6212 | 0.6810 | 0.0809 | 0.1549   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.0546   | 0.0558      | 0.7440 | 0.6674 | 0.1043 | 0.3010   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.0546   | 0.0558      | 0.7152 | 0.5382 | 0.0839 | 0.1734   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.0546   | 0.0558      | 0.5847 | 0.5034 | 0.0627 | 0.0413   |
