| Model                    | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.2312   | 0.2358      | 0.6695 | 0.4043 | 0.3237 | 0.2599   |
| Qwen/Qwen2.5-7B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.2312   | 0.2358      | 0.7281 | 0.5421 | 0.3787 | 0.4211   |
| Qwen/Qwen2.5-7B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.2312   | 0.2358      | 0.6899 | 0.4250 | 0.3445 | 0.3208   |
| Qwen/Qwen2.5-7B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.2312   | 0.2358      | 0.6352 | 0.3301 | 0.3078 | 0.2132   |
