| Model                    | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.2168   | 0.2203      | 0.6742 | 0.4026 | 0.3139 | 0.2816   |
| Qwen/Qwen2.5-7B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.2168   | 0.2203      | 0.7461 | 0.5760 | 0.3747 | 0.4642   |
| Qwen/Qwen2.5-7B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.2168   | 0.2203      | 0.7125 | 0.4974 | 0.3357 | 0.3470   |
| Qwen/Qwen2.5-7B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.2168   | 0.2203      | 0.6586 | 0.3866 | 0.3098 | 0.2693   |
