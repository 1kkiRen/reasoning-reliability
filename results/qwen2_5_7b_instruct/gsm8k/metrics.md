| Model                    | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.2828   | 0.2862      | 0.5898 | 0.4283 | 0.3382 | 0.1448   |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.2828   | 0.2862      | 0.6974 | 0.5244 | 0.4148 | 0.3592   |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.2828   | 0.2862      | 0.6824 | 0.3758 | 0.4050 | 0.3316   |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.2828   | 0.2862      | 0.6272 | 0.2642 | 0.3635 | 0.2156   |
