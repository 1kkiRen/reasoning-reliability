| Model                      | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.0197   | 0.0201      | 0.5281 | 0.5846 | 0.0226 | 0.0329   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.0197   | 0.0201      | 0.6618 | 0.7507 | 0.0338 | 0.1757   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.0197   | 0.0201      | 0.7081 | 0.6361 | 0.0350 | 0.1918   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.0197   | 0.0201      | 0.9624 | 0.3561 | 0.0649 | 0.5737   |
