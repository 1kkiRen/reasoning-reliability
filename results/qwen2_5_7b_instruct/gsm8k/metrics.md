| Model                    | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.2775   | 0.2816      | 0.6043 | 0.4089 | 0.3342 | 0.1469   |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.2775   | 0.2816      | 0.7119 | 0.5147 | 0.4169 | 0.3790   |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.2775   | 0.2816      | 0.6931 | 0.3862 | 0.4026 | 0.3390   |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.2775   | 0.2816      | 0.6432 | 0.2754 | 0.3612 | 0.2227   |
