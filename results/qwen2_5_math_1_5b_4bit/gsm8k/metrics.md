| Model                           | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.2540   | 0.2567      | 0.6271 | 0.4304 | 0.3435 | 0.2494   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.2540   | 0.2567      | 0.6864 | 0.5138 | 0.3825 | 0.3611   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.2540   | 0.2567      | 0.6658 | 0.2473 | 0.3520 | 0.2739   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.2540   | 0.2567      | 0.4738 | 0.2881 | 0.2550 | -0.0043  |
