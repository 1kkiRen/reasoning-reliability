| Model                           | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.3412   | 0.3431      | 0.5404 | 0.3526 | 0.3725 | 0.0812   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.3412   | 0.3431      | 0.6048 | 0.4258 | 0.4093 | 0.1815   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.3412   | 0.3431      | 0.6328 | 0.2933 | 0.4219 | 0.2158   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.3412   | 0.3431      | 0.4714 | 0.2427 | 0.3365 | -0.0167  |
