| Model                           | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.2623   | 0.2659      | 0.6265 | 0.4189 | 0.3528 | 0.2476   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.2623   | 0.2659      | 0.6888 | 0.4855 | 0.3949 | 0.3672   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.2623   | 0.2659      | 0.6714 | 0.3727 | 0.3645 | 0.2806   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.2623   | 0.2659      | 0.4548 | 0.2991 | 0.2582 | -0.0210  |
