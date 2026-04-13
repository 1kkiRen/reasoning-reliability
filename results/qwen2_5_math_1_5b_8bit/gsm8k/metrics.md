| Model                           | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.2820   | 0.2855      | 0.6158 | 0.4766 | 0.3607 | 0.2102   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.2820   | 0.2855      | 0.6692 | 0.5537 | 0.3900 | 0.2922   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.2820   | 0.2855      | 0.6599 | 0.4030 | 0.3792 | 0.2617   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.2820   | 0.2855      | 0.4471 | 0.3172 | 0.2468 | -0.1085  |
