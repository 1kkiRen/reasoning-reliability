| Model                         | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.8992   | 0.9001      | 0.6601 | 0.0883 | 0.9307 | 0.3260   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.8992   | 0.9001      | 0.7719 | 0.0910 | 0.9598 | 0.6316   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.8992   | 0.9001      | 0.7526 | 0.3496 | 0.9507 | 0.5363   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.8992   | 0.9001      | 0.7154 | 0.3040 | 0.9389 | 0.4116   |
