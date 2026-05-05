| Model                           | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.1220   | 0.2327      | 0.4093 | 0.4833 | 0.1574 | -0.2289  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.1220   | 0.2327      | 0.6492 | 0.5444 | 0.3079 | 0.2271   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.1220   | 0.2327      | 0.6805 | 0.4597 | 0.3049 | 0.2181   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.1220   | 0.2327      | 0.4849 | 0.3531 | 0.2353 | 0.0074   |
