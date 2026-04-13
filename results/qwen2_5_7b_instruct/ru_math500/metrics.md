| Model                    | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.2760   | 0.4369      | 0.5304 | 0.2217 | 0.4075 | -0.0791  |
| Qwen/Qwen2.5-7B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.2760   | 0.4369      | 0.6144 | 0.2926 | 0.5336 | 0.2762   |
| Qwen/Qwen2.5-7B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.2760   | 0.4369      | 0.6381 | 0.3476 | 0.5293 | 0.2642   |
| Qwen/Qwen2.5-7B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.2760   | 0.4369      | 0.5740 | 0.1226 | 0.4836 | 0.1354   |
