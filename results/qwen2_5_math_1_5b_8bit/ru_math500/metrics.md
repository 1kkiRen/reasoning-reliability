| Model                           | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.1200   | 0.2525      | 0.4648 | 0.6027 | 0.1943 | -0.1746  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.1200   | 0.2525      | 0.6498 | 0.5055 | 0.3277 | 0.2231   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.1200   | 0.2525      | 0.6541 | 0.4454 | 0.3305 | 0.2314   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.1200   | 0.2525      | 0.3963 | 0.3861 | 0.2140 | -0.1159  |
