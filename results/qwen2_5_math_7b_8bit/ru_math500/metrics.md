| Model                         | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.6780   | 0.8080      | 0.6612 | 0.1599 | 0.8694 | 0.3586   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.6780   | 0.8080      | 0.7370 | 0.1666 | 0.9007 | 0.5425   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.6780   | 0.8080      | 0.7314 | 0.0591 | 0.9026 | 0.5533   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.6780   | 0.8080      | 0.6186 | 0.2333 | 0.8504 | 0.2468   |
