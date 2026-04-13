| Model                           | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.1160   | 0.2232      | 0.4342 | 0.5041 | 0.1575 | -0.2022  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.1160   | 0.2232      | 0.6827 | 0.4736 | 0.3074 | 0.2591   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.1160   | 0.2232      | 0.6894 | 0.5027 | 0.3109 | 0.2699   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.1160   | 0.2232      | 0.4804 | 0.3520 | 0.2256 | 0.0074   |
