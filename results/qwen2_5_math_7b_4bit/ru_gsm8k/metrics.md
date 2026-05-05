| Model                         | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.7460   | 0.7462      | 0.6193 | 0.2051 | 0.8030 | 0.2611   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.7460   | 0.7462      | 0.6790 | 0.2174 | 0.8351 | 0.4080   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.7460   | 0.7462      | 0.7312 | 0.1532 | 0.8481 | 0.4671   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.7460   | 0.7462      | 0.6806 | 0.1766 | 0.8376 | 0.4191   |
