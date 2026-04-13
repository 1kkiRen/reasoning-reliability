| Model                           | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.0462   | 0.0469      | 0.4604 | 0.6420 | 0.0392 | -0.0533  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.0462   | 0.0469      | 0.6594 | 0.6283 | 0.0729 | 0.1815   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.0462   | 0.0469      | 0.7207 | 0.5204 | 0.0771 | 0.2115   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.0462   | 0.0469      | 0.7354 | 0.5825 | 0.0775 | 0.2138   |
