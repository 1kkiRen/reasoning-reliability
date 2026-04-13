| Model                         | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.7619   | 0.7619      | 0.6284 | 0.1846 | 0.8223 | 0.2930   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.7619   | 0.7619      | 0.6983 | 0.1995 | 0.8581 | 0.4654   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.7619   | 0.7619      | 0.7369 | 0.1859 | 0.8657 | 0.5024   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.7619   | 0.7619      | 0.7245 | 0.2287 | 0.8700 | 0.5231   |
