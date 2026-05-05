| Model                           | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.0455   | 0.0458      | 0.4712 | 0.6806 | 0.0391 | -0.0468  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.0455   | 0.0458      | 0.6973 | 0.6621 | 0.0774 | 0.2244   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.0455   | 0.0458      | 0.7382 | 0.5548 | 0.0797 | 0.2408   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.0455   | 0.0458      | 0.7110 | 0.5576 | 0.0745 | 0.2038   |
