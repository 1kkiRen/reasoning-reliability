| Model                         | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.7400   | 0.7401      | 0.5995 | 0.2189 | 0.7927 | 0.2372   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.7400   | 0.7401      | 0.6757 | 0.2294 | 0.8326 | 0.4162   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.7400   | 0.7401      | 0.7482 | 0.1283 | 0.8515 | 0.5007   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.7400   | 0.7401      | 0.6898 | 0.1725 | 0.8375 | 0.4378   |
