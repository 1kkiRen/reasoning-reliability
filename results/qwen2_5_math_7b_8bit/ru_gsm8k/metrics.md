| Model                         | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.7528   | 0.7532      | 0.6272 | 0.2038 | 0.8071 | 0.2563   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.7528   | 0.7532      | 0.6969 | 0.2145 | 0.8444 | 0.4301   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.7528   | 0.7532      | 0.7570 | 0.1594 | 0.8700 | 0.5497   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.7528   | 0.7532      | 0.7368 | 0.2093 | 0.8695 | 0.5473   |
