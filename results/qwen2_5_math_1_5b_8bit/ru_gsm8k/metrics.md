| Model                           | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.0675   | 0.0677      | 0.5641 | 0.6108 | 0.0879 | 0.1110   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.0675   | 0.0677      | 0.7027 | 0.6738 | 0.1105 | 0.2351   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.0675   | 0.0677      | 0.6838 | 0.5289 | 0.0968 | 0.1601   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.0675   | 0.0677      | 0.6512 | 0.5769 | 0.0987 | 0.1701   |
