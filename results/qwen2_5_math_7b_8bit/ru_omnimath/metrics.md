| Model                         | Dataset     | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ----------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_omnimath | f1            | 1000 | Perplexity                 | 0.1300   | 0.3056      | 0.6703 | 0.6527 | 0.4233 | 0.3467   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_omnimath | f1            | 1000 | MaximumSequenceProbability | 0.1300   | 0.3056      | 0.6931 | 0.6616 | 0.4362 | 0.3846   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_omnimath | f1            | 1000 | AttentionScore (layer=0)   | 0.1300   | 0.3056      | 0.6336 | 0.3179 | 0.3774 | 0.2116   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_omnimath | f1            | 1000 | PTrue(final_answer)        | 0.1300   | 0.3056      | 0.5948 | 0.3040 | 0.3378 | 0.0949   |
