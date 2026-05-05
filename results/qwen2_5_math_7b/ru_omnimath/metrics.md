| Model                         | Dataset     | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ----------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_omnimath | f1            | 1000 | Perplexity                 | 0.1290   | 0.3086      | 0.6729 | 0.6576 | 0.4420 | 0.3944   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_omnimath | f1            | 1000 | MaximumSequenceProbability | 0.1290   | 0.3086      | 0.6849 | 0.6649 | 0.4480 | 0.4123   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_omnimath | f1            | 1000 | AttentionScore (layer=0)   | 0.1290   | 0.3086      | 0.6119 | 0.3340 | 0.3769 | 0.2027   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_omnimath | f1            | 1000 | PTrue(final_answer)        | 0.1290   | 0.3086      | 0.5863 | 0.3466 | 0.3389 | 0.0907   |
