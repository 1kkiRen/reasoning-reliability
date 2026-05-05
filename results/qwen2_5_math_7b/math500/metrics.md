| Model                         | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.6800   | 0.7921      | 0.7746 | 0.1777 | 0.8922 | 0.5492   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.6800   | 0.7921      | 0.7934 | 0.1806 | 0.9152 | 0.6736   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.6800   | 0.7921      | 0.7359 | 0.0727 | 0.8910 | 0.5427   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.6800   | 0.7921      | 0.5128 | 0.2248 | 0.7931 | 0.0120   |
