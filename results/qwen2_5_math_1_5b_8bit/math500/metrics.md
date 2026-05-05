| Model                           | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.1980   | 0.3515      | 0.5979 | 0.2376 | 0.3988 | 0.1342   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.1980   | 0.3515      | 0.6972 | 0.4117 | 0.4764 | 0.3501   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.1980   | 0.3515      | 0.6686 | 0.3991 | 0.4545 | 0.2894   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.1980   | 0.3515      | 0.4673 | 0.2251 | 0.3212 | -0.0815  |
