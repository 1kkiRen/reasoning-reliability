| Model                         | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.6940   | 0.8056      | 0.7556 | 0.1717 | 0.8923 | 0.5045   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.6940   | 0.8056      | 0.7693 | 0.1746 | 0.9134 | 0.6258   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.6940   | 0.8056      | 0.7154 | 0.0559 | 0.8917 | 0.5012   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.6940   | 0.8056      | 0.5434 | 0.2135 | 0.8183 | 0.0796   |
