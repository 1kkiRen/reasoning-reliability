| Model                         | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.6680   | 0.7853      | 0.7772 | 0.1850 | 0.8907 | 0.5612   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.6680   | 0.7853      | 0.8320 | 0.1892 | 0.9207 | 0.7196   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.6680   | 0.7853      | 0.7885 | 0.0332 | 0.9055 | 0.6393   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.6680   | 0.7853      | 0.5541 | 0.1732 | 0.8066 | 0.1169   |
