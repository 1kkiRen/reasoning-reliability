| Model                         | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.7120   | 0.8279      | 0.7586 | 0.1474 | 0.9141 | 0.5557   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.7120   | 0.8279      | 0.7951 | 0.1507 | 0.9288 | 0.6503   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.7120   | 0.8279      | 0.7484 | 0.0792 | 0.9121 | 0.5424   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.7120   | 0.8279      | 0.5984 | 0.2489 | 0.8521 | 0.1561   |
