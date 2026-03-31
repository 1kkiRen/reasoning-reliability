| Model                           | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | bertscore     | 500 | Perplexity                 | 0.1200   | 0.6867      | 0.0771 | 0.2341 | 0.4695 | -0.9944  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | bertscore     | 500 | MaximumSequenceProbability | 0.1200   | 0.6867      | 0.7568 | 0.0691 | 0.7745 | 0.4010   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.1200   | 0.6867      | 0.9651 | 0.1553 | 0.8246 | 0.6302   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | bertscore     | 500 | PTrue                      | 0.1200   | 0.6867      | 0.7362 | 0.2075 | 0.7760 | 0.4081   |
