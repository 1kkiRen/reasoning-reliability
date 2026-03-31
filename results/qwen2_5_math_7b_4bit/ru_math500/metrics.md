| Model                         | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | bertscore     | 500 | Perplexity                 | 0.6680   | 0.9143      | 0.8399 | 0.0188 | 0.9532 | 0.4979   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | bertscore     | 500 | MaximumSequenceProbability | 0.6680   | 0.9143      | 0.8801 | 0.0230 | 0.9602 | 0.5877   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.6680   | 0.9143      | 0.8740 | 0.1818 | 0.9549 | 0.5197   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | bertscore     | 500 | PTrue                      | 0.6680   | 0.9143      | 0.8775 | 0.3491 | 0.9564 | 0.5383   |
