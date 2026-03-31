| Model                         | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | bertscore     | 500 | Perplexity                 | 0.7140   | 0.9528      | 0.9193 | 0.0107 | 0.9789 | 0.5870   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | bertscore     | 500 | MaximumSequenceProbability | 0.7140   | 0.9528      | 0.9493 | 0.0145 | 0.9853 | 0.7286   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.7140   | 0.9528      | 0.9750 | 0.1966 | 0.9859 | 0.7434   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | bertscore     | 500 | PTrue                      | 0.7140   | 0.9528      | 0.9984 | 0.3482 | 0.9836 | 0.6916   |
