| Model                           | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | bertscore     | 500 | Perplexity                 | 0.1980   | 0.8740      | 0.0562 | 0.4202 | 0.7085 | -1.4810  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | bertscore     | 500 | MaximumSequenceProbability | 0.1980   | 0.8740      | 0.6441 | 0.2069 | 0.8967 | 0.2056   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.1980   | 0.8740      | 0.9387 | 0.1364 | 0.9418 | 0.6099   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | bertscore     | 500 | PTrue                      | 0.1980   | 0.8740      | 0.7286 | 0.3168 | 0.9238 | 0.4486   |
