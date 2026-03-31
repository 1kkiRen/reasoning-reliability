| Model                    | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | math500 | bertscore     | 500 | Perplexity                 | 0.3540   | 0.8699      | 0.1657 | 0.2766 | 0.7308 | -1.1895  |
| Qwen/Qwen2.5-7B-Instruct | math500 | bertscore     | 500 | MaximumSequenceProbability | 0.3540   | 0.8699      | 0.5036 | 0.2369 | 0.8791 | 0.0828   |
| Qwen/Qwen2.5-7B-Instruct | math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.3540   | 0.8699      | 0.8252 | 0.1349 | 0.9258 | 0.4834   |
| Qwen/Qwen2.5-7B-Instruct | math500 | bertscore     | 500 | PTrue                      | 0.3540   | 0.8699      | 0.2532 | 0.5057 | 0.8261 | -0.3721  |
