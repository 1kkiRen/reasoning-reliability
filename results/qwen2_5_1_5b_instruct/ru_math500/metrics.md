| Model                      | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | ru_math500 | bertscore     | 500 | Perplexity                 | 0.0580   | 0.2675      | 0.4683 | 0.3254 | 0.2382 | -0.0873  |
| Qwen/Qwen2.5-1.5B-Instruct | ru_math500 | bertscore     | 500 | MaximumSequenceProbability | 0.0580   | 0.2675      | 0.6069 | 0.4500 | 0.3474 | 0.2374   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.0580   | 0.2675      | 0.6222 | 0.4985 | 0.3429 | 0.2238   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_math500 | bertscore     | 500 | PTrue                      | 0.0580   | 0.2675      | 0.7996 | 0.3921 | 0.4841 | 0.6437   |
