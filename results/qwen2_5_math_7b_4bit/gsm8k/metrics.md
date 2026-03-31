| Model                         | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | bertscore     | 1319 | Perplexity                 | 0.9014   | 0.9721      | 0.6165 | 0.0141 | 0.9784 | 0.2334   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | bertscore     | 1319 | MaximumSequenceProbability | 0.9014   | 0.9721      | 0.8752 | 0.0162 | 0.9932 | 0.7688   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | bertscore     | 1319 | AttentionScore (layer=0)   | 0.9014   | 0.9721      | 0.9959 | 0.4229 | 0.9972 | 0.9139   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | bertscore     | 1319 | PTrue                      | 0.9014   | 0.9721      | 0.9984 | 0.3977 | 0.9946 | 0.8202   |
