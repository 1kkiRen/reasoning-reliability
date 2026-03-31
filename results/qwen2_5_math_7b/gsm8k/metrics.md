| Model                         | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | bertscore     | 1319 | Perplexity                 | 0.8992   | 0.9603      | 0.6355 | 0.0260 | 0.9656 | 0.1394   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | bertscore     | 1319 | MaximumSequenceProbability | 0.8992   | 0.9603      | 0.8420 | 0.0284 | 0.9888 | 0.7337   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | bertscore     | 1319 | AttentionScore (layer=0)   | 0.8992   | 0.9603      | 0.9764 | 0.4114 | 0.9953 | 0.9018   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | bertscore     | 1319 | PTrue                      | 0.8992   | 0.9603      | 0.9975 | 0.3626 | 0.9953 | 0.9019   |
