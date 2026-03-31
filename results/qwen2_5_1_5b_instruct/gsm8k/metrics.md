| Model                      | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | bertscore     | 1319 | Perplexity                 | 0.2805   | 0.7619      | 0.6061 | 0.0710 | 0.8014 | 0.1925   |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | bertscore     | 1319 | MaximumSequenceProbability | 0.2805   | 0.7619      | 0.6243 | 0.0529 | 0.8047 | 0.2088   |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | bertscore     | 1319 | AttentionScore (layer=0)   | 0.2805   | 0.7619      | 0.5975 | 0.2039 | 0.7813 | 0.0948   |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | bertscore     | 1319 | PTrue                      | 0.2805   | 0.7619      | 0.9372 | 0.2781 | 0.9405 | 0.8716   |
