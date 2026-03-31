| Model                           | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 1319 | Perplexity                 | 0.2820   | 0.9070      | 0.6567 | 0.1687 | 0.9324 | 0.2922   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 1319 | MaximumSequenceProbability | 0.2820   | 0.9070      | 0.8688 | 0.0907 | 0.9658 | 0.6762   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 1319 | AttentionScore (layer=0)   | 0.2820   | 0.9070      | 0.9973 | 0.2724 | 0.9811 | 0.8524   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 1319 | PTrue                      | 0.2820   | 0.9070      | 0.5774 | 0.3365 | 0.9354 | 0.3266   |
