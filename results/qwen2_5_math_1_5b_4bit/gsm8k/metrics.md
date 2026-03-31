| Model                           | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 1319 | Perplexity                 | 0.2540   | 0.9058      | 0.4784 | 0.2478 | 0.8968 | -0.0987  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 1319 | MaximumSequenceProbability | 0.2540   | 0.9058      | 0.7474 | 0.1586 | 0.9498 | 0.5054   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 1319 | AttentionScore (layer=0)   | 0.2540   | 0.9058      | 0.9595 | 0.4327 | 0.9679 | 0.7113   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 1319 | PTrue                      | 0.2540   | 0.9058      | 0.5564 | 0.3990 | 0.9342 | 0.3271   |
