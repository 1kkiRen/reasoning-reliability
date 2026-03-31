| Model                           | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 1319 | Perplexity                 | 0.2828   | 0.9157      | 0.4566 | 0.2241 | 0.8862 | -0.3772  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 1319 | MaximumSequenceProbability | 0.2828   | 0.9157      | 0.6862 | 0.1512 | 0.9458 | 0.3799   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 1319 | AttentionScore (layer=0)   | 0.2828   | 0.9157      | 0.9961 | 0.3333 | 0.9815 | 0.8340   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 1319 | PTrue                      | 0.2828   | 0.9157      | 0.6600 | 0.3897 | 0.9492 | 0.4237   |
