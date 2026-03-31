| Model                         | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | bertscore     | 1319 | Perplexity                 | 0.9075   | 0.9589      | 0.5984 | 0.0296 | 0.9625 | 0.0983   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | bertscore     | 1319 | MaximumSequenceProbability | 0.9075   | 0.9589      | 0.8356 | 0.0317 | 0.9883 | 0.7345   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | bertscore     | 1319 | AttentionScore (layer=0)   | 0.9075   | 0.9589      | 0.9796 | 0.4397 | 0.9961 | 0.9254   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | bertscore     | 1319 | PTrue                      | 0.9075   | 0.9589      | 0.9989 | 0.3674 | 0.9950 | 0.9001   |
