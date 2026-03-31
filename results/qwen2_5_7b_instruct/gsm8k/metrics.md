| Model                    | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | bertscore     | 1319 | Perplexity                 | 0.2775   | 0.8858      | 0.5154 | 0.2370 | 0.8757 | -0.0926  |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | bertscore     | 1319 | MaximumSequenceProbability | 0.2775   | 0.8858      | 0.7355 | 0.1269 | 0.9337 | 0.4682   |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | bertscore     | 1319 | AttentionScore (layer=0)   | 0.2775   | 0.8858      | 0.8773 | 0.2775 | 0.9384 | 0.5141   |
| Qwen/Qwen2.5-7B-Instruct | gsm8k   | bertscore     | 1319 | PTrue                      | 0.2775   | 0.8858      | 0.5435 | 0.3637 | 0.9144 | 0.2820   |
