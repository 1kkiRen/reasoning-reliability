| Model                           | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | bertscore     | 500 | Perplexity                 | 0.2160   | 0.8621      | 0.1479 | 0.3343 | 0.7277 | -1.1040  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | bertscore     | 500 | MaximumSequenceProbability | 0.2160   | 0.8621      | 0.8711 | 0.1099 | 0.9342 | 0.5946   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.2160   | 0.8621      | 0.9873 | 0.1492 | 0.9504 | 0.7275   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | bertscore     | 500 | PTrue                      | 0.2160   | 0.8621      | 0.6117 | 0.3616 | 0.8978 | 0.2946   |
