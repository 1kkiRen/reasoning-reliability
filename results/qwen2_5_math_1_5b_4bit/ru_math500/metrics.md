| Model                           | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | bertscore     | 500 | Perplexity                 | 0.1160   | 0.6605      | 0.0293 | 0.3610 | 0.4150 | -1.0651  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | bertscore     | 500 | MaximumSequenceProbability | 0.1160   | 0.6605      | 0.6988 | 0.1233 | 0.7199 | 0.2543   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.1160   | 0.6605      | 0.9838 | 0.1319 | 0.8192 | 0.6839   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | bertscore     | 500 | PTrue                      | 0.1160   | 0.6605      | 0.8266 | 0.2518 | 0.7903 | 0.5590   |
