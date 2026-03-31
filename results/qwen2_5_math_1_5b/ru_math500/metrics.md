| Model                           | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | bertscore     | 500 | Perplexity                 | 0.1440   | 0.6753      | 0.0460 | 0.2593 | 0.4248 | -1.0788  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | bertscore     | 500 | MaximumSequenceProbability | 0.1440   | 0.6753      | 0.6513 | 0.1326 | 0.7359 | 0.2647   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.1440   | 0.6753      | 0.9769 | 0.1652 | 0.8424 | 0.7246   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_math500 | bertscore     | 500 | PTrue                      | 0.1440   | 0.6753      | 0.7569 | 0.2011 | 0.7860 | 0.4813   |
