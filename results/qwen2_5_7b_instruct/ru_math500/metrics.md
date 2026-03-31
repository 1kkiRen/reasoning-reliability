| Model                    | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | ru_math500 | bertscore     | 500 | Perplexity                 | 0.2760   | 0.7963      | 0.2157 | 0.3399 | 0.6657 | -0.8204  |
| Qwen/Qwen2.5-7B-Instruct | ru_math500 | bertscore     | 500 | MaximumSequenceProbability | 0.2760   | 0.7963      | 0.4645 | 0.1797 | 0.8083 | 0.0789   |
| Qwen/Qwen2.5-7B-Instruct | ru_math500 | bertscore     | 500 | AttentionScore (layer=0)   | 0.2760   | 0.7963      | 0.8195 | 0.1333 | 0.8434 | 0.3003   |
| Qwen/Qwen2.5-7B-Instruct | ru_math500 | bertscore     | 500 | PTrue                      | 0.2760   | 0.7963      | 0.6082 | 0.3584 | 0.8261 | 0.1913   |
