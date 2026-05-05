| Model                           | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.2020   | 0.3431      | 0.4692 | 0.2712 | 0.2873 | -0.1542  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.2020   | 0.3431      | 0.6300 | 0.3436 | 0.4212 | 0.2192   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.2020   | 0.3431      | 0.6509 | 0.4148 | 0.4300 | 0.2438   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.2020   | 0.3431      | 0.5150 | 0.2429 | 0.3396 | -0.0085  |
