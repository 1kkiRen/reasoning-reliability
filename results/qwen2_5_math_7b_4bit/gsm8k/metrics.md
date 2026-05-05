| Model                         | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.9022   | 0.9027      | 0.6552 | 0.0849 | 0.9309 | 0.3033   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.9022   | 0.9027      | 0.7460 | 0.0877 | 0.9546 | 0.5605   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.9022   | 0.9027      | 0.7122 | 0.3372 | 0.9478 | 0.4860   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.9022   | 0.9027      | 0.6339 | 0.3296 | 0.9253 | 0.2422   |
