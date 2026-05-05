| Model                      | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.2873   | 0.2926      | 0.5863 | 0.3512 | 0.3528 | 0.1683   |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.2873   | 0.2926      | 0.6551 | 0.4210 | 0.3834 | 0.2534   |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.2873   | 0.2926      | 0.6359 | 0.2917 | 0.3797 | 0.2433   |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.2873   | 0.2926      | 0.6280 | 0.3640 | 0.3454 | 0.1478   |
