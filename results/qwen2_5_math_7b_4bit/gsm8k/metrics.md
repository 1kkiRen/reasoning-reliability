| Model                         | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.9014   | 0.9016      | 0.6491 | 0.0862 | 0.9309 | 0.3127   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.9014   | 0.9016      | 0.7411 | 0.0893 | 0.9528 | 0.5476   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.9014   | 0.9016      | 0.7045 | 0.3486 | 0.9458 | 0.4726   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.9014   | 0.9016      | 0.6124 | 0.3267 | 0.9212 | 0.2085   |
