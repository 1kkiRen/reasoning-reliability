| Model                         | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.9067   | 0.9073      | 0.6455 | 0.0803 | 0.9309 | 0.2714   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.9067   | 0.9073      | 0.7665 | 0.0838 | 0.9595 | 0.5933   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.9067   | 0.9073      | 0.7637 | 0.3592 | 0.9530 | 0.5198   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.9067   | 0.9073      | 0.7310 | 0.3051 | 0.9486 | 0.4705   |
