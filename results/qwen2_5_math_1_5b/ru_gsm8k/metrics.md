| Model                           | Dataset  | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | -------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | Perplexity                 | 0.0842   | 0.0861      | 0.4548 | 0.6843 | 0.0698 | -0.0768  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | MaximumSequenceProbability | 0.0842   | 0.0861      | 0.6713 | 0.5824 | 0.1220 | 0.1706   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | AttentionScore (layer=0)   | 0.0842   | 0.0861      | 0.7751 | 0.4275 | 0.1508 | 0.3071   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | ru_gsm8k | f1            | 1319 | PTrue(final_answer)        | 0.0842   | 0.0861      | 0.6481 | 0.5682 | 0.1150 | 0.1374   |
