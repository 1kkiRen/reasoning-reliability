| Model                         | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.6740   | 0.8038      | 0.6436 | 0.1678 | 0.8676 | 0.3678   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.6740   | 0.8038      | 0.7176 | 0.1727 | 0.8964 | 0.5330   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.6740   | 0.8038      | 0.7101 | 0.0594 | 0.8842 | 0.4629   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.6740   | 0.8038      | 0.6085 | 0.2150 | 0.8286 | 0.1435   |
