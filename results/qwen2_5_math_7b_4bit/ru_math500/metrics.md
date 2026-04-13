| Model                         | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.6680   | 0.7824      | 0.6782 | 0.1889 | 0.8569 | 0.3932   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.6680   | 0.7824      | 0.7166 | 0.1935 | 0.8760 | 0.4930   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.6680   | 0.7824      | 0.6860 | 0.0679 | 0.8551 | 0.3838   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.6680   | 0.7824      | 0.6593 | 0.1825 | 0.8505 | 0.3594   |
