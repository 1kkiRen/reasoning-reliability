| Model                      | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.0580   | 0.1208      | 0.5672 | 0.4982 | 0.1291 | 0.0340   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.0580   | 0.1208      | 0.6885 | 0.6360 | 0.2010 | 0.3225   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.0580   | 0.1208      | 0.6587 | 0.6826 | 0.1886 | 0.2727   |
| Qwen/Qwen2.5-1.5B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.0580   | 0.1208      | 0.6405 | 0.5533 | 0.1829 | 0.2498   |
