| Model                      | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.2080   | 0.3518      | 0.5527 | 0.3087 | 0.3726 | 0.0592   |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.2080   | 0.3518      | 0.6890 | 0.3755 | 0.5124 | 0.4493   |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.2080   | 0.3518      | 0.6608 | 0.4516 | 0.4830 | 0.3673   |
| Qwen/Qwen2.5-1.5B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.2080   | 0.3518      | 0.4623 | 0.2566 | 0.3083 | -0.1201  |
