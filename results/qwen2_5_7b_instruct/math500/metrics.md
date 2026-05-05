| Model                    | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.3580   | 0.5099      | 0.5292 | 0.2600 | 0.4693 | -0.1189  |
| Qwen/Qwen2.5-7B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.3580   | 0.5099      | 0.6673 | 0.1726 | 0.6367 | 0.3769   |
| Qwen/Qwen2.5-7B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.3580   | 0.5099      | 0.6883 | 0.2557 | 0.6478 | 0.4099   |
| Qwen/Qwen2.5-7B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.3580   | 0.5099      | 0.4459 | 0.2092 | 0.4674 | -0.1246  |
