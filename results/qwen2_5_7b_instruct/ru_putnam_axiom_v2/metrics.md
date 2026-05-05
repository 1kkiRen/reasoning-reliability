| Model                    | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.1418   | 0.3608      | 0.5327 | 0.2456 | 0.3726 | 0.0363   |
| Qwen/Qwen2.5-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.1418   | 0.3608      | 0.5231 | 0.3584 | 0.3905 | 0.0906   |
| Qwen/Qwen2.5-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.1418   | 0.3608      | 0.4983 | 0.3962 | 0.3722 | 0.0349   |
| Qwen/Qwen2.5-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.1418   | 0.3608      | 0.5565 | 0.3038 | 0.3789 | 0.0554   |
