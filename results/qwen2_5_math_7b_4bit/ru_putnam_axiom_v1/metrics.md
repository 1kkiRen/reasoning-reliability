| Model                         | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.1916   | 0.4161      | 0.6444 | 0.5319 | 0.5158 | 0.2938   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.1916   | 0.4161      | 0.6633 | 0.5392 | 0.5394 | 0.3627   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.1916   | 0.4161      | 0.6264 | 0.2054 | 0.4809 | 0.1920   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.1916   | 0.4161      | 0.5733 | 0.1608 | 0.4317 | 0.0485   |
