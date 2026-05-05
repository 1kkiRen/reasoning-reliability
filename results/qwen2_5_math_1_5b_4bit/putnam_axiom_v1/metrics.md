| Model                           | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.1130   | 0.2952      | 0.4051 | 0.3277 | 0.2080 | -0.2599  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.1130   | 0.2952      | 0.5626 | 0.4891 | 0.3377 | 0.1308   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.1130   | 0.2952      | 0.6370 | 0.4322 | 0.3732 | 0.2375   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.1130   | 0.2952      | 0.5520 | 0.3186 | 0.3299 | 0.1073   |
