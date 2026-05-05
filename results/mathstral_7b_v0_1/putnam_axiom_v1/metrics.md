| Model                       | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| --------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| mistralai/Mathstral-7B-v0.1 | putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.0843   | 0.2949      | 0.4954 | 0.2806 | 0.2496 | -0.1410  |
| mistralai/Mathstral-7B-v0.1 | putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.0843   | 0.2949      | 0.5140 | 0.4358 | 0.3135 | 0.0606   |
| mistralai/Mathstral-7B-v0.1 | putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.0843   | 0.2949      | 0.5438 | 0.4605 | 0.3256 | 0.0988   |
| mistralai/Mathstral-7B-v0.1 | putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.0843   | 0.2949      | 0.5277 | 0.2458 | 0.2951 | 0.0027   |
