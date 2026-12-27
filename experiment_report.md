
# CampusMind AI - Retrieval Experiment

## Objective
Evaluate whether retrieving five document passages instead of three improves answer quality.

## Baseline Configuration
- Retrieval: Top 3 passages
- Model: Qwen2.5-0.5B-Instruct
- Dataset: 25 questions

## Improved Configuration
- Retrieval: Top 5 passages
- Model: Qwen2.5-0.5B-Instruct
- Dataset: Same 25 questions

## Comparison

| Metric | Top 3 | Top 5 |
|---|---|---|
| Accuracy | To calculate | To calculate |
| Average response time | To calculate | To calculate |
| Average memory usage | To calculate | To calculate |
| Hallucination rate | To calculate | To calculate |

## Expected Trade-off

Retrieving more passages may improve context coverage but can increase prompt length, memory requirements and inference time.

## Conclusion

The final conclusion will be based on the measured results from both configurations.
