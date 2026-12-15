# AI usage disclosure

Project: Selective White Blood Cell Classification Using Multi-Focus Microscopy Images

## Original team plan

The following statement is preserved verbatim from Section 11 of [docs/proposal.md](proposal.md):

- **Planned AI use** — Use ChatGPT and Codex for code, diagrams and proposal drafting. Record the tool, purpose, files and team verification in docs/ai-usage.md.

This is a planning statement, not confirmation of individual tool use.

## Rejuyan Hossain Shawon (@Rejuyan-Hossain-Shawon)

Primary role: experimentation. Tool used: ChatGPT.

| Purpose | Relevant files | Assistance retained | Adaptation and verification |
| --- | --- | --- | --- |
| Model implementation and debugging | [DINOv2 and ResNet-34 notebooks](../notebooks/) (07–13) | Assistance with notebook code, training and evaluation workflows, and debugging | Experiments use the team's fixed split, 18-class task and single- or multi-focus input settings. Executed notebook outputs are the evidence for reported results. |
| Focal-plane ablation | [14-rhs-dinov2-ablation-study.ipynb](../notebooks/14-rhs-dinov2-ablation-study.ipynb) | Assistance with experimental code and interpretation | The evaluation uses the trained multi-focus checkpoint and inference-time subsets; selection on validation is distinguished from test evaluation. Reduced image count is not claimed as measured runtime improvement. |
| External evaluation | [15-rhs-dinov2-external-validation-6class-8class.ipynb](../notebooks/15-rhs-dinov2-external-validation-6class-8class.ipynb) | Assistance with evaluation design, class mapping and interpretation | Strict six-class and extended eight-class protocols are reported separately; the original 18-output model is evaluated without retraining. |
| Multi-seed analysis | [Experiment log](../experiments/README.md) and [result records](../experiments/results.csv) | Assistance organizing seed results and summary statistics | Seeds 42, 43 and 44 are distinguished, including their unequal epoch budgets. Original numerical evidence is retained separately from consolidated summaries. |
| Repository documentation | [experiments/README.md](../experiments/README.md), [models/README.md](../models/README.md), [interpretability_plan.md](interpretability_plan.md), configurations and figure index | Assistance drafting documentation, organizing artifacts and preparing GitHub upload instructions | Existing teammate contributions are retained; notebook-based experiments are distinguished from the shared pipeline. Documentation does not establish fresh runtime reproduction. |

ChatGPT assistance does not constitute experimental evidence. Reported numerical results must be traceable to executed notebooks or original result files. No additional training or evaluation is claimed as part of the documentation work.

### Verification and remaining disclosure checks

- Review this disclosure before committing and correct any inaccurate description of assistance retained or modifications made.
- Identify AI-drafted code at the relevant code locations using comments or docstrings, as required by the assignment. Complete cell-level attribution has not been verified.
- Be prepared to explain model design, preprocessing, split handling, evaluation protocols and reported metrics independently.
- Summarize the confirmed disclosure in the final report's AI-use statement.

## Other team members

Mohammed Zaid and Syed Rahman: individual actual AI usage, retained outputs and modifications are to be documented by the respective authors. The original team plan above is preserved; no individual tool usage is inferred from it.
