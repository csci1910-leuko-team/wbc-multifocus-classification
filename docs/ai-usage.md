# AI usage disclosure

Project: Selective White Blood Cell Classification Using Multi-Focus Microscopy Images

## Original team plan

The following statement is preserved verbatim from Section 11 of [docs/proposal.md](proposal.md):

- **Planned AI use** — Use ChatGPT and Codex for code, diagrams and proposal drafting. Record the tool, purpose, files and team verification in docs/ai-usage.md.

This is a planning statement, not confirmation of individual tool use.

## Rejuyan Hossain Shawon (@Rejuyan-Hossain-Shawon)

- **Tool:** ChatGPT.
- **Purpose:** Technical guidance, coding assistance, debugging, and documentation.
- **Retained and modified:** Selected suggestions were adapted to the project's experimental requirements.
- **Individual contribution:** Conducted model training, experimental evaluation, focal-plane ablation, multi-seed analysis, and external dataset validation.
- **Verification:** Reviewed model outputs, compared experimental results, and checked the reported performance metrics.

Relevant files: [experiment notebooks](../notebooks/), [experiment log](../experiments/README.md), and [result records](../experiments/results.csv).

AI-generated code attribution should be checked before submission, as required by the assignment.

## Mohammed Zaid (@MometasoneFuroate)

OpenAI ChatGPT and Codex assisted Mohammed Zaid with this project. The table records the known uses for his work and the shared repository.

| Tool | Used for | What the team chose, changed or checked |
|---|---|---|
| ChatGPT | Discussing selective classification, focal-plane comparisons, candidate backbones and interpretability methods. | The team used the shared slide split, chose confidence thresholding and risk–coverage analysis, and selected SHAP, Grad-CAM with occlusion, and frozen-feature linear probes for different questions. |
| Codex | Drafting and revising Colab notebook code for gradient boosting, the scratch CNNs, the R(2+1)D-18 pipeline and linear probes. Also assisted with checkpoint recovery, multi-seed training wrappers and local reproducibility checks. | Team members executed the training and analysis notebooks in Colab, supplied the resulting artifacts and decided which runs to include. The original Larger CNN runs remain available with their outputs. |
| Codex | Regenerating plots from saved experimental artifacts, preparing draft slides and assisting with text for the proposal and repository documentation. | The team chose which plots and models to present and edited the proposal. Error bars use the sample standard deviation across the available, comparable seeds. The saved experiment outputs supply the values shown in the plots. |
| Codex | Drafting the notebook index, the interpretability plan and this log, and adapting the Larger CNN notebooks for the final Park test protocol and plotting the saved results. | The final runs preserve the architecture and fixed split. They use the full validation set for model selection and report final metrics on held-out test cells. The assisted additions are identified in the notebook code and described in this log. |

Codex also assisted with the final report draft, the held-out gradient boosting rerun notebook and the submission audit. The authors selected the experiments and supplied the archived outputs. The audit exported figures from executed notebooks and checked the main table against recorded metrics.

### Code and artifact references

- [Gradient boosting and SHAP](../notebooks/1-mz-gradient-boosting.ipynb)
- [Larger CNN v1 final-test notebook](../notebooks/2-mz-larger-cnn-single-focus.ipynb) and [Larger CNN v2 final-test notebook](../notebooks/2.1-mz-larger-cnn-multi-focus.ipynb)
- [R(2+1)D-18 training](../notebooks/3-sr-mz-r2plus1d18-multi-focus.ipynb), [linear probes](../notebooks/3.1-mz-r2plus1d18-linear-probes.ipynb) and [optional spatial interpretability](../notebooks/3.2-mz-r2plus1d18-validation-interpretability.ipynb)
- [DINOv2 continuation](../notebooks/4.5-rhs-dinov2-multi-pretrained-v2-seeds43-44.ipynb) and [ResNet-34 continuation](../notebooks/5.2-rhs-resnet34-multi-focus-seeds43-44.ipynb) wrap existing teammate architectures and training protocols.

## Syed Rahman

Individual use and modifications are to be documented by the contributor. The original team plan does not establish individual tool use.
