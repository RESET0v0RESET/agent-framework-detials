# Agent framework study materials

This repository accompanies **From Design Choices to Engineering Risks: A Large-Scale Empirical Study of Best Practices and Code Smells in Developer-Facing Open-Source Agent Frameworks**. It lists the downstream repositories and the sources used to assess how each framework supports agent development practices.

## Files

| File | Contents |
| --- | --- |
| [data/downstream_repository_names.csv](data/downstream_repository_names.csv) | One row per framework–repository pair. The `framework` column identifies the framework and `repository` gives the GitHub name in `owner/repository` format. |
| [data/repository_counts.csv](data/repository_counts.csv) | Number of repositories associated with each framework. |
| [Framework reference links (CSV)](scoring/rq2_support_score_matrix_conservative_v1.csv) | Reference links for the ten frameworks. Each row pairs a framework name with one URL. |
| [sources/references.md](sources/references.md) | Framework documentation, API references, and guidance on agent development, tool use, and security. |

## Downstream repositories

The counts below match the **Repos Found** column in Table 3. A repository that uses two frameworks appears once under each, so the total counts framework–repository pairs.

| Framework | Repositories |
| --- | ---: |
| LangChain | 29,387 |
| LangGraph | 16,517 |
| CrewAI | 8,687 |
| LlamaIndex | 8,301 |
| AutoGen | 4,208 |
| Haystack | 3,687 |
| Semantic Kernel | 1,428 |
| CAMEL | 353 |
| AutoGPT | 228 |
| MetaGPT | 218 |
| **Total pairs** | **73,014** |
