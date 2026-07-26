# SpeechLLM-Context-Biasing

Monorepo combining two previously separate projects. Both retain their complete
original commit history.

## Layout (`main`)

- `speech-data-gen/` — multilingual data & audio generation pipeline
  (from `multilingual-data-gen`, tip of its `main`)
- `speech-model-evaluation/` — speech-LLM evaluation and contextual biasing
  (from `speech-model-evaluation`, tip of its `shallow-fusion` working branch)

## Branches

Every branch from both source repositories is preserved under a prefix:

- `data-gen/*` — branches of the data-generation repo
- `eval/*` — branches of the evaluation repo

`main` is a subtree merge of `data-gen/main` and `eval/shallow-fusion`; it has
both project histories as ancestors. Note `eval/main` is older (2026-03) than
`eval/shallow-fusion`, which holds the current work.
