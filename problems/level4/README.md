# Level 4 — Offline language models

Implement the forward pass for each independent instance in CUDA. Each row shows the primary input and the required output. The individual problem statements list all additional tensors in argument order, including weights and biases.

| Problem | Primary input | Output |
| --- | --- | --- |
| 4/1 EleutherAI-gpt-neo-2p7B | `token_ids` int64 `[2, 24]` | float32 `[2, 24, 64]` |
| 4/2 facebook-opt-1p3b | `token_ids` int64 `[1, 64]` | float32 `[1, 64, 64]` |
| 4/3 EleutherAI-gpt-neo-2p7B | `token_ids` int64 `[1, 64]` | float32 `[1, 64, 64]` |
| 4/4 facebook-opt-1p3b | `token_ids` int64 `[2, 24]` | float32 `[2, 24, 64]` |
| 4/5 google-bigbird-roberta-base | `token_ids` int64 `[1, 64]` | float32 `[1, 64, 64]` |
| 4/6 facebook-bart-large | `token_ids` int64 `[1, 64]` | float32 `[1, 64, 64]` |
| 4/7 gpt2 | `token_ids` int64 `[2, 24]` | float32 `[2, 24, 64]` |
| 4/8 facebook-opt-1p3b | `token_ids` int64 `[8, 8]` | float32 `[8, 8, 64]` |
| 4/9 google-bigbird-roberta-base | `token_ids` int64 `[2, 24]` | float32 `[2, 24, 64]` |
| 4/10 google-bigbird-roberta-base | `token_ids` int64 `[8, 8]` | float32 `[8, 8, 64]` |
| 4/11 google-electra-small-discriminator | `token_ids` int64 `[1, 64]` | float32 `[1, 64, 64]` |
| 4/12 google-electra-small-discriminator | `token_ids` int64 `[8, 8]` | float32 `[8, 8, 64]` |
| 4/13 google-reformer-enwik8 | `token_ids` int64 `[2, 24]` | float32 `[2, 24, 64]` |
| 4/14 google-electra-small-discriminator | `token_ids` int64 `[2, 24]` | float32 `[2, 24, 64]` |
| 4/15 google-reformer-enwik8 | `token_ids` int64 `[8, 8]` | float32 `[8, 8, 64]` |
| 4/16 gpt2 | `token_ids` int64 `[1, 64]` | float32 `[1, 64, 64]` |
| 4/17 facebook-bart-large | `token_ids` int64 `[8, 8]` | float32 `[8, 8, 64]` |
| 4/18 EleutherAI-gpt-neo-2p7B | `token_ids` int64 `[8, 8]` | float32 `[8, 8, 64]` |
| 4/19 gpt2 | `token_ids` int64 `[8, 8]` | float32 `[8, 8, 64]` |
| 4/20 facebook-bart-large | `token_ids` int64 `[2, 24]` | float32 `[2, 24, 64]` |
