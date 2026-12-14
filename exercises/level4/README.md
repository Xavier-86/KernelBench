# Level 4: Offline language models

Select a local exercise to see the exact inputs, parameter order and computation. Each reference uses two deterministic test cases with local weights. The upstream configurations are provided for context.

| Exercise | First input | Output | Reference |
| --- | --- | --- | --- |
| [4/1 EleutherAI-gpt-neo-2p7B bs32 seq256](1_EleutherAI-gpt-neo-2p7B_bs32_seq256/README.md) | [2, 24] | [2, 24, 64] | [CUDA](1_EleutherAI-gpt-neo-2p7B_bs32_seq256/reference.cu) |
| [4/2 facebook-opt-1p3b bs1 seq2047](2_facebook-opt-1p3b_bs1_seq2047/README.md) | [1, 64] | [1, 64, 64] | [CUDA](2_facebook-opt-1p3b_bs1_seq2047/reference.cu) |
| [4/3 EleutherAI-gpt-neo-2p7B bs1 seq2047](3_EleutherAI-gpt-neo-2p7B_bs1_seq2047/README.md) | [1, 64] | [1, 64, 64] | [CUDA](3_EleutherAI-gpt-neo-2p7B_bs1_seq2047/reference.cu) |
| [4/4 facebook-opt-1p3b bs32 seq256](4_facebook-opt-1p3b_bs32_seq256/README.md) | [2, 24] | [2, 24, 64] | [CUDA](4_facebook-opt-1p3b_bs32_seq256/reference.cu) |
| [4/5 google-bigbird-roberta-base bs1 seq4095](5_google-bigbird-roberta-base_bs1_seq4095/README.md) | [1, 64] | [1, 64, 64] | [CUDA](5_google-bigbird-roberta-base_bs1_seq4095/reference.cu) |
| [4/6 facebook-bart-large bs1 seq1023](6_facebook-bart-large_bs1_seq1023/README.md) | [1, 64] | [1, 64, 64] | [CUDA](6_facebook-bart-large_bs1_seq1023/reference.cu) |
| [4/7 gpt2 bs32 seq256](7_gpt2_bs32_seq256/README.md) | [2, 24] | [2, 24, 64] | [CUDA](7_gpt2_bs32_seq256/reference.cu) |
| [4/8 facebook-opt-1p3b bs512 seq32](8_facebook-opt-1p3b_bs512_seq32/README.md) | [8, 8] | [8, 8, 64] | [CUDA](8_facebook-opt-1p3b_bs512_seq32/reference.cu) |
| [4/9 google-bigbird-roberta-base bs32 seq256](9_google-bigbird-roberta-base_bs32_seq256/README.md) | [2, 24] | [2, 24, 64] | [CUDA](9_google-bigbird-roberta-base_bs32_seq256/reference.cu) |
| [4/10 google-bigbird-roberta-base bs1024 seq32](10_google-bigbird-roberta-base_bs1024_seq32/README.md) | [8, 8] | [8, 8, 64] | [CUDA](10_google-bigbird-roberta-base_bs1024_seq32/reference.cu) |
| [4/11 google-electra-small-discriminator bs1 seq511](11_google-electra-small-discriminator_bs1_seq511/README.md) | [1, 64] | [1, 64, 64] | [CUDA](11_google-electra-small-discriminator_bs1_seq511/reference.cu) |
| [4/12 google-electra-small-discriminator bs1024 seq32](12_google-electra-small-discriminator_bs1024_seq32/README.md) | [8, 8] | [8, 8, 64] | [CUDA](12_google-electra-small-discriminator_bs1024_seq32/reference.cu) |
| [4/13 google-reformer-enwik8 bs32 seq256](13_google-reformer-enwik8_bs32_seq256/README.md) | [2, 24] | [2, 24, 64] | [CUDA](13_google-reformer-enwik8_bs32_seq256/reference.cu) |
| [4/14 google-electra-small-discriminator bs32 seq256](14_google-electra-small-discriminator_bs32_seq256/README.md) | [2, 24] | [2, 24, 64] | [CUDA](14_google-electra-small-discriminator_bs32_seq256/reference.cu) |
| [4/15 google-reformer-enwik8 bs1024 seq32](15_google-reformer-enwik8_bs1024_seq32/README.md) | [8, 8] | [8, 8, 64] | [CUDA](15_google-reformer-enwik8_bs1024_seq32/reference.cu) |
| [4/16 gpt2 bs1 seq1023](16_gpt2_bs1_seq1023/README.md) | [1, 64] | [1, 64, 64] | [CUDA](16_gpt2_bs1_seq1023/reference.cu) |
| [4/17 facebook-bart-large bs1024 seq32](17_facebook-bart-large_bs1024_seq32/README.md) | [8, 8] | [8, 8, 64] | [CUDA](17_facebook-bart-large_bs1024_seq32/reference.cu) |
| [4/18 EleutherAI-gpt-neo-2p7B bs512 seq32](18_EleutherAI-gpt-neo-2p7B_bs512_seq32/README.md) | [8, 8] | [8, 8, 64] | [CUDA](18_EleutherAI-gpt-neo-2p7B_bs512_seq32/reference.cu) |
| [4/19 gpt2 bs1024 seq32](19_gpt2_bs1024_seq32/README.md) | [8, 8] | [8, 8, 64] | [CUDA](19_gpt2_bs1024_seq32/reference.cu) |
| [4/20 facebook-bart-large bs32 seq256](20_facebook-bart-large_bs32_seq256/README.md) | [2, 24] | [2, 24, 64] | [CUDA](20_facebook-bart-large_bs32_seq256/reference.cu) |

## Upstream configurations

| Exercise | Checkpoint | Batch | Sequence length |
| --- | --- | ---: | ---: |
| [4/1 EleutherAI-gpt-neo-2p7B bs32 seq256](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/1_EleutherAI-gpt-neo-2p7B_bs32_seq256.py) | `EleutherAI/gpt-neo-2.7B` | 32 | 256 |
| [4/2 facebook-opt-1p3b bs1 seq2047](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/2_facebook-opt-1p3b_bs1_seq2047.py) | `facebook/opt-1.3b` | 1 | 2047 |
| [4/3 EleutherAI-gpt-neo-2p7B bs1 seq2047](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/3_EleutherAI-gpt-neo-2p7B_bs1_seq2047.py) | `EleutherAI/gpt-neo-2.7B` | 1 | 2047 |
| [4/4 facebook-opt-1p3b bs32 seq256](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/4_facebook-opt-1p3b_bs32_seq256.py) | `facebook/opt-1.3b` | 32 | 256 |
| [4/5 google-bigbird-roberta-base bs1 seq4095](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/5_google-bigbird-roberta-base_bs1_seq4095.py) | `google/bigbird-roberta-base` | 1 | 4095 |
| [4/6 facebook-bart-large bs1 seq1023](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/6_facebook-bart-large_bs1_seq1023.py) | `facebook/bart-large` | 1 | 1023 |
| [4/7 gpt2 bs32 seq256](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/7_gpt2_bs32_seq256.py) | `gpt2` | 32 | 256 |
| [4/8 facebook-opt-1p3b bs512 seq32](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/8_facebook-opt-1p3b_bs512_seq32.py) | `facebook/opt-1.3b` | 512 | 32 |
| [4/9 google-bigbird-roberta-base bs32 seq256](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/9_google-bigbird-roberta-base_bs32_seq256.py) | `google/bigbird-roberta-base` | 32 | 256 |
| [4/10 google-bigbird-roberta-base bs1024 seq32](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/10_google-bigbird-roberta-base_bs1024_seq32.py) | `google/bigbird-roberta-base` | 1024 | 32 |
| [4/11 google-electra-small-discriminator bs1 seq511](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/11_google-electra-small-discriminator_bs1_seq511.py) | `google/electra-small-discriminator` | 1 | 511 |
| [4/12 google-electra-small-discriminator bs1024 seq32](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/12_google-electra-small-discriminator_bs1024_seq32.py) | `google/electra-small-discriminator` | 1024 | 32 |
| [4/13 google-reformer-enwik8 bs32 seq256](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/13_google-reformer-enwik8_bs32_seq256.py) | `google/reformer-enwik8` | 32 | 256 |
| [4/14 google-electra-small-discriminator bs32 seq256](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/14_google-electra-small-discriminator_bs32_seq256.py) | `google/electra-small-discriminator` | 32 | 256 |
| [4/15 google-reformer-enwik8 bs1024 seq32](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/15_google-reformer-enwik8_bs1024_seq32.py) | `google/reformer-enwik8` | 1024 | 32 |
| [4/16 gpt2 bs1 seq1023](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/16_gpt2_bs1_seq1023.py) | `gpt2` | 1 | 1023 |
| [4/17 facebook-bart-large bs1024 seq32](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/17_facebook-bart-large_bs1024_seq32.py) | `facebook/bart-large` | 1024 | 32 |
| [4/18 EleutherAI-gpt-neo-2p7B bs512 seq32](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/18_EleutherAI-gpt-neo-2p7B_bs512_seq32.py) | `EleutherAI/gpt-neo-2.7B` | 512 | 32 |
| [4/19 gpt2 bs1024 seq32](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/19_gpt2_bs1024_seq32.py) | `gpt2` | 1024 | 32 |
| [4/20 facebook-bart-large bs32 seq256](https://github.com/ScalingIntelligence/KernelBench/blob/main/KernelBench/level4/20_facebook-bart-large_bs32_seq256.py) | `facebook/bart-large` | 32 | 256 |
