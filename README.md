# rdna3-train-envelope

How much can a 24 GB RX 7900 XTX train? These are my measurements. Plain PyTorch on ROCm, nothing else.

Machine: 7900 XTX (gfx1100), Ryzen 9 7950X, 32 GB RAM, CachyOS, PyTorch 2.14.1+rocm7.2.

`bench/arch_probe.py` runs real training steps on random tokens (forward, backward, AdamW) and prints parameters, tokens per second and peak memory. It's bf16 with bf16 optimizer state, gradient checkpointing and a 49k vocab. Most rows are just 2 to 4 steps, so they're rough. The star is a 60 step run.

| model | total / active params | 4k tok/s | 8k tok/s | 16k tok/s | 32k tok/s | 32k peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| dense360 | 361.8M / 361.8M | 10,535 | 8,403 | n/a | n/a | n/a |
| moe700 | 703.7M / 261.3M | 11,748* | 9,570 | 6,972 | 4,526 | 12.20 |
| moe1100 | 1095.2M / 302.4M | 9,086 | 7,486 | 5,333 | 3,285 | 14.54 |

The MoE layer loops over the experts in Python, so a fused kernel would probably do better. And the 1.1B model doesn't fit at 32k with fp32 Adam, only with the bf16 state used here.

I reran four of these rows on 2026-12-13 (moe700 at 8k and 32k, moe700 local/global at 32k, moe1100 at 32k). They all came out within 4%, and peak memory matched. Raw output is in `results/`. I didn't redo the other rows.

## Long context

For 16k and up I tried FlexAttention with a 2048 window on 5 of every 6 layers, and normal attention on the 6th. It's compiled, so it runs as a fused Triton kernel. Forward and backward both work on gfx1100.

| context | moe700 full | moe700 local/global | speedup | moe1100 full | moe1100 local/global | speedup |
|---|---:|---:|---:|---:|---:|---:|
| 8k | 9,570 | 8,656 | 0.90x | 7,486 | 7,187 | 0.96x |
| 16k | 6,972 | 7,990 | 1.15x | 5,333 | 6,519 | 1.22x |
| 32k | 4,526 | 7,260 | 1.60x | 3,285 | 5,912 | 1.80x |

At 8k it's slower than normal attention. It starts to pay off somewhere between 8k and 16k. Peak memory at 32k is the same either way.

64k only fits with `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` (moe700, batch 1: 2,637 tok/s, 19.9 GiB), and not with fp32 Adam. The simple `create_block_mask` runs out of memory there. Building the mask by hand with `BlockMask.from_kv_blocks` should fix that, but I haven't tried it.

## Heat

I ran moe700 through `bench/safe.sh`, which caps RAM, sets a time limit, watches the temperature and checks the kernel log afterwards. At 2k context, batch 8, it did 13,224 tok/s and peaked at 84 C. At 4k, batch 4, it did 11,748 tok/s and peaked at 87 C. No `amdgpu` errors in either.

The 32k runs were hotter. moe700 hit 91 C and moe1100 hit 92 C. The cutoff in the script is 100 C, so there isn't much room.

## Running it

```
python -I bench/arch_probe.py --list
python -I bench/arch_probe.py --config moe700 --batch 4 --seq 4096 --checkpointing
```

With the safety limits (RAM cap, 10 minute timeout, stops above 100 C, checks the kernel log after):

```
bench/safe.sh bench/arch_probe.py --config moe1100 --batch 1 --seq 16384 --checkpointing
```

`safe.sh` reads the temperature from `/sys/class/drm/card1/...`, so change `card1` if your card has a different index. It also needs systemd, because it uses `systemd-run --user`.

This is a probe, not a training run. Speed on random tokens says nothing about model quality, and it's one card with a few steps per row.

Some of the code and this text was written with help from AI tools. The numbers come from my own machine.

MIT license.
