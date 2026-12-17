# Under 3 bits on one Mac: a per-tensor allocation recipe for a 35B MoE model

This repository describes how we compressed **Qwen4-35B-A3B** (a 35B-parameter mixture-of-experts model with about 3B active parameters) to **2.57 bits per weight** in the model body, and how we measured the result. Everything was done on one Mac Studio with 64 GB of memory. We used public tools plus one custom 1.75-bit vector-quantisation format.

*Korean version: [README.ko.md](README.ko.md).*

**How to read the numbers**
- All numbers come from our own experiment logs (December 2026).
- Every comparison is **one run per configuration**, scored on the same questions.
- p-values are exact two-sided sign tests on the questions where the two models disagree. They are not repeated-trial statistics.

## Result at a glance

| Model | Body bits | Score (/1,479) | Compared with X1E |
|---|---|---|---|
| **X1E (ours)** | **2.569** | **1,108** | — |
| Public UD-IQ2_XXS (Unsloth), same body budget | 2.570 | 1,014 | X1E better: 216 vs 122 discordant, p = 3.6 × 10⁻⁷ |
| ISTA IQ2_S body† | 2.750 | 1,038 | X1E better: 211 vs 141, p = 0.00023 |
| Reference R = our Q5_K_M (5-bit, **not** the BF16 original) | 5.72 | 1,125 | Not distinguishable: 143 vs 160, p = 0.36 |

† ISTA's body tensors, byte for byte. Only the first file shard was available to us, so the per-layer embedding (outside the body) is ours (the same one X1E uses) and the metadata comes from the Unsloth file. This is not a pure public file, but the body bits are unaffected.

- At the same body size (X1E is 3.2 MB smaller), our file beats the public Unsloth file by 94 questions.
- It also beats ISTA's IQ2_S body, which is 0.18 bits larger.
- Against our 5-bit reference, the total is not distinguishable. By domain, X1E is weaker in math and reasoning and stronger in tool calls (see the next table).
- The original BF16 model (113 GB) does not fit on our Mac, so we have no direct BF16 comparison.

### By domain

| Domain (questions) | X1E | Public UD-IQ2_XXS | R (5-bit) | X1E vs R |
|---|---|---|---|---|
| Code (400) | 307 | 182 | 318 | p = 0.28 |
| Math (213) | 184 | 191 | 199 | R better, p = 0.006 |
| Reasoning (546) | 386 | 391 | 408 | R better, p = 0.03 |
| Tool calls (320) | 231 | 250 | 200 | X1E better, p = 0.002 |

The per-domain p-values are uncorrected. Our verdicts use only the 1,479-question total. A later, larger BIG-Bench Hard measurement (2,673 questions) confirmed the reasoning gap against R (p = 0.0005).

- **Code.** Almost all of the gain over the public file comes from code (+125).
- **Tool calls against the public file (−19).** The deficit is not in function or argument content: on the 259 tool questions where neither file broke the call format, the two are not distinguishable (224 vs 221, p = 0.72).
  - The net loss comes from call-format failures (−13) and from answers that ended in prose without a call (−8).
  - We read this as answer style rather than quantisation damage. That is our interpretation, based on the grading files.
  - On the 280 questions that need a call, the first output is not a call in 159 X1E answers, 160 R answers and 19 answers from the public file.

## The method

### Pipeline at a glance

```mermaid
flowchart LR
  A["Higher-precision<br/>source weights (GGUF)"] --> B["Our VQ encoder<br/>learned codebook, 1.75-bit<br/>expert gate/up"]
  A --> C["Standard llama.cpp quantiser<br/>expert down 3–4 bits<br/>non-expert ~6 bits"]
  I["Importance matrices<br/>(public + our own)"] --> B
  I --> C
  B --> M["Per-tensor recipe<br/>(regular expressions)<br/>+ byte/bit checker"]
  C --> M
  P["Public UD-IQ1_S file<br/>output head, routers, norms<br/>(bytes copied)"] --> M
  M --> G["One GGUF file<br/>body 2.57 bits"]
  G --> K["llama.cpp fork<br/>CPU / Metal / CUDA kernels"]
  K --> E["Pre-registered paired tests<br/>vs 5-bit reference and public file"]
```

### 1. Measurement rules

- **Pre-register** each decision-making experiment in a commit before seeing its result: files, settings, decision thresholds and predictions. Diagnostics added afterwards are labelled post hoc and are never used as verdicts.
- **Check the log of finished experiments** before proposing a new one, and do not repeat a closed direction.
- **Paired comparisons only:** the same questions and the same settings. Judgements are made on one device only, because outputs differ slightly between devices (for example, 96% of questions identical between Mac and V100).
- **Never report a difference the run count cannot support.** When a test cannot separate two models we write "not distinguishable", not "equal".
- **Label the reference honestly.** Our reference is a 5-bit file, and we say so everywhere.

### 2. Test set (1,479 questions)

- **N1 (774) and N2 (705)**, run at temperature 0 with thinking off. They do not overlap each other or the dev split.
- They were not sealed. N1+N2 was reused to score many candidates in turn, and N2 was used to select an ancestor of X1E (P1G). A later fresh set (N3, 1,574 questions, no overlap) was used for confirmation.
- **Dev (748 questions)** is used, depending on the experiment, to choose between candidates, as an early stop gate, or only as a consistency check. It never enters the final 1,479-question judgement.

| Domain | Source | N1 + N2 |
|---|---|---|
| Code | CRUXEval-O (given a Python function and an input, give the returned value) | 400 |
| Math | MATH (level 4 in N1, level 3 in N2) | 213 |
| Reasoning | BIG-Bench Hard, 6 tasks (logical deduction with 5 and 7 objects, date understanding, geometric shapes, penguins in a table, reasoning about coloured objects) | 546 |
| Tool calls | BFCL v3 | 320 |

### 3. Formats

- Most tensors use standard public llama.cpp formats.
- The routed-expert gate and up tensors, which hold about 62% of the body weights, use our own **1.75-bit vector-quantisation format** with a learned codebook.
- We also use our own 2-bit vector format for the per-layer token embedding, which sits outside the body.
- We implemented these formats in a llama.cpp fork with CPU, Apple Metal and CUDA kernels.
- Format layouts are not published yet (see "Code availability and license").

### 4. Allocation recipe (X1E), in outline

| Tensors | Precision |
|---|---|
| Routed expert gate and up | our 1.75-bit vector format |
| Routed expert down | 3–4 bits (standard formats), more bits in later layers |
| Non-expert tensors (attention, state-space, shared experts) | about 6 bits (standard format) |
| Embeddings, output head, routers, norms | not counted in body bits, or left as in the public file |

- **Body bits** = (sum of tensor bytes, excluding the token embedding, the per-layer token embedding and the multi-token-prediction layer) × 8 ÷ 34,529,047,680 body parameters.
- The X1E body is 11,089,435,136 bytes, slightly smaller than the public UD-IQ2_XXS body.
- **How a candidate is built:** tensors are copied byte for byte from source files according to a per-tensor recipe. A checker confirms the tensor count, the byte total and the bit budget before any test runs.

### 5. What shaped the recipe

These are single runs, and not every result pointed the same way.

- **The 1.75-bit format matters.**
  - We built a copy of X1E with the 80 gate and up tensors in the public IQ1_M format instead of our format. All other tensors and the body byte budget were the same.
  - It scored **894 vs 1,108** (p = 9.8 × 10⁻²⁵). It also lost to the public file (894 vs 1,014).
- **Spare bits on the down projection, not on gate and up.**
  - Raising the later-layer downs by about one bit (X1, 2.66 bits) raised the score on all three splits: N1+N2 1,122 vs 1,103, and dev 544 vs 520 (p = 0.012). The N1+N2 difference alone is not distinguishable.
  - Spending about 0.5 bits on gate and up instead (about 2.97–2.99 bits) did not raise the total over the 2.48-bit baseline: N1+N2 1,089 and 1,095 vs 1,103. Points moved between domains instead, even though gate/up tensor error fell by up to about 5×.
  - Not uniform: setting all downs to 4 bits (X3) did not improve on dev (518 vs 520).
- **Non-expert tensors appear to set answer style.**
  - Swapping the file these tensors come from moved tool and code scores in opposite directions. In three of four swaps the shift was about 13–20 percentage points; for example, our 5-bit file with the public file's non-expert tensors scored tool +13.8 and code −13.0 points.
  - The total did not change detectably (p ≥ 0.13).
  - In our 5-bit reference, such a swap changed the file size by only +0.17 to +0.62 GB.
- **Same-byte redistribution has reached a plateau.** Two other same-byte layouts were tried. One was dropped on dev; the other (XD0, 1,121) was not distinguishable from X1E (107 vs 94, p = 0.4).
- **Near 3 bits.** A 2.846-bit variant (X3, 1,135) was not distinguishable from ISTA's 3.00-bit Q2_K_XL body (1,124; 144 vs 133, p = 0.55; same assembly caveat as †).

## Known weaknesses (open)

1. **Math and reasoning lag the 5-bit reference** (−15 and −22 questions). The losses are concentrated in MATH levels 3–4 and a few BIG-Bench Hard tasks (logical deduction, date understanding, penguins).
2. **Repetition loops in long thinking.**
   - **Setup:** 4 code-repair tasks (the Python standard-library modules calendar, configparser, ipaddress and statistics, each with 2 planted bugs) at 3 prompt lengths (about 10–23k, 64k and 130k tokens), which gives 12 cells. Each cell ran with 4 sampling seeds (temperature 0.6, top-p 0.95, top-k 20), for 48 pairs. Thinking was on, with a 32,768-token cap.
   - **Loops:** X1E looped in 16 runs, the 5-bit reference in 6 (p = 0.031).
     - We added seeds 3–4 after seeing the 24-pair interim result (8 vs 3, p = 0.18), so this p-value is somewhat optimistic.
     - The 48 pairs come from only 4 tasks and are not independent.
   - **Stricter detector:** a literal-repetition detector, defined after seeing the first results (a record only), gives 19 vs 1. On the one seed run after the rule was fixed, the count is 5 of 12 vs 1 of 12.
   - **Scores:** not distinguishable on this task (+0.038, p = 1.0). Both models usually ran out of thinking budget (37 vs 41 runs hit the cap).
3. **What we have learned about the loops** (diagnostic, 4 trajectories):
   - Once inside a loop, both models continue it with the same confidence (mean probability of the actual next token: 0.992 for both).
   - We restarted both models from 256 tokens before repetition first exceeds 50% (2,048-token continuations, 3 seeds each). Neither model entered a loop in any of the 4 trajectories, even though the original X1E run looped from that point in 2 of the 4.
   - Restarted from just before the loop itself, the 5-bit reference entered it about as often as X1E (4 of 12 vs 5 of 12 seeds).
   - Our estimate is that X1E drifts more often, over a long thought, into states from which the 5-bit reference also loops. This rests on 4 trajectories and a 2,048-token window.
4. **What we tested next (same 12 cells):**
   - **Watchdog + forced answer.** Thinking budget 32,768 tokens; when the watchdog sees literal repetition, or the budget runs out, the model is made to close its thinking and answer. Under this wrapper the gap shows up clearly: X1E 0.667 vs 5-bit reference 0.913 over 24 pairs (2 seeds), 1 cell better vs 9 worse, p = 0.021, mean difference −0.246 (paired bootstrap 95% [−0.399, −0.111]). The watchdog fired 11 times for X1E and 4 times for the reference. So a forced answer helps both models a lot (without it most runs simply ran out of budget), but it does not close the gap.
   - **Presence penalty 1.5 over the last 4,096 tokens.** In long thinking it cuts loops: on X1E the watchdog fired 1 time instead of 6 (one seed, 12 cells). But the score barely moved (0.694 vs 0.667), and on the short no-thinking set (code, tool use, reasoning; 1,266 questions, split across two GPU setups) it hurt: 899 vs 925, p = 0.013, mostly in tool calls (207 vs 224, p = 0.036). We do not use it.
   - **Dropped:** a DRY repetition sampler (multiplier 0.8, base 1.75, allowed length 2, last 4,096 tokens, default sequence breakers) scored 0 on all 5 cells we ran. Four hit the 32,768-token cap and three never closed their thinking. In at least one cell it appeared to damage code that had to be quoted. We ran no control on those cells.
   - **Our reading:** sampling settings stop the loops but do not make X1E solve what it fails. We are now testing bit allocation instead: whether moving some bits back to the expert gate/up tensors closes the gap while staying under 3 bits. Results are not in yet.

## Earlier result: 122B on one Mac

With an earlier version of the same 1.75-bit format, we compressed a 122B MoE model (Ornith-1.5-122B) from about 233 GB to **31.4 GB**, without retraining. It ran on one Mac at about 66–67 tokens/s.

| Test | Ours, 31.4 GB | Uniform IQ1_M (public format, quantised by us), 31.4 GB | Public 2-bit mix, 38.3 GB |
|---|---|---|---|
| Reasoning, 300 questions | **193** | 159 (p = 0.0002) | 179 (p = 0.12) |
| Tool calls, 160 questions | **124** | 101 (p = 0.0003) | 119 (p = 0.42) |

- It is better than a same-size IQ1_M file made with the public quantiser.
- It is not distinguishable from a public 2-bit mix that is 22% larger.
- Against a downloaded public IQ1_S file (30.0 GB) we compared only IFBench strict: 50.0% vs 40.3% (p = 0.0025).

## Hardware

- **Mac Studio, 64 GB unified memory:** all quantisation, assembly and most evaluation.
- **A home GPU server (NVIDIA P40 × 2, V100 16 GB) and an RTX 5070 PC (12 GB):** side experiments only, each judged within one device.
- X1E (a 17.6 GB file including the per-layer embedding) loads on the 12 GB RTX 5070 with a 98,304-token context window. On 2026-12-17 we measured 11.8 GB of VRAM in use after loading. The 5.4 GB per-layer embedding stays in system RAM.

## Code availability and license

- This repository contains documentation only: results, method and the allocation recipe.
- The encoder, the format implementation and the llama.cpp kernels (CPU, Metal, CUDA) are kept in a private repository for now. Reviewers who need to check the code can ask for read access by opening an issue in this repository.
- We plan to release the code under the **GNU AGPL-3.0**. Anyone who runs a modified version as a network service would then have to publish their source.
- Until that release, no license is granted for the code. The text and figures in this repository are © 2026 the repository owner, all rights reserved; short quotations with a link back are welcome.
