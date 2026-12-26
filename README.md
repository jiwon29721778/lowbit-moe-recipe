# Under 3 bits on one Mac: compressing a 35B MoE model

This repository describes how we compress **Qwen4-35B-A3B** (a 35B-parameter mixture-of-experts model with about 3B active parameters) to between **1.8 and 2.6 bits per weight** in the model body, and how we measure the results, including where our files lose. Files are built on one Mac Studio with 64 GB of memory, without retraining. Evaluation uses the Mac and a home GPU server.

There are two generations:
- **December 26, 2026: F2, L-2.0 and L-1.8.** Built directly from the original BF16 weights with a new encoder. No tensors, importance data or allocation map from public quantised files are used. Start with the next section.
- **December 18, 2026: X1E.** An allocation recipe that mixes our 1.75-bit format with standard ones. Its main result holds **with thinking off only** (see the correction below).

*Korean version: [README.ko.md](README.ko.md).*

**How to read the numbers**
- All numbers come from our own experiment logs (December 2026).
- Unless a table says otherwise, every comparison is **one run per configuration**, scored on the same questions.
- p-values are exact two-sided sign tests on the questions where the two models disagree. They are not repeated-trial statistics.

## Update, December 26, 2026: files built from the original weights

| Our file | Body bits | Closest public file (Unsloth) | Its body bits |
|---|---|---|---|
| **F2** | 2.52 | UD-IQ2_XXS | 2.57 |
| **L-2.0** | 2.04 | UD-IQ1_S | 2.08 |
| **L-1.8** | 1.82 | none measured at this size | — |

- **Body bits** exclude the embeddings and the multi-token-prediction layer (definition in the X1E section). Whole files are 23.19 GB for F2 vs 23.40 GB, and 21.11 GB for L-2.0 vs 21.27 GB. F2 is larger than X1E (17.6 GB) because its per-layer embedding, which is outside the body, is stored in a larger format.
- **The scores below come from expanded test builds** (about 48 GB for F2) that hold the same expert values in 8-bit containers. The real-size files exist and have the body bits shown. The real-size F2 file was re-scored on 80 development texts and matched on average (within ±0.001 nats). The real-size L-2.0 and L-1.8 files have passed value and size checks but have not been re-scored yet.

R below is our 5-bit Q5_K_M reference, not the BF16 original.

### Where they win and where they lose

Differences in average negative log-likelihood (NLL, in nats per token), ours minus the public file. **Lower is better for us.** Brackets are 95% paired bootstrap intervals over texts. They cover only the choice of texts within the same sources; resampling by source makes them 1.6–4× wider.

| Texts | F2 − UD-IQ2_XXS | L-2.0 − UD-IQ1_S |
|---|---|---|
| Sealed set written by R (40 texts, fixed in advance and scored once) | **−0.0159** [−0.0181, −0.0137] | **−0.0136** [−0.0166, −0.0104] |
| Written by other models (40 texts) | +0.0174 [+0.0131, +0.0218] | +0.0159 [+0.0120, +0.0200] |
| Written by people (40 texts) | **+0.0509** [+0.0418, +0.0619] | **+0.0830** [+0.0716, +0.0986] |

- **On text written by our reference model, ours are better. On text written by people or by other models, ours are worse**, and on human text in 39 of 40 cases. We had predicted a win on other-model text (78% likely) and about even odds on human text. Both went against us.
- **On human text, even the smaller UD-IQ1_S (2.08 bits) beats our F2 (2.52 bits):** +0.0162 vs +0.0374 relative to R.
- **A large part of the win is a confidence effect.** R's texts were sampled at temperature 0.6 but scored at temperature 1, which favours more confident files, and ours are more confident. After fitting one scale per file and text group (80 development texts written by R), the advantage shrinks by 44% for F2 (−0.0152 to −0.0085) and by 63% for L-2.0 (−0.0143 to −0.0053). It stays below zero. These differences may include up to about 0.0007 of device noise.
- **Confidence explains less of the loss:** 13% (F2) and 5% (L-2.0) on human text, 24% and 33% on other-model text.
- In science and math, L-2.0 is not distinguishable from UD-IQ1_S on the R-written sets.
- For the texts R did not write, the public files ran on a V100 and ours on two P40s. A check beforehand found the pair differences agreed with the Mac values to within 0.0002.
- The two sealed sets are different: one for F2, another for L-2.0.
- L-1.8 loses to the larger UD-IQ1_S on its sealed set (+0.0314). It beats a uniform IQ1_S file that we made with the public quantiser, but that is a weak opponent.

### GPQA Diamond, thinking on (198 questions × 2 seeds)

| File | Body bits | Correct (/396) | No final answer (token cap) |
|---|---|---|---|
| R (5-bit reference) | 5.72 | 315 (79.5%) | 49 |
| **F2** | 2.52 | 317 (80.1%) | 45 |
| UD-IQ2_XXS | 2.57 | 298 (75.3%) | 60 |
| **L-2.0** | 2.04 | 282 (71.2%) | 63 |
| UD-IQ1_S | 2.08 | 255 (64.4%) | 86 |

We registered this test as a **record, not a verdict**, so we do not claim a GPQA win over the public files. It is one benchmark, reused across many of our files. R ran on the Mac and the others on the GPU server, where L-2.0 and UD-IQ1_S used different GPUs. F2 scoring next to R does not show that it matches the 5-bit file: an earlier build of ours that also won on NLL scored 297. What the test does support is that F2 and L-2.0 showed no sign of breaking down more than the public file of similar size. We have not yet measured code or tool-use accuracy for F2, L-2.0 or L-1.8.

### Why F2 loses on human text

We replaced only the **non-expert** tensors of F2 with the public file's bytes and kept our experts. The gap closed: 98.5% of it on other-model text and 108.6% on human text. So for F2 we have no evidence that our expert encoder is the weak part. We have not run this test on L-2.0. The swapped file is slightly worse than F2 on R-written development text (+0.0037). It is a diagnostic, not a release candidate.

**We tried to fix this and failed.** We re-encoded those non-expert tensors from our copy of the original weights, with importance data from a broader text mix (F3, three variants). None was better than F2 on either group: +0.0024 to +0.0038 on other-model text and +0.0007 to +0.0021 on human text, where lower is better. By our pre-registered stop rule, no variant was chosen and the final test texts were not opened. We had predicted that 20–45% of the human-text gap would close. For one group of tensors, the public bytes helped a lot while our own encoding in the same format did not, so the difference is in the values and not in the format. We have not separated the two remaining explanations: the public importance data, or source weights that differ from our copy. F2 remains our main file.

### Method, in outline

- Expert weights use a new vector-quantisation format of ours, different from the 1.75-bit format in X1E. Its details are not published yet.
- Importance data comes from our own mixed calibration text. About 56% of it was written by R, which is one reason we also test on text R did not write. It covers the same genres as the R-written test texts.
- No gradient training is used.
- While choosing method settings we compared candidates that included public bytes. The final files contain none. We also wrote the size rule for the non-expert tensors after having seen the public file's allocation map.

### Inference engine

Our llama.cpp fork runs the new formats at their real size. On one V100, F2 reads a 512-token prompt at about 2,250–2,390 tokens/s and generates at about 75–76 tokens/s (llama-bench).

On one P40, with both files run in the same build, F2 is about as fast as the public file (three rounds, after one discarded warm-up round):

| One P40, tokens/s | F2 | UD-IQ2_XXS |
|---|---|---|
| Reading a 512-token prompt | 950 | 931–949 |
| Generating 128 tokens | 43.7–43.8 | 43.1–43.3 |

We have no reliable comparison on the V100 yet, because memory was short during the public file's runs there and the values were unstable.

| Backend | Status |
|---|---|
| CUDA on V100 | kernel tests pass, real model runs |
| CUDA on P40 | kernel tests pass, real model runs; F2 scores on 80 development texts match the test build (−0.0001 nats on average, within our ±0.001 limit) |
| Metal (M5 Max), Vulkan (on the V100) | kernel tests pass |
| x86 CPU (AVX2) | kernel tests passed before the latest merge |
| Newer NVIDIA generations and AMD RDNA | kernel paths checked only by emulation on the V100 or by compiling; **never run on a real card** |

## Correction to the X1E result

The 94-question lead over the public file, reported below, was measured **with thinking off**. With thinking on we could not reproduce it:

| Test, thinking on | X1E (2.57 bits) | UD-IQ2_XXS (2.57 bits) | Verdict |
|---|---|---|---|
| CRUXEval-O, 200 questions | 174 | 173 | not distinguishable (p = 1) |
| GPQA Diamond, 396 answers (both on the Mac) | 71.0% | 74.2% | not distinguishable (p = 0.14) |

On GPQA, X1E is also clearly below R (71.0% vs 79.5%, −8.6 points [−13.1, −4.0]). The public file's 74.2% here is a Mac run; the 75.3% in the table above is a separate run on the GPU server. The claim that X1E beats a public file of the same size therefore applies to short answers without thinking, not to general use.

## X1E: result at a glance (thinking off)

| Model | Body bits | Score (/1,479) | Compared with X1E |
|---|---|---|---|
| **X1E (ours)** | **2.569** | **1,108** | — |
| Public UD-IQ2_XXS (Unsloth), same body budget | 2.570 | 1,014 | X1E better: 216 vs 122 discordant, p = 3.6 × 10⁻⁷ |
| ISTA IQ2_S body† | 2.750 | 1,038 | X1E better: 211 vs 141, p = 0.00023 |
| Reference R = our Q5_K_M (5-bit, **not** the BF16 original) | 5.72 | 1,125 | Not distinguishable: 143 vs 160, p = 0.36 |

† ISTA's body tensors, byte for byte. Only the first file shard was available to us, so the per-layer embedding (outside the body) is ours (the same one X1E uses) and the metadata comes from the Unsloth file. This is not a pure public file, but the body bits are unaffected.

- At the same body size (X1E is 3.2 MB smaller), our file beats the public Unsloth file by 94 questions with thinking off. With thinking on, the two are not distinguishable (see the correction above).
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

## The X1E method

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
- **Paired comparisons only:** the same questions and the same settings. For X1E, judgements were made on one device only (exceptions are noted), because outputs differ slightly between devices (for example, 96% of questions identical between Mac and V100).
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

These are single runs with thinking off, and not every result pointed the same way. For thinking on, see weakness 5.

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

## Known weaknesses of X1E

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
   - **Our reading:** sampling settings stop the loops but do not make X1E solve what it fails. We then tested bit allocation instead.
5. **Moving bits back to the expert gate/up tensors (2.857 bits): better on long tasks, worse on short ones.**
   - This layout replaces our 1.75-bit format in gate/up with standard 2-bit-class formats, quantised by us with public importance data.
   - **Better, thinking on.** Aider Polyglot, 225 exercises: 56.0% vs 43.6% for X1E (47 vs 19 discordant, p = 0.0008). GPQA: 77.0% vs 71.0%, and not distinguishable from R (79.5%). The file tested here still had the public file's output head, so it was a diagnostic build. In both tests the two files ran on partly or fully different devices.
   - **Worse, short tasks.** A version of the same layout whose output head is also ours scored 160 vs 174 of 200 on CRUXEval-O with thinking on (p = 0.038), and 422 vs 475 of 656 on a short set with thinking off (p < 0.0001).
   - The extra bits also make this a larger file, so it is not a like-for-like comparison with X1E.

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

- **Mac Studio, 64 GB unified memory:** all quantisation and assembly, and most of the X1E evaluation.
- **A home GPU server (NVIDIA P40 × 2, V100 16 GB):** side experiments for X1E; much of the evaluation and the CUDA and Vulkan engine work for F2, L-2.0 and L-1.8.
- **An RTX 5070 PC (12 GB):** side experiments only.
- X1E (a 17.6 GB file including the per-layer embedding) loads on the 12 GB RTX 5070 with a 98,304-token context window. On 2026-12-17 we measured 11.8 GB of VRAM in use after loading. The 5.4 GB per-layer embedding stays in system RAM.

## Code availability and license

- This repository contains documentation only: results, method outlines and the X1E allocation recipe.
- The encoder, the format implementation and the llama.cpp kernels (CPU, Metal, CUDA, Vulkan) are kept in a private repository for now. Reviewers who need to check the code can ask for read access by opening an issue in this repository.
- We plan to release the code under the **GNU AGPL-3.0**. Anyone who runs a modified version as a network service would then have to publish their source.
- Until that release, no license is granted for the code. The text and figures in this repository are © 2026 the repository owner, all rights reserved; short quotations with a link back are welcome.
