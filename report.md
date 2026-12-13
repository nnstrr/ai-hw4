---
title: Homework 4. Ukrainian School Math with Small LLMs
author: nnstrr
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Introduction

The goal was to get a small open model to solve Ukrainian grade 5 math word problems. Train has 1526 problems with answers, test has 3561, and there are 29 skills.

 Everything was run locally on RTX 3070, 8 GB with the models in 4-bit.

### Data visualization

There wasn't much to visualize here. Each problem is a short text with one number as the answer, the answers are already clean, and train and test have the same skill mix.

## Data prep

- **fixed validation split:** 20% of train, stratified by skill, seed 42, so 306 val and 1220 trn. Compared everything on this split. The noise on it is around 2 points
- **answer normalizer:** In train decimals only show up when the problem has decimals, so otherwise a non integer answer goes as a fraction, like 138 : 10 gives 69/5
- **cached outputs:** every run saves its raw responses to **outputs/**, so never had to rerun something that already finished

## Solution attempts

**Zero-shot chain of thought.** Model reasons and ends with "Відповідь: число". Gemma 80.4%, MamayLM 83.7%. Mostly arithmetic slips, plus rounding and LCM.

![Val accuracy per skill, zero-shot CoT](images/cot_per_skill.png)

**Few-shot.** 4 trn examples of the same skill as short "problem, answer" lines (full solutions made MamayLM skip reasoning). Gemma 88.6%, MamayLM 83.0%. Arithmetic slips still there.

**Tool use, first prompt.** Model writes Python. Gemma 91.8%, MamayLM 90.2%. Sometimes it still did digits by hand, read 11,36 as 11/36 or didn't save the answer.

**Tool use, second prompt.** Stricter rules: use the numbers directly, use gcd, lcm, quotient and remainder, round only when asked. Gemma 94.8%, MamayLM dropped to 88.9%. Still weak on rounding, mixed numbers and mass units.

**Voting.** Most common answer of the four prompts. Gemma 97.4%, MamayLM 96.4%. From here on only Gemma.

**LoRA fine-tuning, round 1.** Gemma trained on its own correct tool use solutions on trn (1055 examples, rank 16, 2 epochs). 97.4% alone, 98.4% in the vote. Problem: it learned to round with integer division, which only works by luck.

![Training loss, round 1](images/loss_r1.png)

**Round 2, synthetic problems.** Dropped the bad rounding solutions and added 520 generated problems with verified answers for the six weakest skills. 99.7% on val, 0.99063 on the public leaderboard. Voting now made it worse. Left: tonnes to centners.

**Round 3, remaining weak spots.** 420 more generated problems for tonnes and centners and a few skills with rare mistakes, one more epoch from the round 2 adapter. Since val was almost solved, added two extra checks ("hard" trn problems and fresh generated ones). Round 3 made **0 mistakes on val and both checks**.

## Final solution

The final model is **Gemma-3-4B-it with the round 3 LoRA adapter** and the second tool use prompt. The model writes Python, run it and normalize the answer. If the code crashes, the base Gemma vote answers instead (happened for 2 of 3561 test problems).

- val accuracy: **100%** (base Gemma zero-shot was 80.4%)
- public leaderboard: XX
- adapter and model card: https://huggingface.co/bitmask/gemma-3-4b-it-ua-math5-lora
- submission file: **submission_sft3_fallback.csv**

**How to run:** install **requirements.txt**, put **HF_TOKEN** in **.env** (Gemma is gated) and run all cells in **notebooks/hw4.ipynb**. On my laptop round 3 training takes around 30 minutes and test inference around 35 to 40.

## Conclusion

Tool use helped way more than fancier reasoning prompts, since most mistakes were just arithmetic. Fine-tuning on the model's own checked solutions closed most of the rest, and a bit of targeted synthetic data fixed the last weak skills. In the end val was too small to tell the best models apart, so  needed the extra checks.

![Skill share in train and test](images/skills_share.png)

![Training loss, round 3](images/loss_r3.png)
