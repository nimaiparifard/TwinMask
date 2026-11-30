# TwinMask Paper Draft

## Proposed Titles

1. **Matching Training and Evaluation in Graph–Text Denoising** (recommended)
2. What Drives Link Prediction in Joint Graph–Text Denoising?
3. Evaluating Cross-Modal Transfer in Masked Text and Edge Reconstruction
4. When Joint Denoising Helps Edges and Hurts Text on Text-Attributed Graphs
5. Training–Evaluation Alignment in Masked Edge Prediction

## Abstract

Jointly reconstructing text and graph structure offers a way to exploit the relationship between what nodes say and how they connect. Measuring cross-modal transfer, however, requires accounting for how edge targets are sampled and corrupted during training. We use TwinMask, a masked denoising model for text-attributed graphs, to study these choices on Cora, CiteSeer, and PubMed. In development experiments, replacing a broad set of masked pairs with balanced anchor pairs and aligning the corruption protocol with link evaluation increases edge-only AUROC by 35.6–44.9 percentage points across the three datasets. Class balancing alone produces smaller average gains, while changing the corruption clock within anchor training yields mixed effects across datasets. Under the aligned anchor protocol, joint training lowers edge binary cross-entropy relative to edge-only training in all 18 paired development comparisons. It also increases token cross-entropy relative to text-only training in all 18 comparisons. These results identify a trade-off between edge and text reconstruction under the tested protocol and show that the choice of edge-training baseline can substantially affect how joint denoising is interpreted. Confirmation of these development results on locked splits and under hard-negative evaluation remains open.

## 1. Introduction

Text-attributed graphs represent entities through both their text and their connections. In a citation graph, for example, paper content can provide evidence about a missing citation, while neighboring papers can provide context for reconstructing missing text. Joint masked denoising provides a way to study both directions within one model. It also raises an empirical question. When a joint model improves edge prediction, how much of the result depends on the way the edge-only comparator was trained?

Masked edge reconstruction admits several choices about which node pairs become targets, how positive and negative pairs are weighted, and how much graph context remains visible during corruption. A training objective over a broad set of masked pairs encounters many non-edges. Link evaluation can use a much more selective set of labeled candidate pairs and a different masking procedure. Changing these choices can change the difficulty of the training objective and the behavior measured at evaluation. A comparison between joint and single-modality training is therefore easier to interpret when edge target selection and corruption are explicit and shared across the relevant arms.

We use TwinMask as a testbed for these comparisons. TwinMask reconstructs masked tokens and masked edge labels on text-attributed graphs. On Cora, CiteSeer, and PubMed, we compare edge-only training over all masked pairs, class-balanced training over those pairs, and training on balanced anchor pairs with evaluation-aligned corruption. We also vary the corruption clock within anchor training to examine its contribution separately. We then compare joint training with edge-only and text-only variants to measure the effect of joint training in each output modality. The development comparisons use two graph splits per dataset and three model seeds per split.

The largest observed differences come from the edge-training protocol. Moving from all-pair training to aligned anchor training improves development AUROC on all three datasets and in every paired comparison. Because this intervention changes both target selection and corruption, the full gain belongs to the combined protocol. The isolated clock comparison varies by dataset. Under aligned anchor training, the joint model consistently lowers edge binary cross-entropy relative to the edge-only variant and consistently raises token cross-entropy relative to the text-only variant. Evaluating both losses exposes a trade-off that an edge-only evaluation would miss.

This study contributes a controlled comparison of edge-training protocols and a paired analysis of how joint training affects each reconstruction task. The current results establish a development pattern on three citation graphs. Locked-split evaluation with shared candidate pairs, including hard negatives, is the next test of whether that pattern generalizes.

## 2. Development experiment on fusion and shared training

We run a two-factor experiment on the lightweight V6 backbone. The factors are direct cross-modal
fusion and training with both reconstruction objectives. For each target task, the four conditions
are independent training (A), single-task training with conditioning (B), joint training through
a shared adapter with direct fusion disabled (C), and joint training with fusion (D).
The two single-task conditions are fitted separately for each target task.

Every arm uses the same backbone and a zero-initialized residual adapter whose weights are tied
across the text and structure streams. In condition C both losses can update that adapter.
Within each dataset, split, and seed, arms use the same initialization, training masks, target
sampling, validation queries, and update budget. The primary readouts are token cross-entropy
and edge binary cross-entropy at the final update, with one-shot inference. The four reported
contrasts are conditioning gain (A − B), shared-training gain (A − C), total gain (A − D),
and interaction gain (B + C − A − D). Positive values favor the treatment on the corresponding
loss. Partition 3003 reshuffles only the observed, fitting, and development pools established
by split 3001. The reserved positives, negatives, and nodes remain fixed in the accepted panel.
Split-level means are descriptive because the two partitions reuse each graph and development pool.

An exploratory implementation built partition 3003 from the full eligible graph. That partition
placed 363 of 404 Cora, 287 of 319 CiteSeer, and 3,034 of 3,399 PubMed reserved positives into
observed, fit, or validation pools. We exclude that partition's results and rerun the affected
comparisons. The replacement partition has zero overlap with the reserved positive, negative,
and node targets. The original reserve's prior exposure is another reason to freeze a fresh
holdout for prospective confirmation.

The factorial comparison uses a shared configuration, 16-token inputs, a restricted vocabulary,
and 300 updates. Separately tuned V6 families provide a complementary comparison. In those earlier
runs, TwinMask's edge BCE exceeded the structure-only model's on Cora, CiteSeer, and PubMed.
The comparison against independently tuned families and the matched factorial address different
questions. Confirmation requires strong single-task comparators within the same evaluation
protocol and further checks across training budgets and text lengths.

In the earlier Phase 1 audit, the labels `text_only` and `edge_only` refer to which targets
are supervised. Both arms still receive graph and text inputs through the Phase 1 architecture.
Their contrast with joint training combines changes in supervision, sampling, and corruption.
The V6 factorial adds a direct fusion intervention to separate those effects.

### Development results

Each dataset has six paired comparisons from two partitions and three training seeds.
The table reports mean gain relative to independent training and the number of pairs with
positive gain. The full panel is recorded in [the paired results](results/scientific_audit/transfer_summary.json).

| Dataset | Text CE gain, full joint | Edge BCE gain, full joint | Text CE gain, conditioning only | Text CE gain, shared training only |
| --- | ---: | ---: | ---: | ---: |
| Cora | −0.03166 (0/6) | +0.03476 (6/6) | −0.02741 (0/6) | +0.00229 (5/6) |
| CiteSeer | −0.04130 (0/6) | +0.02950 (4/6) | −0.03106 (0/6) | +0.00210 (5/6) |
| PubMed | −0.01919 (1/6) | +0.00058 (3/6) | −0.02082 (0/6) | +0.00567 (6/6) |

Adding structure-to-text conditioning during single-task training raised token CE in all
18 pairs. Joint training with fusion disabled lowered token CE in 16 pairs, with small mean
gains across the datasets. This implicates the direct conditioning path in the observed text
degradation under this architecture and training budget. Edge gains varied by dataset.
Cora gained 1.33 AUROC percentage points on average. CiteSeer gained 0.15 points and PubMed
0.05 points. For edge-only training, adding text conditioning raised BCE in every Cora and
CiteSeer pair. Joint optimization and conditioning therefore interact in this configuration.
The next confirmatory comparison should independently tune the stronger baselines on the same
development protocol, freeze the training budget and configuration, and evaluate on fresh
holdout targets with hard negatives.

### Checkpoint sensitivity of edge reconstruction

Between updates 100 and 300, conditional edge training BCE fell from 0.6043 to 0.5280
on Cora and from 0.5623 to 0.4469 on CiteSeer. Development BCE rose from 0.6155 to
1.1800 and from 0.5955 to 1.3777, respectively. Development AUROC also fell. Disabling
the text-to-edge message at inference on the same 300-update checkpoints reduced
BCE to 0.6523 and 0.6703. PubMed's development BCE fell over this interval, and
switching fusion off at update 300 changed BCE by only 0.0004 on average.

Selecting the lowest BCE for each run from updates 32, 64, 100, and 300 changed the
full-joint gain over the independent edge arm to −0.00135, −0.00122, and +0.00057
on Cora, CiteSeer, and PubMed. These values use the same development cases for
selection and scoring. The joint text objective may limit overfitting in the edge
path. The current experiment leaves the mechanism and the dataset difference open.

### Controlled reduction of edge supervision on PubMed

To isolate the effect of unique supervised pairs within a single graph, we restricted edge
loss targets to balanced, nested fit pools of 638, 808, 1,500, and 3,000 pairs. The full
pool contained 6,798 pairs. Graph context, corruption, validation targets, initialization,
and per-update positive and negative query counts were matched. Each run used 300 updates
and 115,200 edge target draws. When a class had too few masked targets in the restricted
pool, the remaining draws sampled that class with replacement.

On split 3001 and model seed 0, conditional edge BCE at update 300 was 0.7755, 0.7356,
0.4707, 0.3299, and 0.3349 as the pool grew. Validation BCE rose between updates 100
and 300 at the three smallest budgets. At the 638-pair budget, the independent edge
model also degraded, from 0.3680 to 0.4407, while the conditional model degraded from
0.3661 to 0.7755. Removing the conditional model's text message at the final checkpoint
lowered BCE to 0.3950. This intervention reproduces the late text-to-edge failure within
PubMed under reduced supervision. Generalization across development pools and the role
of text encoder memorization remain open.

Across three model seeds with the same 638-pair pool, conditional BCE increased in
all three runs, with a mean change from 0.3650 to 0.8685. In the matched full-pool
runs it fell from 0.3502 to 0.3355. Disabling fusion at update 300 lowered mean BCE
to 0.4180 in the restricted runs.

### Exposure and supervision-pool controls

Extending the paired edge-only comparison through 600 updates made late degradation visible
at every supervision budget. At 3,000 pairs, conditional validation BCE rose from 0.3285
at update 300 to 0.4894 at update 600 without any within-update repeated draws.
Three separately sampled 638-pair pools produced final conditional BCE between 1.4730
and 2.5084 on the same split and model seed.

At update 600, reducing the 638-pair pool to 36 queries per update gave 33.86 mean draws
per pair and validation BCE of 0.5429. The full pool with 384 queries per update gave
33.89 mean draws per pair and BCE of 0.3654. Both runs had zero within-update repeats.
These results show that mean exposure and within-update repeats alone do not account
for the observed gap. The exposure-matched comparison changes query batch size, and mean
draws per pair do not capture the distribution of exposures. All comparisons use one
development split and one model seed. At a fixed query batch of 36, final BCE was
0.5429 for 638 pairs and 0.3430 for the full pool.

Stopping gradients from the edge objective through the text message reduced final
conditional BCE from 2.5084 to 0.9602 at 638 pairs and from 0.3654 to 0.3295 with
the full pool, using 384 queries per update. The forward pass still used the message,
and the shared adapter continued receiving gradients through the structural stream.
This suggests that updating the text encoder from edge supervision contributes to
the degradation. The restricted arm continued to degrade after update 100, and the
experiment leaves node identity memorization as an open hypothesis.

## 3. Related work and evaluation scope

MaskGAE reconstructs masked edges from a partially visible graph and provides a structural
reference for evaluating the effect of text on edge reconstruction. HeaRT shows that link
prediction comparisons are sensitive to baseline implementation and negative difficulty.
The contribution examined here is how training and evaluation alignment affects the measured
directional transfer between token and edge reconstruction. The existing V6 benchmark used
folds 3107 and 3137 for earlier studies. A prospective confirmation should freeze the protocol
and use a fresh holdout or an external graph beyond those explored folds.

- [MaskGAE](https://arxiv.org/abs/2205.10053)
- [HeaRT](https://proceedings.neurips.cc/paper_files/paper/2023/file/0be50b4590f1c5fdf4c8feddd63c4f67-Paper-Datasets_and_Benchmarks.pdf)
