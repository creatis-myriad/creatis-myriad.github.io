---
layout: review
title: "Sparse Autoencoders for Interpretable Medical Image Representation Learning"
tags: sparse-autoencoder interpretability foundation-models medical-imaging feature-representation retrieval
author: "Carole Frindel"
cite:
    authors: "Philipp Wesp, Robbie Holland, Vasiliki Sideri-Lampretsa, Sergios Gatidis"
    title:   "Sparse Autoencoders for Interpretable Medical Image Representation Learning"
    venue:   "arXiv preprint 2603.23794 (Oct 2026)"
pdf: "https://arxiv.org/pdf/2603.23794"
---

# Highlights

* Vision Foundation Models (FMs) encode images into **abstract dense vectors that clinicians cannot interpret**. This paper proposes to replace these opaque representations with **sparse, human-interpretable features** using Sparse Autoencoders (SAEs).
* SAEs are trained on **frozen embeddings** from two FMs (BiomedParse and DINOv3) and a random-weight baseline, across **909,873 CT and MRI 2D slices** from TotalSegmentator, without any manual labels.
* The architecture used is a **Matryoshka SAE** with nested dictionary levels, learning features at increasing granularity.
* Key results: sparse features **(a)** reconstruct original embeddings with R² up to 0.941, **(b)** recover up to 87.8% of downstream anatomical classification performance using only 10 features (out of thousands), **(c)** correspond to human-describable visual concepts auto-labeled by a VLM, and **(d)** enable zero-shot language-driven image retrieval without a reference image.
* **Counterintuitive finding:** DINOv3, a general-purpose model with no biomedical pretraining, produces more monosemantic and interpretable features than BiomedParse, suggesting that representational richness matters more than domain alignment for interpretability.
* Code is available at [github.com/pwesp/sail](https://github.com/pwesp/sail).


&nbsp;

# Introduction

Vision Foundation Models achieve strong performance on medical imaging tasks (segmentation, classification, retrieval), but encode information in abstract, low-dimensional representations that clinicians cannot interrogate. This creates a fundamental misalignment between learned representations and the anatomical and clinical concepts that clinicians reason with.

<div style="text-align:center"> <img src="/collections/images/sae-medical/fig1_overview_concept.png" width=400></div> <p style="text-align: center;font-style:italic">Figure 1. Unwrap dense, polysemantic embedding where concepts overlay into a sparse, monosemantic, interpretable embedding.</p>

**Mechanistic interpretability** aims to reverse-engineer model internals into human-understandable components. Sparse Autoencoders (SAEs), originally applied to LLMs[^7], decompose polysemantic activations into monosemantic features — each corresponding to a single coherent concept. A recent study applied SAEs to chest radiograph embeddings[^1], but was restricted to a single modality and a single FM with paired text supervision.

This work asks: **do anatomical and clinical concepts emerge from self-supervised medical vision training without explicit labels, and can SAEs expose this structure consistently across architecturally distinct FMs?**


&nbsp;

# Method

## Sparse Autoencoder Architecture

The authors use the **Matryoshka SAE** architecture[^6] with L = 4 nested dictionary levels of increasing size [D₁, D₂, D₃, D₄]. A single shared linear encoder projects the input into D₄ pre-activation codes. Level ℓ uses only the first Dℓ codes as a prefix subset, so **early levels capture coarse anatomical structure** and **later levels refine it progressively**.

A single shared decoder (encoder weights transposed, columns normalised to unit norm) reconstructs the input at each level by padding smaller-level activations with zeros. The training objective is the mean squared error (MSE) averaged across all L levels.

This principle, in which the various dictionaries are nested within one another, makes it possible to capture the coarsest structures in the first dictionary and the finest ones in the last.

Nesting prevents more general concepts from being absorbed by more specific ones during sparsification.

<div style="text-align:center"> <img src="../images/sae-medical/fig2_matryoshka.jpg" width=850></div> <p style="text-align: center;font-style:italic">Figure 2. A single shared linear encoder produces D₄ codes; each level ℓ keeps only the first Dℓ codes (zero-padding the rest) and reconstructs the input through the shared decoder. The reconstruction errors of all levels are averaged into one MSE objective that updates all SAE weights, so early levels capture coarse structure and later levels refine it. Figure taken from [^6].</p>

Two mechanisms are at work: coarse concepts are involved in each dictionary (4 times), and the encoder is shared among all of them.

**Sparsification** uses **BatchTopK**[^5]: k features are active per sample on average across the batch, allowing flexible per-sample allocation.

SAEs are trained on frozen embeddings from three models:
- **BiomedParse** (1536-dim, FocalNet, biomedical FM)
- **DINOv3** (1024-dim, ViT, general-purpose self-supervised ViT)
- **Random-weight BiomedParse** (1536-dim, baseline to isolate architectural effects from learned representations)

**32 configurations** per FM are explored: 4 dictionary size families ([16, 64, 256, 1024] to [128, 512, 2048, 8192]) × 8 sparsity patterns.

## Monosemanticity Scoring

For each image, TotalSegmentator provides the list of organs (121 labels)

Each feature f is scored as **M(f) = C(f) · S(f)**:
- **Coherence C(f)**: mean pairwise Jaccard similarity over organ-presence sets of the top-10 activating images of f → measures whether a feature consistently activates for the same anatomical content.
- **Specificity S(f)**: normalized inverse Shannon entropy over the organ-count distribution → measures how concentrated the concept is.

A **null baseline** C_null (mean C over 100 random 10-sample subsets) distinguishes genuine structure from chance co-occurrence. A feature is "above-null" when C(f) > C_null. The configuration-level score M_config is the mean M(f) over the top-10 features per configuration.

## Evaluation Pipeline

Interpretability is assessed through three complementary demonstrations:

**1 - Sparse Fingerprint Retrieval.** The sparse fingerprint is defined as the k most activated features and their values per image. Similar images are retrieved by cosine similarity over fingerprints. Quality is measured as mean cosine similarity to the reference in the dense embedding space, with dense retrieval as upper bound.

**2 - Automated Feature Interpretation.** For the top-100 most monosemantic features, the 5 most dissimilar images from the top-20 activating images are selected and sent with their metadata (modality, orientation, anatomy, demographics) to a VLM (MedGemma 27B [^17]), which generates a natural-language **concept** description.


- **5 dissimilar images** : the elements that vary between them (the patient, the hospital, the exact position) are likely not the core concept. Whatever remains constant, however, probably is. They are provided in a single call to the VLM.

-  An **independent VLM judge** (separate MedGemma 27B call with a different prompt) then receives the same images and 5 candidate descriptions (1 true + 4 distractors sampled from other features' concepts) and must identify the correct one. Generation and judging are **independent inference calls** to prevent self-recognition and ensure the task measures generic vision-language matching. The rank of the true concept (1 = best, 5 = worst) quantifies interpretability; chance corresponds to a mean rank of 3.

**3 - Language-Driven Image Retrieval.** An LLM receives a clinical text query and the full list of VLM-generated concept descriptions. It identifies the matching feature concepts and assembles a sparse fingerprint from their mean activations, enabling cosine retrieval without any reference image.

<div style="text-align:center"> <img src="../images/sae-medical/fig3_global_overview.png" width=850></div> <p style="text-align: center;font-style:italic">Figure 3. (A) The SAE replaces opaque dense FM embeddings with a sparse feature space. (B) Sparse fingerprint retrieval by cosine similarity over k top-activated features. (C) A VLM generates a concept description for each feature. (D) An LLM maps a clinical text query to matching features for zero-shot image retrieval.</p>


&nbsp;

# Experiments & Results

## Dataset

TotalSegmentator: 1,844 scans (1,228 CT, 616 MRI) from 10 institutions, yielding **909,873 2D images** with 138 per-image metadata fields (anatomy presence, imaging parameters, demographics). Scans from 3 institutions are withheld as test set (14.1%); remaining scans are split 80/20 into train/val.

## SAE Quality

<div style="text-align:center">
<img src="../images/sae-medical/fig4_sae.png" width=900></div>
<p style="text-align: center;font-style:italic">Figure 4. SAE quality and performance recovery across 32 configurations per FM. (A–D) Reconstruction fidelity (R²), downstream ROC-AUC, alive features, and monosemanticity score vs. L0 sparsity. Blue : DINO, Orange : BiomedParse, Gray : random baseline.</p>

**Reconstruction (R²).** R² ranges from 0.890 to 0.941 for BiomedParse and 0.649 to 0.841 for DINOv3, confirming high-fidelity reconstruction.

**Downstream ROC-AUC.** A linear probe trained on sparse features predicts anatomical label presence (121 organ labels) for each image. Dense baselines achieve ROC-AUC of 0.907 (BiomedParse) and 0.912 (DINOv3). Optimal sparse configurations recover **90.2% and 93.0% of dense performance** respectively. The random-weight baseline reaches only 0.606–0.651 AUC despite a comparable R² (0.587–0.915), confirming that downstream utility reflects learned representational structure, not architectural capacity alone.

**Monosemanticity.** DINOv3 achieves substantially higher monosemanticity (0.356–0.714) than BiomedParse (0.036–0.394), despite BiomedParse's domain-specific pretraining. The random-weight baseline (0.038–0.202) falls well below both. The deepest Matryoshka level holds the majority of above-null features (2,610/3,682 for BiomedParse; 2,361/3,577 for DINOv3), concentrating organ-specific concepts at fine granularity.

## SAE Configuration Ranking

Best configurations per FM (ranked by combined monosemanticity and performance recovery score):

| Model | Dict Sizes | Top-K Values | #Mono | #Perf | 
|---|---|---|---|---|
| **BiomedParse** | **128, 512, 2048, 8192** | **20, 40, 80, 160** | 2/32 | 3/32 | 
| **DINOv3** | **128, 512, 2048, 8192** | **5, 10, 20, 40** | 1/32 | 11/32 |

Progressive Top-K patterns with the largest dictionary family [128, 512, 2048, 8192] dominate. There is a **monosemanticity–performance trade-off**: DINOv3's optimal configuration leads in monosemanticity (rank 1) but ranks 11th in performance recovery.

## Sparse Feature Retrieval

<div style="text-align:center">
<img src="../images/sae-medical/fig5_retrieval.png" width=850></div>
<p style="text-align: center;font-style:italic">Figure 5. Sparse fingerprint retrieval at k = 5 for five reference cases spanning CT and MRI across multiple anatomical regions. Rows 2–3: top-2 BiomedParse retrievals. Rows 4–5: top-2 DINOv3 retrievals. Fingerprint insets show how few features are active per image.</p>

At k = 5 features, BiomedParse achieves **97.7%** and DINOv3 achieves **92.8%** of dense retrieval quality (mean cosine similarity to the reference
image). Quality saturates rapidly above k = 10 for both models: semantic content concentrates in just a handful of sparse features.

## Automated Feature Interpretation

For the top-100 monosemantic features per model, VLM-based concept generation followed by independent VLM judging yields:
- **DINOv3**: 83/100 rank-1 counts (mean rank **1.26**)
- **BiomedParse**: 70/100 rank-1 counts (mean rank **1.48**)

The judge VLM confirms that the description matches the images.

## Language-Driven Image Retrieval

<div style="text-align:center">
<img src="../images/sae-medical/fig6_language_retrieval.png" width=850></div>
<p style="text-align: center;font-style:italic">Figure 6. Zero-shot language-driven retrieval for "Axial CT of the abdomen and retroperitoneum in an elderly patient." BiomedParse (top) selects mixed MRI/CT concepts and retrieves thoracic images. DINOv3 (bottom) selects CT-specific abdomen features and retrieves correct axial abdominal CT images.</p>

For a specific and single query *"Axial CT of the abdomen and retroperitoneum in an elderly patient"*, the LLM maps the query to feature concepts and assembles a sparse fingerprint for cosine retrieval — **without a reference image**.

- **BiomedParse fails**: it lacks a modality-pure abdomen feature, selects mixed MRI/CT concepts (including one explicitly named "MRI of the abdomen"), and retrieves thoracic images.
- **DINOv3 succeeds**: its richer, more monosemantic feature vocabulary includes three CT-specific abdomen concepts, producing a clean fingerprint that retrieves anatomically correct axial abdominal CT images.


&nbsp;

# Conclusions

* Matryoshka SAEs faithfully preserve embedding structure and recover strong downstream performance with few features, without any retraining of the underlying FM.
* DINOv3, despite no biomedical pretraining, consistently produces more monosemantic and interpretable features than BiomedParse, suggesting that representational richness matters more than domain alignment for interpretability.
* Language-driven retrieval is a promising proof-of-concept, retrieves the right modality and anatomy, but fails on finer attributes such as age (e.g. "elderly patient").
* Limitations: analysis operates at the 2D slice level rather than volumetrically; the dataset covers only normal anatomy; monosemanticity scoring relies on proxy-based evidence (metadata-derived organ labels + VLM concepts) rather than human annotation.


&nbsp;

# My remarks

* **VLM and LLM usage**: MedGemma 27B is used off-the-shelf (no fine-tuning) in two distinct roles — as a descriptor (generates concept descriptions from images + metadata) and as a judge (independent call, ranks descriptions against distractors). A separate LLM then performs text-to-concept matching at query time.
* **What the VLM evaluation actually tests**: the judge must pick the true description among 4 distractors drawn at random from other features. Such distractors most likely describe a different organ, and often a different view or modality, so the task measures discriminability against unrelated concepts rather than the precision of the concept itself. 
* Two additions would make the evaluation more convincing: **Hard distractors**: descriptions of features sharing the same modality and view, with neighbouring organs (e.g. liver vs. spleen), forcing a fine-grained choice. **Ablation without metadata**: since MedGemma can describe medical images on its own, generating concepts from images only would show whether descriptions reflect what the feature encodes visually, rather than the organ labels provided in the prompt.

&nbsp;

# References

[^1]: Abdulaal et al. An X-Ray Is Worth 15 Features: Sparse Autoencoders for Interpretable Radiology Report Generation. arXiv:2410.03334, 2024.

[^5]: Bussmann et al. BatchTopK Sparse Autoencoders. arXiv:2412.06410, 2024.

[^6]: Bussmann et al. Learning Multi-Level Features with Matryoshka Sparse Autoencoders. arXiv:2503.17547, 2025.

[^7]: Cunningham et al. Sparse Autoencoders Find Highly Interpretable Features in Language Models. arXiv:2309.08600, 2023.

[^17]: Sellergren et al. MedGemma Technical Report. arXiv:2507.05201, 2025.
