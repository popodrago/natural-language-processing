<div align="center">

# Natural Language Processing

**Multilingual NLP · Text Classification · Transformer Fine-Tuning · Language Understanding**

Practical experiments with statistical and neural methods for understanding text, including low-resource languages and competition-based tasks.

[Explore projects](#projects) · [Getting started](#getting-started)

<p>
  <img src="https://img.shields.io/badge/Python-000000?style=for-the-badge&logo=python&logoColor=00FFFF" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-000000?style=for-the-badge&logo=pytorch&logoColor=00FFFF" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Hugging%20Face-000000?style=for-the-badge&logo=huggingface&logoColor=00FFFF" alt="Hugging Face"/>
  <img src="https://img.shields.io/badge/scikit--learn-000000?style=for-the-badge&logo=scikit-learn&logoColor=00FFFF" alt="scikit-learn"/>
</p>

</div>

## Overview

This repository documents my exploration of natural language processing, from classical text representations and probabilistic classifiers to multilingual transformers and multi-stage language understanding pipelines.

I am particularly interested in how models can extract meaningful information from language even when pretrained resources are limited, and in applying NLP to practical problems such as identifying students' mathematical misconceptions.

## Projects

| Project | Approach | Documented result |
| --- | --- | --- |
| [Multilingual African Entity Recognition](#multilingual-african-entity-recognition) | AfroXLMR, CRF, BIO tagging | **0.9370 validation entity F1** · **4th place** on final private leaderboard (0.93639) |
| [Limbako Classification](#limbako-classification) | CountVectorizer, Multinomial Naive Bayes, Bayesian optimization | **0.8852 macro-F1** (5-fold CV) |
| [Mapping Student Math Misconceptions](#mapping-student-math-misconceptions) | Three-stage DistilBERT pipeline | Preliminary inference and submission formatting |
| [AI-Generated Text Classification](#ai-generated-text-classification) | BPE, TF-IDF, soft-voting ensemble | Experimental classification pipeline |

---

### Multilingual African Entity Recognition

**Task:** identify people, organizations, locations and dates in text across five African languages: Hausa, Igbo, Kinyarwanda, Swahili and Yoruba.

The notebook explores a multilingual sequence-labeling architecture using AfroXLMR (with an XLM-RoBERTa fallback), language-specific input tokens, a linear classification head and a conditional random field (CRF).

```mermaid
flowchart TD
    A["Text + language identifier"] --> B["Subword tokenization and label alignment"]
    B --> C["AfroXLMR multilingual encoder"]
    C --> D["Dropout + linear projection"]
    D --> E["CRF + Viterbi decoding"]
    E --> F["BIO post-processing and entity tags"]
```

**Implementation highlights**

- Language-ID tokens and first-subword label alignment.
- PyTorch datasets and data loaders for sentence-level training.
- CRF sequence decoding and BIO transition correction.
- Learning-rate warmup, gradient clipping and entity-level evaluation with seqeval.

| Dataset split | Sentences |
| --- | ---: |
| Training | 22,279 |
| Validation | 7,420 |
| Test | 19,790 |

#### Results and Competition Evidence

<table>
<tr>
<td align="center" width="33%"><strong>93.70%</strong><br/>Best validation entity F1</td>
<td align="center" width="33%"><strong>4th</strong><br/>Final private leaderboard</td>
<td align="center" width="33%"><strong>0.93639</strong><br/>Private leaderboard score</td>
</tr>
</table>

**Validation progress** (saved notebook logs and supplied final evaluation)

| Checkpoint | Precision | Recall | Entity F1 |
| --- | ---: | ---: | ---: |
| Epoch 1 | 83.61% | 88.76% | 86.11% |
| Epoch 2 | 87.65% | 91.47% | 89.52% |
| Best restored checkpoint | 93% (rounded micro) | 95% (rounded micro) | **93.70%** |

The final evaluation reports 12,124 entity instances. The per-entity F1 values below are rounded to two decimal places in the supplied report.

| Entity | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Date | 0.85 | 0.89 | 0.87 | 1,760 |
| Location | 0.95 | 0.95 | 0.95 | 4,351 |
| Organization | 0.89 | 0.92 | 0.90 | 2,293 |
| Person | 0.96 | 0.98 | 0.97 | 3,720 |

<div align="center">
  <a href="assets/competition-evidence/ner-validation-report.webp">
    <img src="assets/competition-evidence/ner-validation-report.webp" width="90%" alt="Best validation checkpoint and per-entity precision, recall, F1 and support"/>
  </a>
  <p><em>Final validation report from the restored best checkpoint.</em></p>
</div>

**Competition outcome:** the completed Multilingual African Entity Recognition Challenge private leaderboard shows Pacifique Mugisha in fourth place with a score of 0.93639. The private leaderboard uses approximately 63% of the test data.

<div align="center">
  <a href="assets/competition-evidence/ner-private-leaderboard.webp">
    <img src="assets/competition-evidence/ner-private-leaderboard.webp" width="100%" alt="Final private leaderboard showing Pacifique Mugisha in fourth place with score 0.93639"/>
  </a>
  <p><em>Final private leaderboard — fourth place.</em></p>
</div>

The committed notebook's saved training log stops during epoch 3; the later validation and leaderboard results are documented by the original screenshots supplied separately. The validation F1 and the competition score measure distinct evaluation results.

[View notebook](Entity%20Recognition.ipynb) · [Open in Kaggle](https://www.kaggle.com/code/mugishapacifique/entity-recognition-challenge-davlan-afro-xlmr-base?scriptVersionId=390170776)

---

### Limbako Classification

**African Olympiad of AI — NLP at-home task**

Limbako is described in the task as a synthetic language. The challenge is to classify short statements into six domains without depending on language-specific pretrained models.

**Categories:** agriculture, education, finance, health, sports and technology.

Rather than using a pretrained transformer, the notebook explores count-based text representations and a Multinomial Naive Bayes classifier, with Bayesian optimization to tune the vocabulary size and smoothing parameter.

```mermaid
flowchart LR
    A["Statements"] --> B["Word unigrams + bigrams"]
    B --> C["Multinomial Naive Bayes"]
    C --> D["6-domain prediction"]
    E["BayesSearchCV"] -. tunes .-> B
    E -. tunes .-> C
```

<table>
<tr>
<td width="50%">
<a href="assets/notebook-outputs/limbako-label-distribution.png"><img src="assets/notebook-outputs/limbako-label-distribution.png" alt="Balanced training distribution with 700 examples in each of six categories" width="100%"/></a>
</td>
<td width="50%">
<a href="assets/notebook-outputs/limbako-word-count.png"><img src="assets/notebook-outputs/limbako-word-count.png" alt="Box plot of statement word counts by category" width="100%"/></a>
</td>
</tr>
<tr>
<td align="center"><em>Class balance in the training set</em></td>
<td align="center"><em>Statement length by category</em></td>
</tr>
</table>

| Experiment detail | Saved result |
| --- | --- |
| Training statements | 4,200 (700 per category) |
| Test statements | 2,400 |
| Bayesian search | 50 iterations, stratified 5-fold CV |
| Best vocabulary size | 827 features |
| Best smoothing parameter | 3.4086 |
| Best cross-validation macro-F1 | **0.8852** |

The notebook generated 2,400 predictions. The reported F1 is the best cross-validation score from the tuning process, not an independent test-set or leaderboard score.

[View notebook](MultinomialNB%20classification%20%7C%20BayesSearch%20model.ipynb)

---

### Mapping Student Math Misconceptions

A collaborative baseline for the Kaggle MAP challenge, designed to classify the reasoning behind students' responses to mathematics questions.

The notebook explores a cascade of three DistilBERT classifiers. Each stage provides information to the next stage, with the goal of identifying misconceptions from the student's explanation.

| Stage | Intended task |
| --- | --- |
| Binary classifier | Determine whether the selected answer is correct |
| Three-class classifier | Distinguish misconception, correct reasoning and neither |
| Misconception classifier | Identify a specific misconception or no applicable misconception (36 labels) |

```mermaid
flowchart TD
    A["Question, answer and explanation"] --> B["Binary classification"]
    B --> C["Three-class reasoning classification"]
    C --> D["Misconception classification"]
    D --> E["Combined competition prediction"]
```

<div align="center">
  <a href="assets/notebook-outputs/math-misconception-frequency.png">
    <img src="assets/notebook-outputs/math-misconception-frequency.png" width="95%" alt="Frequency of labeled mathematical misconceptions in the training data"/>
  </a>
  <p><em>Training label frequencies illustrate class imbalance.</em></p>
</div>

**Development status:** early baseline shared with teammates for collaborative improvement. The notebook includes commented fine-tuning recipes, checkpoint loading, example inference and submission construction. The execution order of the final stage needs correction to ensure the intended misconception checkpoint is used. No validated competition score is recorded.

[View notebook](map-charting-student-math.ipynb)

---

### AI-Generated Text Classification

An experimental notebook for the Kaggle LLM Detect AI Generated Text challenge, exploring whether statistical features can distinguish human-written essays from AI-generated text.

- Byte-pair encoding (BPE) and TF-IDF features over token n-grams.
- Data deduplication and filtering of training prompts.
- Soft voting across Multinomial Naive Bayes, SGD, LightGBM and CatBoost.
- A probability-based submission pipeline.

The notebook learns its tokenizer and feature vocabulary from the supplied test text, a competition-specific transductive approach. A separate held-out evaluation is needed to assess generalization; there is no saved performance metric. This experiment is not evidence of a reliable standalone AI-text detector.

[View notebook](LLM%20text%20classification.ipynb)

---

## Getting Started

Open the notebooks on GitHub or run them in an appropriate Kaggle environment. The notebooks use different competition datasets, pretrained weights and library versions, so their paths and dependencies may need to be adjusted.

**Main tools:** Python, PyTorch, Hugging Face Transformers and Tokenizers, scikit-learn, scikit-optimize, LightGBM, CatBoost, pandas, NumPy, Matplotlib and seqeval.

## Next Steps

- Document the full multilingual entity recognition training history and per-language results.
- Evaluate tuned classifiers on held-out data and analyze their failure cases.
- Improve the mathematics misconception cascade and test how errors propagate between stages.
- Compare statistical and transformer approaches under realistic resource constraints.

## Results and Attribution

Reported values come from saved notebook outputs and the supplied final NER evaluation and leaderboard screenshots, not newly reproduced experiments. The diagrams summarize the intended architectures; they are not experimental evidence. Competition task materials, datasets and pretrained models belong to their respective creators. The [figure sources](assets/notebook-outputs/README.md) identify the original notebook outputs.

---

<div align="center">
  <a href="https://github.com/popodrago">Mugisha Pacifique</a> · <a href="https://www.kaggle.com/mugishapacifique">Kaggle</a>
</div>
