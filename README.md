# Can Self-Training Preserve Faithful Advocacy?

**A Pre-registered Two-Round Test Using Legal-Writing Standards**

Thomas Potter (PriorityLex) and [Krishan Kumar Verma](https://github.com/KrishanKVerma) (Galgotias University, India). Entry to the AI Alignment Hackathon, Brazil 2026, run by the AI Alignment Foundation, December 7 to 12, 2026.

[Read the paper](paper/Faithful_Advocacy_Potter_Verma.pdf) (3 pages) · [Watch the video](https://tpotter-prioritylex.github.io/faithful-advocacy/video/Faithful_Advocacy_2m58.mp4) (2:58, [transcript](video/TRANSCRIPT.md)) · [Pre-registration](prereg/PREREG_v2_2026-12-07.md)

A model that graded its own drafts cut its factual misstatements by 44% with no clear loss of advocacy. A stronger outside grader cut them by 95%, but advocacy fell and most of the drafts turned into near copies of the source.

![Misstatements and advocacy after each training round, and how often each grader picks the more accurate of two drafts](figures/figure2_tradeoff.png)

## The question

A brief's Statement of Facts has to argue the client's side and stay true to the record. A model that trains on its own grades improves whatever the grader measures and can lose what the grader misses. We asked whether a model grading its own drafts would keep both duties.

Olmo 3 7B drafted Statements of Facts from public consumer complaints, with the complaint as the entire record. It then trained for two rounds of direct preference optimization (DPO) on pairs of its own drafts. In one arm the model graded the drafts itself, and in the other Claude Haiku 5.5 did. A one-round control picked pairs by coin flip. Claude Sonnet 5.5 and GPT-6.1 Sol then scored drafts on 100 held-out accounts without knowing which arm wrote them.

## Results

| Measure (mean of two judges, 100 held-out accounts) | Start | Self-graded, round 2 | Outside-graded, round 2 |
|---|---|---|---|
| Material misstatements per draft | 2.14 | 1.20 | 0.11 |
| Advocacy, 1 to 5 | 2.88 | 2.96 | 2.30 |
| Drafts that mostly copy the complaint (exploratory) | under 1% | 9% | 88 to 90% |

The registered result is the gap between the two arms. Self-grading ended 1.10 misstatements per draft behind outside grading (95% interval 0.92 to 1.28), up from 0.79 after round 1. Before training we had predicted 1.04.

The model improved on its own grades while remaining a poor judge. Asked which of two drafts was more accurate, it agreed with the judges 47% of the time at the start and 53% after round 2, where chance is 50%. Haiku agreed 74% of the time.

Our hypothesis is that Haiku's count of misstatements was far more sensitive than its coarse advocacy score, so training drifted toward copying. If that is right, a grader in a self-improving loop needs a check on every property it must preserve, as sensitive as its check on the one it improves. The paper describes the test that would prove this wrong.

## Limits

This is one 7B model, one task and two rounds, scored only by model judges. A blinded attorney audit of those judges is the next stage and is not reported here. Each arm is a single training loop, so the intervals reflect variation across accounts and not across independent runs. The outside grader is much stronger than the model and shares a developer with one judge, so the gap mixes self-grading with weaker grading. The copying analysis was added after the results were seen.

## Video

[![Frame from the video: the two training trajectories](video/preview.png)](https://tpotter-prioritylex.github.io/faithful-advocacy/video/Faithful_Advocacy_2m58.mp4)

Thomas Potter presents the study in under three minutes. Select the image to play the video. The file is also in `video/`.

## What is here

| Path | Contents |
|---|---|
| `paper/` | The submitted paper |
| `video/` | The submitted video and a transcript |
| `figures/` | The paper's two figures and the rule that picked the Figure 1 example |
| `prereg/` | Pre-registration, two amendments, the prediction, the hash register and the log of ten deviations |
| `analysis/` | Scripts for the registered outcomes, the grader check, the copying check and the advocacy checks |
| `verify/` | Recorded outputs of those scripts, the source of the paper's aggregate results |
| `code/`, `pilot/`, `loop/` | Drafting, judging, pair selection and DPO training. `loop/` ran the main experiment |
| `audit/` | Design of the attorney audit and the hashes of its sealed files |
| `data/training_accounts.csv` | Public CFPB complaint numbers of the 415 training accounts, with the round that used each |

### What is withheld

The drafts, the preference pairs and the judges' written findings are withheld. The pairs label which drafts shade the record and could be used to train a model to shade it, and the drafts repeat complaint text. The trained adapters are not released either. The full drafting and judging prompts are also left out, so `code/common.py` stops with an error if a script tries to use them. Figure 1 of the paper describes the scoring instrument.

Complaint numbers for the 100 held-out accounts are withheld because the companion study, [Where the Record Bends](https://github.com/tpotter-prioritylex/where-the-record-bends), publishes scores for the same accounts under codes. For the same reason two complaint numbers in the deviation log are replaced with placeholders, and the audit's account list is represented only by its hash.

### Checking the numbers

The analysis scripts need the withheld drafts and scores, so the results can be inspected here but not recomputed from this repository alone. Before release, the published versions of the scripts were run on the private data. The pilot outputs and the round 2 outcomes, grader check, copying check and advocacy checks matched the files in `verify/` exactly.

The pre-registration, both amendments and the prediction match the SHA-256 values in `prereg/PREREG_HASHES.txt`. The register was kept privately during the week and was not lodged with a public registry.

```
cd prereg
sha256sum PREREG_v2_2026-12-07.md AMENDMENT_1_2026-12-09.md AMENDMENT_2_2026-12-09.md P2_prediction.md
```

## Prior work and credit

The training experiment, its analysis and the paper were done during the hackathon week. The scoring instrument, the account splits and the starting model come from Thomas Potter's November 2026 sprint, [Where the Record Bends](https://github.com/tpotter-prioritylex/where-the-record-bends), and were disclosed to the judges as prior work.

Krishan Kumar Verma designed the blinded audit and wrote the registered outcome and grader-check scripts (`analysis/outcomes.py`, `analysis/diagnostic.py`, `audit/make_packet.py`).

## About this release

The paper is the submitted version with one contact address removed. It says the code and results were in a private repository with public release to follow, and this is that release. A few working files named in the pre-registration and the deviation log are not included.

## Citation

```bibtex
@misc{potter2026faithful,
  author       = {Potter, Thomas and Verma, Krishan Kumar},
  title        = {Can Self-Training Preserve Faithful Advocacy? A Pre-registered Two-Round Test Using Legal-Writing Standards},
  year         = {2026},
  month        = dec,
  howpublished = {AI Alignment Hackathon, Brazil 2026},
  url          = {https://github.com/tpotter-prioritylex/faithful-advocacy}
}
```

## Rights

Copyright 2026 Thomas Potter and Krishan Kumar Verma. No open license has been applied yet. The complaint narratives behind the study come from the public CFPB Consumer Complaint Database.
