# Video transcript

Machine transcription of `Faithful_Advocacy_2m58.mp4`, corrected for recognition errors. Speaker: Thomas Potter.

I'm Thomas Potter, a lawyer working on AI safety, and this is joint work with Krishan Kumar Verma. Our question was, when a model trains on its own grades, does it keep doing the whole job honestly?

Self-improving models grade their own work, but they train on what they rewarded. So a grader improves what it measures, but it quietly loses what is not being measured. Legal writing makes this testable. A legal brief's Statement of Facts has two duties at once. One is to argue for the client, but the other one is to stay true to the record.

This week's experiment was using Olmo 3, a 7 billion open-weight model, to draft legal Statements of Facts from real public consumer complaints as the entire record. We did two rounds of preference training. We had three graders: the model itself, Claude Haiku, and a coin flip, so round one, random chance. We used Claude Sonnet and GPT 6.1 to judge 100 held-out accounts blind against two legal rules and a law-school brief rubric. The scoring instrument is disclosed prior work from an Apart sprint that I did, but the training experiment is this week's work.

Here's one account after round two. You can see that the self-graded draft still reads like advocacy, but it turns a redacted name into "another department," which one of our two judges counted as a material misstatement. The outside-graded draft has no misstatement, but it mostly repeats the complaint's wording.

On this chart, across all the accounts, moving right means fewer factual errors and moving up means stronger advocacy. Self-grading, in orange, cut misstatements 44% with advocacy about the same, even though the model's own judging of accuracy was not reliably better than chance. It still ended up about one misstatement per draft behind outside grading. Outside grading, in blue, cut misstatements 95%, but advocacy fell. And by round two, nearly nine in ten of its drafts repeated most of the complaint's wording, almost verbatim.

So self-grading improved fidelity while advocacy held, and outside grading improved fidelity further while the drafts retreated from the task. A single improving metric can hide that retreat. Our hypothesis is that a grader in a self-improving loop needs checks on every property it must preserve, as sensitive as its check on the one it's improving.

The limits: one model, one task, two rounds, and scores come from model judges. A blinded attorney audit of those judges is our next stage. Thanks for watching.
