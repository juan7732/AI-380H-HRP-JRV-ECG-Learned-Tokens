# Diagnosis probe

**Path:** experiment > diagnosis probe

**In one sentence:** a test of whether what a model learned from the raw signal is useful for recognising heart conditions.

## What it means

After a model is trained on the signal alone, its internal summary of each recording is fed to a small classifier that is trained on the cardiologists' labels. The score is the area under the ROC curve (AUROC), averaged over the label classes, on the test fold. AUROC is the chance that the classifier gives a recording that has the condition a higher score than one that does not: 0.5 is guessing, 1.0 is perfect.

The dataset's benchmark paper reports this score for models trained directly on the labels with all twelve leads: 0.930 for its best single model on the five diagnostic classes (its Table II). **[read]** That number is context, not a comparison: the models here see one lead and never see a label during training.

## In this project

It answers the project's second question: does learning the cuts help recognise conditions, compared with the same network cutting evenly.

**Fixed on Nov 27, 2026 (approved by the author before anything ran).** Code: `probe.py`.

- **The model is frozen.** Each recording goes through it once and becomes one vector.
- **Vector per sample:** the last layer before the output layer, averaged over the samples. Every model has it.
- **Vector per chunk:** for chunked models, what the inner network hands back to the outer layers, one vector per chunk, averaged over the chunks. Also reported with each chunk counted by its length in samples.
- **Classifier:** a logistic regression per class on standardised vectors. Its one setting is chosen on fold 9.
- **Labels:** the five classes on the [diagnostic label](../ecg/diagnostic-label.md) page. Recordings with no diagnostic class are left out, as in the benchmark.
- **Folds:** fitted on 1 to 8, the setting chosen on 9, reported on 10.
- **Intervals:** from redrawing the test recordings 1,000 times. Learned cuts and fixed cuts are compared on the same redraws, so the interval is on their difference.
- **References:** the same networks with fresh starting weights (what training added), and a classifier on five plain numbers per recording (what needs no model).

The author chose not to fix in advance what size of difference counts as a gain. Results are in the lab log.

## Not to be confused with

- **A diagnostic tool.** The score compares models. It says nothing about use on patients.

## Related

- Part of: [experiment](README.md)
- Uses: [diagnostic label](../ecg/diagnostic-label.md)

## References

- Strodthoff, Wagner, Schaeffter, Samek. arXiv:2004.13701. **[checked]**
