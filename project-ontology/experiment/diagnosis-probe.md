# Diagnosis probe

**Path:** experiment > diagnosis probe

**In one sentence:** a test of whether what a model learned from the raw signal is useful for recognising heart conditions.

## What it means

Proposed, to be fixed before the final runs. After a model is trained on the signal alone, its internal summary of each recording is fed to a small classifier that is trained on the cardiologists' labels. The score is the area under the ROC curve, averaged over the label classes, on the test fold. The dataset's benchmark paper reports this score for models trained directly on the labels, which gives a published reference point. **[lead]** for those numbers.

## In this project

A secondary result. It says whether learned cuts help on a task that matters clinically, not only on prediction of the signal.

## Not to be confused with

- **A diagnostic tool.** The score compares models. It says nothing about use on patients.

## Related

- Part of: [experiment](README.md)
- Uses: [diagnostic label](../ecg/diagnostic-label.md)

## References

- Strodthoff, Wagner, Schaeffter, Samek. arXiv:2004.13701. **[checked]**
