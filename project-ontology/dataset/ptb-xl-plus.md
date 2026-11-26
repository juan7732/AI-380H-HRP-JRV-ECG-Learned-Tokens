# PTB-XL+

**Path:** dataset > PTB-XL+ (a companion to PTB-XL)

**In one sentence:** a published add-on to PTB-XL that provides measurements computed from each recording.

## What it means

Its title describes it as a comprehensive electrocardiographic feature dataset. From the paper's Data Records section and the files themselves, opened on Nov 26, 2026:

- It holds features computed by three ECG analysis programs (Uni-G, 12SL and ECGdeli), median beats, and **fiducial points**: the positions of the landmarks inside each beat.
- The fiducial points come from ECGdeli, an open-source toolbox, version 1.1. The paper: "We provide fiducial points in PhysioNet's wfdb annotation format, both lead-specific and consensus annotations across all leads."
- There is one file per recording and lead, plus one consensus file. Positions are in samples at 500 per second. Each beat has twelve kinds of mark: P-wave onset, peak and offset; QRS onset; Q, R and S peaks; QRS offset; L point; T-wave onset, peak and offset.

## In this project

**Decided Nov 26, 2026 (issue #5): the source of the heartbeat positions.** No beat detector is run by the project.

- The lead II files are used, since the models see lead II only. Positions are divided by 5 to match the 100 samples per second signal.
- Coverage: 21,795 of 21,799 recordings have a file, with 265,011 R peaks in all, about 12 per recording. The four without a file (7120, 13196, 18247, 21602) are pacemaker recordings and are left out of the boundary measures.
- The author looked at the marks drawn on three recordings (normal, atrial fibrillation, early ventricular beats; `figures/beat-positions.png`) and judged them accurate.
- All twelve kinds of mark are kept in `data/encoded/fiducial_points.json`, so cuts can later be compared with the start of a beat as well as with its peak.

These marks are the output of a program, not of a cardiologist. LUDB and MIT-BIH carry expert marks and remain a possible check.

## Related

- Companion to: [PTB-XL](ptb-xl.md)
- Supplies positions for: [heartbeat](../ecg/heartbeat.md)

## References

- Strodthoff N, Mehari T, Nagel C, Aston PJ, et al. "PTB-XL+, a comprehensive electrocardiographic feature dataset." Scientific Data 2023;10:279. doi:10.1038/s41597-023-02153-8. **[read]** for the ECGdeli and Data Records sections only; the rest is **[checked]**.
- Pilia N, et al. "ECGdeli - an open source ECG delineation toolbox for MATLAB." SoftwareX 2021;13:100639. **[lead]**: known from the reference list of the paper above.
