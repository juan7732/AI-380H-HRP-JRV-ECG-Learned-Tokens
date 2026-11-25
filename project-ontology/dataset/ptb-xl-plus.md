# PTB-XL+

**Path:** dataset > PTB-XL+ (a companion to PTB-XL)

**In one sentence:** a published add-on to PTB-XL that provides measurements computed from each recording.

## What it means

Its title describes it as a comprehensive electrocardiographic feature dataset. It is reported to include, for each recording, features and the positions of landmarks within beats, produced by established ECG analysis programs. **[lead]**: this description has not been checked against the paper or the files.

## In this project

A candidate source for where the heartbeats are, which is needed to judge the model's cuts. If it does not provide beat positions in a usable form, a standard beat-detection program is run on the signals instead, and that choice is recorded here.

## Related

- Companion to: [PTB-XL](ptb-xl.md)
- Would supply positions for: [heartbeat](../ecg/heartbeat.md)

## References

- Strodthoff N, Mehari T, Nagel C, Aston PJ, et al. "PTB-XL+, a comprehensive electrocardiographic feature dataset." Scientific Data 2023;10:279. doi:10.1038/s41597-023-02153-8. **[checked]**
