# RxRx1 replication: pre-registered predictions

Primary: HUVEC, resnet50; alpha = 0.05.

**R1** in-batch figure above mean LOSO for every model: **supported**  
- resnet50: in-batch 0.5328 vs LOSO mean 0.4327
- resnet18: in-batch 0.5029 vs LOSO mean 0.4015
- densenet121: in-batch 0.5893 vs LOSO mean 0.4782

**R2** batch share 0.916 vs model share 0.075: **supported**

**R3** 8 of 8 new batches inside [0.0073, 0.5666] (K = 16, reference level 0.882); one-sided binomial P = 1.000: **consistent**; 0 below the lower end, 0 above the upper end.

**R4** 7 of 8 new batches below the in-batch figure 0.5328; sign test P = 0.035: **supported**

## Secondary (pre-registered, not decisive)

- RPE: R1 supported; R3 4/4 inside (K = 7, P = 1.000); R4 4/4 below in-batch (P = 0.062)
- HEPG2: R1 supported; R3 2/4 inside (K = 7, P = 0.262); R4 3/4 below in-batch (P = 0.312)
- pooled: 14 of 16 inside (expected 13.1); Poisson-binomial P(X <= observed) = 0.826
