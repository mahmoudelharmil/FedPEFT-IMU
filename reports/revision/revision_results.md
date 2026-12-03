# FedPEAR revision experiments: results

ssl-wearables encoder, user split 0 unless stated. Macro-F1 of the clients' test windows; +FT: the shared classifier fine-tuned on each client; worst-10 %: mean F1 of the 10 % weakest clients; new users: zero-shot mean per-user macro-F1 of the held-out users; uplink and downlink in MB per client and round. Δ vs FedPEAR: mean client-level difference (method − FedPEAR, shared classifiers after +FT) with 95 % bootstrap interval and Holm-adjusted Wilcoxon P.

## CAPTURE-24

### Matched personalization (reviewer point 1)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |
|---|---|---|---|---|---|---|---|
| FedPEAR | 0.697 | – | 0.342 | 0.570 | 0.847 | 42.11 | – |
| FedPEAR, full fine-tuning instead of LoRA | 0.691 | – | 0.364 | 0.589 | 42.06 | 42.06 | +0.001 [-0.012, +0.013], P = 1 |
| FedPEAR, frozen encoder (head only + local parts) | 0.695 | – | 0.361 | 0.536 | 0.272 | 0.272 | -0.002 [-0.011, +0.008], P = 1 |
| FedBN | 0.682 | 0.690 | 0.470 | 0.600 | 42.06 | 42.06 | +0.035 [+0.014, +0.059], P = 0.0183 |
| FedRep | 0.681 | – | 0.354 | 0.565 | 42.15 | 42.15 | -0.011 [-0.028, +0.006], P = 0.317 |
| FedProto | 0.637 | – | 0.300 | – | 0.002 | 0.002 | -0.049 [-0.070, -0.029], P = 1.36e-05 |
| Ditto (pretrained) | 0.638 | – | 0.317 | 0.626 | 42.15 | 42.15 | -0.030 [-0.052, -0.008], P = 0.023 |
| Full fine-tuning (V0) | 0.679 | 0.691 | 0.437 | 0.621 | 42.15 | 42.15 | -0.003 [-0.027, +0.021], P = 1 |
| Head only (V1) | 0.694 | 0.699 | 0.445 | 0.637 | 0.272 | 0.272 | +0.025 [+0.001, +0.050], P = 0.488 |
| Centralized fine-tuning | 0.709 | – | 0.480 | 0.645 | – | – | +0.044 [+0.021, +0.068], P = 0.0113 |
| Centralized + per-user norm, adapter, classifier | 0.713 | – | 0.407 | 0.626 | – | – | +0.021 [+0.006, +0.037], P = 0.32 |

### Federated LoRA baselines (point 2)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |
|---|---|---|---|---|---|---|---|
| FedPEAR (exact aggregation, tiers) | 0.697 | – | 0.342 | 0.570 | 0.847 | 42.11 | – |
| FedPEAR, approximate (FlexLoRA) aggregation | 0.690 | – | 0.328 | 0.560 | 0.847 | 0.847 | -0.002 [-0.012, +0.007], P = 1 |
| Federated LoRA, naive (V2) | 0.683 | 0.683 | 0.436 | 0.626 | 1.23 | 1.23 | +0.010 [-0.012, +0.033], P = 1 |
| FedEx-LoRA (V3) | 0.688 | 0.691 | 0.406 | 0.625 | 1.23 | 42.49 | +0.009 [-0.014, +0.033], P = 1 |
| LoRA, rank tiers, exact + SVD (V4) | 0.684 | 0.688 | 0.450 | 0.620 | 0.847 | 42.11 | +0.014 [-0.008, +0.037], P = 1 |
| FlexLoRA (tiers, approximate) | 0.685 | 0.695 | 0.439 | 0.630 | 0.847 | 0.847 | +0.022 [-0.000, +0.045], P = 1 |
| FedSA-LoRA (A shared, B local) | 0.641 | 0.651 | 0.417 | 0.608 | 1.04 | 1.04 | -0.006 [-0.024, +0.013], P = 1 |
| FFA-LoRA (A frozen, B shared) | 0.667 | 0.684 | 0.440 | 0.624 | 0.459 | 0.459 | +0.009 [-0.014, +0.033], P = 1 |

### Communication-efficient baselines (point 6)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |
|---|---|---|---|---|---|---|---|
| FedPEAR | 0.697 | – | 0.342 | 0.570 | 0.847 | 42.11 | – |
| Full fine-tuning (V0) | 0.679 | 0.691 | 0.437 | 0.621 | 42.15 | 42.15 | -0.003 [-0.026, +0.021], P = 1 |
| Full fine-tuning, 8-bit uplink | 0.686 | 0.691 | 0.461 | 0.620 | 10.81 | 42.15 | +0.007 [-0.015, +0.029], P = 1 |
| Full fine-tuning, top-1 % uplink + error feedback | 0.689 | 0.698 | 0.461 | 0.626 | 1.20 | 42.15 | +0.017 [-0.004, +0.039], P = 1 |
| Last encoder stage + heads | 0.694 | 0.709 | 0.462 | 0.647 | 10.77 | 10.77 | +0.031 [+0.009, +0.055], P = 0.165 |
| Normalisation layers + heads | 0.658 | 0.671 | 0.446 | 0.626 | 0.366 | 0.366 | +0.014 [-0.008, +0.038], P = 1 |
| Head only (V1) | 0.694 | 0.699 | 0.445 | 0.637 | 0.272 | 0.272 | +0.025 [+0.001, +0.049], P = 0.855 |
| FFA-LoRA | 0.667 | 0.684 | 0.440 | 0.624 | 0.459 | 0.459 | +0.009 [-0.014, +0.033], P = 1 |
| FedEx-LoRA (V3) | 0.688 | 0.691 | 0.406 | 0.625 | 1.23 | 42.49 | +0.009 [-0.013, +0.033], P = 1 |

### Cross-session evaluation (point 3)

| Method | Chronological split | Cross-session split | Δ vs FedPEAR (cross-session) |
|---|---|---|---|
| Centralized fine-tuning | 0.709 | 0.704 | +0.031 [+0.013, +0.049], P = 0.00527 |
| FedAvg (scratch) | 0.488 | 0.442 | -0.163 [-0.189, -0.136], P = 3.99e-15 |
| Full fine-tuning (V0) | 0.691 | 0.687 | +0.012 [-0.005, +0.030], P = 0.51 |
| Head only (V1) | 0.699 | 0.692 | +0.026 [+0.007, +0.044], P = 0.0344 |
| FedEx-LoRA (V3) | 0.691 | 0.684 | +0.010 [-0.010, +0.029], P = 0.736 |
| FedBN | 0.690 | 0.690 | +0.020 [+0.005, +0.036], P = 0.0344 |
| FedPEAR, full fine-tuning | 0.691 | 0.726 | +0.006 [-0.007, +0.018], P = 0.736 |
| FedPEAR | 0.697 | 0.725 | – |

Shared-classifier methods after +FT.

### Five user splits (point 5)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Δ vs FedPEAR (mean ± SD over splits) | Splits with Holm P < 0.05 | Pooled clients |
|---|---|---|---|---|---|---|---|
| Centralized fine-tuning | 0.698 ± 0.014 | – | 0.454 ± 0.025 | 0.629 ± 0.011 | 0.030 ± 0.012 | 2 of 5 | +0.030, P = 3.8e-07 (n = 530) |
| FedAvg (scratch) | 0.469 ± 0.024 | 0.532 ± 0.026 | 0.359 ± 0.025 | 0.461 ± 0.025 | -0.073 ± 0.021 | 5 of 5 | -0.073, P = 5.03e-30 (n = 530) |
| Full fine-tuning (V0) | 0.690 ± 0.010 | 0.700 ± 0.010 | 0.440 ± 0.023 | 0.620 ± 0.014 | 0.017 ± 0.013 | 1 of 5 | +0.017, P = 0.00194 (n = 530) |
| Head only (V1) | 0.689 ± 0.009 | 0.701 ± 0.009 | 0.439 ± 0.013 | 0.635 ± 0.015 | 0.025 ± 0.014 | 1 of 5 | +0.025, P = 4.68e-05 (n = 530) |
| FedEx-LoRA (V3) | 0.681 ± 0.017 | 0.689 ± 0.019 | 0.417 ± 0.016 | 0.607 ± 0.015 | 0.009 ± 0.010 | 0 of 5 | +0.009, P = 0.301 (n = 530) |
| FedPEAR | 0.710 ± 0.008 | – | 0.347 ± 0.020 | 0.543 ± 0.022 | – | – | – |

| Ablation of FedPEAR | Macro-F1 | Δ macro-F1 (mean ± SD) | Lower than FedPEAR | Δ new users | Pooled clients |
|---|---|---|---|---|---|
| FedPEAR (complete) | 0.710 ± 0.008 | | | | |
| − local norm and input adapter | 0.695 ± 0.011 | -0.015 ± 0.010 | 5 of 5 | -0.045 ± 0.025 | -0.009, P = 0.00158 |
| − personal classifier | 0.692 ± 0.005 | -0.018 ± 0.006 | 5 of 5 | -0.005 ± 0.011 | +0.022, P = 1.01e-06 |
| − device tiers (rank 8) | 0.704 ± 0.013 | -0.006 ± 0.008 | 4 of 5 | 0.005 ± 0.005 | -0.000, P = 0.92 |
| − prototype alignment | 0.699 ± 0.010 | -0.010 ± 0.007 | 4 of 5 | 0.013 ± 0.011 | +0.000, P = 0.86 |

### Participation (question 2)

| Method | q | Clients per round | Macro-F1 | +FT | Worst-10 % |
|---|---|---|---|---|---|
| FedPEAR | 0.05 | 5 | 0.670 | – | 0.335 |
| FedPEAR | 0.10 | 11 | 0.699 | – | 0.352 |
| FedPEAR | 0.20 | 21 | 0.697 | – | 0.342 |
| Full fine-tuning (V0) | 0.05 | 5 | 0.646 | 0.657 | 0.421 |
| Full fine-tuning (V0) | 0.10 | 11 | 0.682 | 0.693 | 0.441 |
| Full fine-tuning (V0) | 0.20 | 21 | 0.679 | 0.691 | 0.437 |

### Centralized LoRA (question 3) and new users

| Model | Macro-F1 | Worst-10 % | New users |
|---|---|---|---|
| Centralized LoRA (r = 8) | 0.692 | 0.473 | 0.624 |
| Centralized fine-tuning | 0.709 | 0.480 | 0.645 |
| FedPEAR (prototype rule for new users) | 0.697 | 0.342 | 0.570 |
| FedPEAR + federated global head (global head for new users) | 0.701 | 0.347 | 0.556 |

Server time per round (s): FedPEAR split 3 0.544, FedPEAR split 4 0.570, FedPEAR + global head 0.559, FedPEAR, FlexLoRA aggregation 0.535, FlexLoRA 0.555, Full fine-tuning split 3 0.243

## HARBox

### Matched personalization (reviewer point 1)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |
|---|---|---|---|---|---|---|---|
| FedPEAR | 0.879 | – | 0.531 | 0.775 | 0.811 | 41.90 | – |
| FedPEAR, full fine-tuning instead of LoRA | 0.880 | – | 0.503 | 0.791 | 42.05 | 42.05 | -0.001 [-0.010, +0.008], P = 0.997 |
| FedPEAR, frozen encoder (head only + local parts) | 0.825 | – | 0.427 | 0.630 | 0.272 | 0.272 | -0.062 [-0.081, -0.044], P = 5.45e-10 |
| FedBN | 0.870 | 0.874 | 0.487 | 0.782 | 42.06 | 42.06 | -0.006 [-0.018, +0.007], P = 0.369 |
| FedRep | 0.864 | – | 0.386 | 0.782 | 42.15 | 42.15 | -0.022 [-0.043, -0.006], P = 0.0912 |
| FedProto | 0.874 | – | 0.547 | – | 0.001 | 0.001 | -0.011 [-0.024, +0.004], P = 0.369 |
| Ditto (pretrained) | 0.882 | – | 0.554 | 0.772 | 42.15 | 42.15 | -0.005 [-0.021, +0.011], P = 0.947 |
| Full fine-tuning (V0) | 0.817 | 0.823 | 0.197 | 0.797 | 42.15 | 42.15 | -0.077 [-0.112, -0.047], P = 4.04e-08 |
| Head only (V1) | 0.736 | 0.761 | 0.232 | 0.707 | 0.272 | 0.272 | -0.144 [-0.179, -0.114], P = 2.31e-12 |
| Centralized fine-tuning | 0.857 | – | 0.403 | 0.779 | – | – | -0.034 [-0.054, -0.015], P = 0.000443 |
| Centralized + per-user norm, adapter, classifier | 0.876 | – | 0.474 | 0.794 | – | – | -0.006 [-0.022, +0.010], P = 0.441 |

### Federated LoRA baselines (point 2)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |
|---|---|---|---|---|---|---|---|
| FedPEAR (exact aggregation, tiers) | 0.879 | – | 0.531 | 0.775 | 0.811 | 41.90 | – |
| FedPEAR, approximate (FlexLoRA) aggregation | 0.878 | – | 0.512 | 0.770 | 0.811 | 0.811 | -0.003 [-0.012, +0.004], P = 0.954 |
| Federated LoRA, naive (V2) | 0.824 | 0.833 | 0.260 | 0.790 | 1.23 | 1.23 | -0.075 [-0.106, -0.048], P = 5.82e-07 |
| FedEx-LoRA (V3) | 0.828 | 0.831 | 0.234 | 0.788 | 1.23 | 42.31 | -0.074 [-0.104, -0.047], P = 1.93e-06 |
| LoRA, rank tiers, exact + SVD (V4) | 0.819 | 0.825 | 0.231 | 0.779 | 0.811 | 41.90 | -0.086 [-0.118, -0.057], P = 6.87e-08 |
| FlexLoRA (tiers, approximate) | 0.815 | 0.820 | 0.215 | 0.787 | 0.811 | 0.811 | -0.087 [-0.119, -0.058], P = 4.75e-09 |
| FedSA-LoRA (A shared, B local) | 0.879 | 0.882 | 0.547 | 0.610 | 1.04 | 1.04 | +0.003 [-0.009, +0.015], P = 0.954 |
| FFA-LoRA (A frozen, B shared) | 0.813 | 0.826 | 0.254 | 0.786 | 0.458 | 0.458 | -0.075 [-0.102, -0.050], P = 6.87e-08 |

### Communication-efficient baselines (point 6)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |
|---|---|---|---|---|---|---|---|
| FedPEAR | 0.879 | – | 0.531 | 0.775 | 0.811 | 41.90 | – |
| Full fine-tuning (V0) | 0.817 | 0.823 | 0.197 | 0.797 | 42.15 | 42.15 | -0.077 [-0.113, -0.047], P = 2.52e-08 |
| Full fine-tuning, 8-bit uplink | 0.815 | 0.821 | 0.212 | 0.791 | 10.81 | 42.15 | -0.081 [-0.113, -0.053], P = 4.51e-08 |
| Full fine-tuning, top-1 % uplink + error feedback | 0.826 | 0.833 | 0.208 | 0.785 | 1.20 | 42.15 | -0.076 [-0.109, -0.046], P = 2.55e-06 |
| Last encoder stage + heads | 0.751 | 0.775 | 0.224 | 0.728 | 10.77 | 10.77 | -0.131 [-0.165, -0.101], P = 2.08e-12 |
| Normalisation layers + heads | 0.772 | 0.793 | 0.184 | 0.760 | 0.365 | 0.365 | -0.109 [-0.144, -0.079], P = 4.81e-12 |
| Head only (V1) | 0.736 | 0.761 | 0.232 | 0.707 | 0.272 | 0.272 | -0.144 [-0.179, -0.114], P = 1.85e-12 |
| FFA-LoRA | 0.813 | 0.826 | 0.254 | 0.786 | 0.458 | 0.458 | -0.075 [-0.103, -0.050], P = 4.51e-08 |
| FedEx-LoRA (V3) | 0.828 | 0.831 | 0.234 | 0.788 | 1.23 | 42.31 | -0.074 [-0.105, -0.046], P = 1.29e-06 |

### Five user splits (point 5)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Δ vs FedPEAR (mean ± SD over splits) | Splits with Holm P < 0.05 | Pooled clients |
|---|---|---|---|---|---|---|---|
| Centralized fine-tuning | 0.851 ± 0.017 | – | 0.352 ± 0.076 | 0.827 ± 0.041 | -0.029 ± 0.017 | 3 of 5 | -0.029, P = 1.33e-10 (n = 420) |
| FedAvg (scratch) | 0.764 ± 0.027 | 0.776 ± 0.027 | 0.173 ± 0.039 | 0.753 ± 0.022 | -0.140 ± 0.035 | 5 of 5 | -0.140, P = 2.21e-47 (n = 420) |
| Full fine-tuning (V0) | 0.803 ± 0.017 | 0.810 ± 0.015 | 0.178 ± 0.051 | 0.817 ± 0.040 | -0.083 ± 0.012 | 5 of 5 | -0.083, P = 1.73e-33 (n = 420) |
| Head only (V1) | 0.729 ± 0.015 | 0.749 ± 0.014 | 0.211 ± 0.045 | 0.743 ± 0.051 | -0.141 ± 0.016 | 5 of 5 | -0.141, P = 8.33e-57 (n = 420) |
| FedEx-LoRA (V3) | 0.820 ± 0.012 | 0.824 ± 0.012 | 0.216 ± 0.043 | 0.821 ± 0.042 | -0.069 ± 0.013 | 5 of 5 | -0.069, P = 4.51e-19 (n = 420) |
| FedPEAR | 0.872 ± 0.012 | – | 0.446 ± 0.117 | 0.815 ± 0.036 | – | – | – |

| Ablation of FedPEAR | Macro-F1 | Δ macro-F1 (mean ± SD) | Lower than FedPEAR | Δ new users | Pooled clients |
|---|---|---|---|---|---|
| FedPEAR (complete) | 0.872 ± 0.012 | | | | |
| − local norm and input adapter | 0.838 ± 0.010 | -0.034 ± 0.009 | 5 of 5 | -0.058 ± 0.023 | -0.048, P = 3.05e-15 |
| − personal classifier | 0.868 ± 0.012 | -0.004 ± 0.002 | 5 of 5 | 0.002 ± 0.004 | -0.003, P = 0.0138 |
| − device tiers (rank 8) | 0.875 ± 0.010 | 0.004 ± 0.003 | 1 of 5 | -0.000 ± 0.006 | +0.005, P = 0.169 |
| − prototype alignment | 0.868 ± 0.012 | -0.004 ± 0.004 | 5 of 5 | -0.011 ± 0.005 | -0.002, P = 0.0313 |
| − training augmentation | 0.886 ± 0.008 | 0.014 ± 0.005 | 0 of 5 | -0.001 ± 0.005 | +0.018, P = 0.000463 |

### Participation (question 2)

| Method | q | Clients per round | Macro-F1 | +FT | Worst-10 % |
|---|---|---|---|---|---|
| FedPEAR | 0.05 | 4 | 0.839 | – | 0.327 |
| FedPEAR | 0.10 | 8 | 0.868 | – | 0.494 |
| FedPEAR | 0.20 | 17 | 0.879 | – | 0.531 |
| Full fine-tuning (V0) | 0.05 | 4 | 0.782 | 0.798 | 0.291 |
| Full fine-tuning (V0) | 0.10 | 8 | 0.825 | 0.835 | 0.222 |
| Full fine-tuning (V0) | 0.20 | 17 | 0.817 | 0.823 | 0.197 |

### Centralized LoRA (question 3) and new users

| Model | Macro-F1 | Worst-10 % | New users |
|---|---|---|---|
| Centralized LoRA (r = 8) | 0.854 | 0.336 | 0.784 |
| Centralized fine-tuning | 0.857 | 0.403 | 0.779 |
| FedPEAR (prototype rule for new users) | 0.879 | 0.531 | 0.775 |
| FedPEAR + federated global head (global head for new users) | 0.885 | 0.547 | 0.773 |

Server time per round (s): FedPEAR split 3 0.488, FedPEAR split 4 0.488, FedPEAR + global head 0.485, FedPEAR, FlexLoRA aggregation 0.500, FlexLoRA 0.487, Full fine-tuning split 3 0.203

## UCI HAR

### Matched personalization (reviewer point 1)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |
|---|---|---|---|---|---|---|---|
| FedPEAR | 0.954 | – | 0.845 | 0.849 | 0.759 | 41.85 | – |
| FedPEAR, full fine-tuning instead of LoRA | 0.941 | – | 0.789 | 0.821 | 42.06 | 42.06 | -0.017 [-0.036, +0.001], P = 0.263 |
| FedPEAR, frozen encoder (head only + local parts) | 0.917 | – | 0.795 | 0.713 | 0.272 | 0.272 | -0.043 [-0.065, -0.021], P = 0.0136 |
| FedBN | 0.940 | 0.944 | 0.832 | 0.952 | 42.06 | 42.06 | -0.011 [-0.027, +0.005], P = 0.682 |
| FedRep | 0.922 | – | 0.774 | 0.924 | 42.15 | 42.15 | -0.035 [-0.058, -0.012], P = 0.0603 |
| FedProto | 0.906 | – | 0.779 | – | 0.002 | 0.002 | -0.063 [-0.096, -0.033], P = 0.0116 |
| Ditto (pretrained) | 0.932 | – | 0.815 | 0.935 | 42.15 | 42.15 | -0.025 [-0.050, -0.003], P = 0.303 |
| Full fine-tuning (V0) | 0.922 | 0.926 | 0.685 | 0.963 | 42.15 | 42.15 | -0.034 [-0.073, +0.002], P = 0.682 |
| Head only (V1) | 0.673 | 0.732 | 0.557 | 0.705 | 0.272 | 0.272 | -0.236 [-0.278, -0.193], P = 9.54e-06 |
| Centralized fine-tuning | 0.896 | – | 0.720 | 0.934 | – | – | -0.071 [-0.116, -0.029], P = 0.0603 |
| Centralized + per-user norm, adapter, classifier | 0.956 | – | 0.856 | 0.946 | – | – | +0.004 [-0.011, +0.019], P = 0.778 |

### Federated LoRA baselines (point 2)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |
|---|---|---|---|---|---|---|---|
| FedPEAR (exact aggregation, tiers) | 0.954 | – | 0.845 | 0.849 | 0.759 | 41.85 | – |
| FedPEAR, approximate (FlexLoRA) aggregation | 0.939 | – | 0.790 | 0.832 | 0.759 | 0.758 | -0.021 [-0.036, -0.007], P = 0.0906 |
| Federated LoRA, naive (V2) | 0.902 | 0.908 | 0.712 | 0.952 | 1.23 | 1.23 | -0.063 [-0.105, -0.021], P = 0.0906 |
| FedEx-LoRA (V3) | 0.891 | 0.893 | 0.692 | 0.927 | 1.23 | 42.31 | -0.073 [-0.119, -0.028], P = 0.0906 |
| LoRA, rank tiers, exact + SVD (V4) | 0.893 | 0.910 | 0.686 | 0.949 | 0.759 | 41.85 | -0.054 [-0.100, -0.013], P = 0.105 |
| FlexLoRA (tiers, approximate) | 0.885 | 0.894 | 0.665 | 0.943 | 0.759 | 0.759 | -0.072 [-0.120, -0.027], P = 0.0906 |
| FedSA-LoRA (A shared, B local) | 0.934 | 0.932 | 0.770 | 0.258 | 1.04 | 1.04 | -0.042 [-0.079, -0.006], P = 0.121 |
| FFA-LoRA (A frozen, B shared) | 0.882 | 0.912 | 0.714 | 0.943 | 0.459 | 0.459 | -0.058 [-0.096, -0.020], P = 0.0906 |

### Communication-efficient baselines (point 6)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |
|---|---|---|---|---|---|---|---|
| FedPEAR | 0.954 | – | 0.845 | 0.849 | 0.759 | 41.85 | – |
| Full fine-tuning (V0) | 0.922 | 0.926 | 0.685 | 0.963 | 42.15 | 42.15 | -0.034 [-0.073, +0.002], P = 0.255 |
| Full fine-tuning, 8-bit uplink | 0.900 | 0.909 | 0.685 | 0.957 | 10.81 | 42.15 | -0.051 [-0.091, -0.015], P = 0.0706 |
| Full fine-tuning, top-1 % uplink + error feedback | 0.903 | 0.907 | 0.687 | 0.964 | 1.20 | 42.15 | -0.054 [-0.098, -0.014], P = 0.0706 |
| Last encoder stage + heads | 0.823 | 0.838 | 0.667 | 0.867 | 10.77 | 10.77 | -0.124 [-0.157, -0.091], P = 3.34e-05 |
| Normalisation layers + heads | 0.880 | 0.887 | 0.665 | 0.911 | 0.366 | 0.366 | -0.075 [-0.111, -0.040], P = 0.00669 |
| Head only (V1) | 0.673 | 0.732 | 0.557 | 0.705 | 0.272 | 0.272 | -0.236 [-0.276, -0.193], P = 7.63e-06 |
| FFA-LoRA | 0.882 | 0.912 | 0.714 | 0.943 | 0.459 | 0.459 | -0.058 [-0.096, -0.020], P = 0.0647 |
| FedEx-LoRA (V3) | 0.891 | 0.893 | 0.692 | 0.927 | 1.23 | 42.31 | -0.073 [-0.119, -0.028], P = 0.0647 |

### Cross-session evaluation (point 3)

| Method | Chronological split | Cross-session split | Δ vs FedPEAR (cross-session) |
|---|---|---|---|
| Centralized fine-tuning | 0.896 | 0.894 | -0.054 [-0.098, -0.010], P = 0.221 |
| FedAvg (scratch) | 0.917 | 0.903 | -0.055 [-0.101, -0.012], P = 0.221 |
| Full fine-tuning (V0) | 0.926 | 0.898 | -0.050 [-0.083, -0.016], P = 0.0541 |
| Head only (V1) | 0.732 | 0.734 | -0.214 [-0.253, -0.170], P = 2e-05 |
| FedEx-LoRA (V3) | 0.893 | 0.915 | -0.033 [-0.072, +0.003], P = 0.334 |
| FedBN | 0.944 | 0.927 | -0.009 [-0.019, -0.000], P = 0.235 |
| FedPEAR, full fine-tuning | 0.941 | 0.946 | +0.010 [-0.003, +0.025], P = 0.334 |
| FedPEAR | 0.954 | 0.937 | – |

Shared-classifier methods after +FT.

### Five user splits (point 5)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Δ vs FedPEAR (mean ± SD over splits) | Splits with Holm P < 0.05 | Pooled clients |
|---|---|---|---|---|---|---|---|
| Centralized fine-tuning | 0.921 ± 0.027 | – | 0.751 ± 0.028 | 0.933 ± 0.007 | -0.027 ± 0.043 | 2 of 5 | -0.027, P = 0.00553 (n = 105) |
| FedAvg (scratch) | 0.876 ± 0.045 | 0.894 ± 0.023 | 0.674 ± 0.033 | 0.936 ± 0.041 | -0.061 ± 0.019 | 1 of 5 | -0.061, P = 2.85e-07 (n = 105) |
| Full fine-tuning (V0) | 0.918 ± 0.015 | 0.925 ± 0.008 | 0.737 ± 0.032 | 0.947 ± 0.014 | -0.020 ± 0.020 | 0 of 5 | -0.020, P = 0.0479 (n = 105) |
| Head only (V1) | 0.733 ± 0.038 | 0.773 ± 0.023 | 0.638 ± 0.058 | 0.732 ± 0.030 | -0.173 ± 0.039 | 5 of 5 | -0.173, P = 3.05e-18 (n = 105) |
| FedEx-LoRA (V3) | 0.897 ± 0.015 | 0.905 ± 0.020 | 0.709 ± 0.023 | 0.925 ± 0.018 | -0.049 ± 0.025 | 2 of 5 | -0.049, P = 3.2e-06 (n = 105) |
| FedPEAR | 0.943 ± 0.012 | – | 0.808 ± 0.031 | 0.830 ± 0.014 | – | – | – |

| Ablation of FedPEAR | Macro-F1 | Δ macro-F1 (mean ± SD) | Lower than FedPEAR | Δ new users | Pooled clients |
|---|---|---|---|---|---|
| FedPEAR (complete) | 0.943 ± 0.012 | | | | |
| − local norm and input adapter | 0.894 ± 0.019 | -0.049 ± 0.027 | 5 of 5 | -0.051 ± 0.076 | -0.063, P = 1.12e-09 |
| − personal classifier | 0.944 ± 0.008 | 0.001 ± 0.012 | 3 of 5 | 0.005 ± 0.016 | +0.003, P = 0.498 |
| − device tiers (rank 8) | 0.940 ± 0.007 | -0.003 ± 0.009 | 3 of 5 | 0.022 ± 0.029 | -0.004, P = 0.221 |
| − prototype alignment | 0.939 ± 0.006 | -0.003 ± 0.006 | 3 of 5 | -0.017 ± 0.048 | -0.004, P = 0.255 |
| − training augmentation | 0.970 ± 0.005 | 0.027 ± 0.010 | 0 of 5 | 0.073 ± 0.022 | +0.031, P = 1.43e-05 |

### Participation (question 2)

| Method | q | Clients per round | Macro-F1 | +FT | Worst-10 % |
|---|---|---|---|---|---|
| FedPEAR | 0.05 | 1 | 0.947 | – | 0.788 |
| FedPEAR | 0.10 | 2 | 0.944 | – | 0.756 |
| FedPEAR | 0.20 | 4 | 0.954 | – | 0.845 |
| Full fine-tuning (V0) | 0.05 | 1 | 0.876 | 0.884 | 0.574 |
| Full fine-tuning (V0) | 0.10 | 2 | 0.937 | 0.925 | 0.756 |
| Full fine-tuning (V0) | 0.20 | 4 | 0.922 | 0.926 | 0.685 |

### Centralized LoRA (question 3) and new users

| Model | Macro-F1 | Worst-10 % | New users |
|---|---|---|---|
| Centralized LoRA (r = 8) | 0.892 | 0.706 | 0.932 |
| Centralized fine-tuning | 0.896 | 0.720 | 0.934 |
| FedPEAR (prototype rule for new users) | 0.954 | 0.845 | 0.849 |
| FedPEAR + federated global head (global head for new users) | 0.938 | 0.799 | 0.840 |

Server time per round (s): FedPEAR split 3 0.257, FedPEAR split 4 0.257, FedPEAR + global head 0.254, FedPEAR, FlexLoRA aggregation 0.246, FlexLoRA 0.245, Full fine-tuning split 3 0.051

## WISDM-W

### Matched personalization (reviewer point 1)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |
|---|---|---|---|---|---|---|---|
| FedPEAR | 0.958 | – | 0.876 | 0.694 | 0.828 | 41.91 | – |
| FedPEAR, full fine-tuning instead of LoRA | 0.959 | – | 0.893 | 0.736 | 42.06 | 42.06 | +0.002 [-0.009, +0.012], P = 0.992 |
| FedPEAR, frozen encoder (head only + local parts) | 0.929 | – | 0.799 | 0.602 | 0.274 | 0.274 | -0.031 [-0.046, -0.017], P = 0.00146 |
| FedBN | 0.943 | 0.943 | 0.828 | 0.783 | 42.06 | 42.06 | -0.017 [-0.031, -0.003], P = 0.126 |
| FedRep | 0.931 | – | 0.757 | 0.777 | 42.15 | 42.15 | -0.030 [-0.050, -0.013], P = 0.0105 |
| FedProto | 0.949 | – | 0.854 | – | 0.003 | 0.003 | -0.011 [-0.024, +0.002], P = 0.458 |
| Ditto (pretrained) | 0.938 | – | 0.808 | 0.757 | 42.15 | 42.15 | -0.022 [-0.038, -0.007], P = 0.0715 |
| Full fine-tuning (V0) | 0.872 | 0.879 | 0.459 | 0.764 | 42.15 | 42.15 | -0.091 [-0.146, -0.048], P = 6.3e-05 |
| Head only (V1) | 0.815 | 0.840 | 0.452 | 0.715 | 0.274 | 0.274 | -0.128 [-0.177, -0.089], P = 1.46e-09 |
| Centralized fine-tuning | 0.941 | – | 0.838 | 0.812 | – | – | -0.017 [-0.032, -0.002], P = 0.0504 |
| Centralized + per-user norm, adapter, classifier | 0.957 | – | 0.876 | 0.787 | – | – | -0.001 [-0.012, +0.011], P = 0.992 |

### Federated LoRA baselines (point 2)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |
|---|---|---|---|---|---|---|---|
| FedPEAR (exact aggregation, tiers) | 0.958 | – | 0.876 | 0.694 | 0.828 | 41.91 | – |
| FedPEAR, approximate (FlexLoRA) aggregation | 0.958 | – | 0.877 | 0.710 | 0.828 | 0.828 | -0.000 [-0.008, +0.008], P = 0.798 |
| Federated LoRA, naive (V2) | 0.866 | 0.885 | 0.513 | 0.748 | 1.23 | 1.23 | -0.084 [-0.131, -0.045], P = 9e-05 |
| FedEx-LoRA (V3) | 0.860 | 0.877 | 0.477 | 0.742 | 1.23 | 42.32 | -0.092 [-0.145, -0.051], P = 2.49e-05 |
| LoRA, rank tiers, exact + SVD (V4) | 0.861 | 0.882 | 0.505 | 0.765 | 0.828 | 41.92 | -0.086 [-0.136, -0.047], P = 9e-05 |
| FlexLoRA (tiers, approximate) | 0.858 | 0.877 | 0.502 | 0.753 | 0.828 | 0.828 | -0.092 [-0.140, -0.054], P = 2.5e-05 |
| FedSA-LoRA (A shared, B local) | 0.934 | 0.944 | 0.778 | 0.552 | 1.04 | 1.04 | -0.015 [-0.039, +0.002], P = 0.268 |
| FFA-LoRA (A frozen, B shared) | 0.867 | 0.886 | 0.525 | 0.745 | 0.460 | 0.460 | -0.083 [-0.130, -0.045], P = 9e-05 |

### Communication-efficient baselines (point 6)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Uplink | Downlink | Δ vs FedPEAR |
|---|---|---|---|---|---|---|---|
| FedPEAR | 0.958 | – | 0.876 | 0.694 | 0.828 | 41.91 | – |
| Full fine-tuning (V0) | 0.872 | 0.879 | 0.459 | 0.764 | 42.15 | 42.15 | -0.091 [-0.147, -0.047], P = 2.1e-05 |
| Full fine-tuning, 8-bit uplink | 0.853 | 0.865 | 0.487 | 0.766 | 10.81 | 42.15 | -0.106 [-0.156, -0.066], P = 7.34e-06 |
| Full fine-tuning, top-1 % uplink + error feedback | 0.862 | 0.874 | 0.436 | 0.778 | 1.20 | 42.15 | -0.102 [-0.157, -0.056], P = 2.1e-05 |
| Last encoder stage + heads | 0.848 | 0.870 | 0.493 | 0.754 | 10.78 | 10.78 | -0.099 [-0.148, -0.059], P = 1.09e-07 |
| Normalisation layers + heads | 0.849 | 0.876 | 0.476 | 0.742 | 0.367 | 0.367 | -0.093 [-0.147, -0.051], P = 1.32e-06 |
| Head only (V1) | 0.815 | 0.840 | 0.452 | 0.715 | 0.274 | 0.274 | -0.128 [-0.176, -0.089], P = 1.16e-09 |
| FFA-LoRA | 0.867 | 0.886 | 0.525 | 0.745 | 0.460 | 0.460 | -0.083 [-0.130, -0.044], P = 2.1e-05 |
| FedEx-LoRA (V3) | 0.860 | 0.877 | 0.477 | 0.742 | 1.23 | 42.32 | -0.092 [-0.143, -0.051], P = 1.43e-05 |

### Five user splits (point 5)

| Method | Macro-F1 | +FT | Worst-10 % | New users | Δ vs FedPEAR (mean ± SD over splits) | Splits with Holm P < 0.05 | Pooled clients |
|---|---|---|---|---|---|---|---|
| Centralized fine-tuning | 0.937 ± 0.009 | – | 0.829 ± 0.031 | 0.828 ± 0.053 | -0.024 ± 0.013 | 5 of 5 | -0.024, P = 3.7e-12 (n = 180) |
| FedAvg (scratch) | 0.658 ± 0.065 | 0.702 ± 0.053 | 0.281 ± 0.073 | 0.553 ± 0.024 | -0.288 ± 0.059 | 5 of 5 | -0.288, P = 2.73e-31 (n = 180) |
| Full fine-tuning (V0) | 0.866 ± 0.013 | 0.878 ± 0.011 | 0.443 ± 0.052 | 0.776 ± 0.067 | -0.094 ± 0.013 | 5 of 5 | -0.094, P = 3.24e-24 (n = 180) |
| Head only (V1) | 0.809 ± 0.011 | 0.842 ± 0.006 | 0.488 ± 0.059 | 0.751 ± 0.068 | -0.126 ± 0.010 | 5 of 5 | -0.126, P = 3.57e-31 (n = 180) |
| FedEx-LoRA (V3) | 0.854 ± 0.017 | 0.873 ± 0.017 | 0.476 ± 0.070 | 0.763 ± 0.078 | -0.098 ± 0.021 | 5 of 5 | -0.098, P = 1.09e-25 (n = 180) |
| FedPEAR | 0.959 ± 0.006 | – | 0.882 ± 0.007 | 0.730 ± 0.057 | – | – | – |

| Ablation of FedPEAR | Macro-F1 | Δ macro-F1 (mean ± SD) | Lower than FedPEAR | Δ new users | Pooled clients |
|---|---|---|---|---|---|
| FedPEAR (complete) | 0.959 ± 0.006 | | | | |
| − local norm and input adapter | 0.931 ± 0.011 | -0.028 ± 0.009 | 5 of 5 | -0.079 ± 0.055 | -0.032, P = 1.79e-13 |
| − personal classifier | 0.954 ± 0.005 | -0.005 ± 0.004 | 5 of 5 | -0.010 ± 0.010 | -0.006, P = 0.000724 |
| − device tiers (rank 8) | 0.959 ± 0.005 | 0.000 ± 0.005 | 2 of 5 | 0.023 ± 0.015 | +0.000, P = 0.798 |
| − prototype alignment | 0.956 ± 0.005 | -0.003 ± 0.005 | 4 of 5 | -0.002 ± 0.019 | -0.003, P = 0.123 |
| − training augmentation | 0.960 ± 0.005 | 0.000 ± 0.004 | 3 of 5 | -0.006 ± 0.013 | -0.001, P = 0.933 |

### Participation (question 2)

| Method | q | Clients per round | Macro-F1 | +FT | Worst-10 % |
|---|---|---|---|---|---|
| FedPEAR | 0.05 | 2 | 0.934 | – | 0.804 |
| FedPEAR | 0.10 | 4 | 0.951 | – | 0.841 |
| FedPEAR | 0.20 | 7 | 0.958 | – | 0.876 |
| Full fine-tuning (V0) | 0.05 | 2 | 0.814 | 0.834 | 0.428 |
| Full fine-tuning (V0) | 0.10 | 4 | 0.840 | 0.851 | 0.419 |
| Full fine-tuning (V0) | 0.20 | 7 | 0.872 | 0.879 | 0.459 |

### Centralized LoRA (question 3) and new users

| Model | Macro-F1 | Worst-10 % | New users |
|---|---|---|---|
| Centralized LoRA (r = 8) | 0.943 | 0.864 | 0.811 |
| Centralized fine-tuning | 0.941 | 0.838 | 0.812 |
| FedPEAR (prototype rule for new users) | 0.958 | 0.876 | 0.694 |
| FedPEAR + federated global head (global head for new users) | 0.962 | 0.896 | 0.711 |

Server time per round (s): FedPEAR split 3 0.304, FedPEAR split 4 0.302, FedPEAR + global head 0.304, FedPEAR, FlexLoRA aggregation 0.296, FlexLoRA 0.319, Full fine-tuning split 3 0.085

## Per-class F1 on CAPTURE-24 (Table 7, split 0; per window, after HMM in brackets)

| Method | bicycling | mixed | sit-stand | sleep | vehicle | walking |
|---|---|---|---|---|---|---|
| Centralized fine-tuning | 0.890 (0.944) | 0.574 (0.710) | 0.779 (0.894) | 0.925 (0.976) | 0.671 (0.839) | 0.416 (0.450) |
| Full fine-tuning | 0.893 (0.947) | 0.525 (0.631) | 0.713 (0.803) | 0.884 (0.929) | 0.664 (0.825) | 0.397 (0.415) |
| Full fine-tuning +FT | 0.890 (0.947) | 0.559 (0.671) | 0.725 (0.811) | 0.895 (0.935) | 0.667 (0.839) | 0.409 (0.415) |
| FedPEAR | 0.908 (0.866) | 0.549 (0.617) | 0.783 (0.838) | 0.917 (0.939) | 0.658 (0.682) | 0.366 (0.381) |
