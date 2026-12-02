
### parity:1:2 [parity_1_2_laptop]  (35,072 unknowns, depth 2, d = 16)

| method | status | runs | total s | setup s | solve s | its | peak MiB | full res_inf | Δρ₀ vs ref | Δ all ADOs vs ref |
|---|---|---|---|---|---|---|---|---|---|---|
| full GMRES + BJ | **not converged** | 1 | 100 | 0.278 | 100 | 5000 | 296.3 | 4e-06 | 3.1e-05 | 3.1e-05 |
| reduced GMRES + BJ(S) | converged | 3 | 4.81 | 0.453 | 4.36 | 472 | 252.2 | 2.3e-13 | 1.4e-12 | 1.4e-12 |
| two-level (0,0) | converged | 3 | 0.472 | 0.406 | 0.0619 | 10 | 252.2 | 9.4e-15 | 3.2e-14 | 3.2e-14 |
| two-level (1,1) | converged | 3 | 1.25 | 1.15 | 0.108 | 5 | 297.3 | 1e-14 | 4.2e-14 | 4.2e-14 |
| two-level (2,2) | converged | 3 | 3.26 | 2.9 | 0.351 | 4 | 297.6 | 1.5e-16 | 4.6e-16 | 4.6e-16 |
| R2 refine m=0 | converged | 3 | 0.466 | 0.409 | 0.0535 | 10 | 252.2 | 3.6e-14 | 1.6e-13 | 1.6e-13 |
| R2 refine m=1 | converged | 3 | 1.27 | 1.19 | 0.0782 | 5 | 297.3 | 4.2e-14 | 1e-13 | 1e-13 |
| R2 refine m=2 (ref) | converged | 3 | 3.2 | 3.05 | 0.263 | 4 | 297.6 | 1.4e-16 | 0 | 0 |

### parity:1:3 [parity_1_3_laptop]  (178,432 unknowns, depth 3, d = 16)

| method | status | runs | total s | setup s | solve s | its | peak MiB | full res_inf | Δρ₀ vs ref | Δ all ADOs vs ref |
|---|---|---|---|---|---|---|---|---|---|---|
| full GMRES + BJ | **not converged** | 1 | 528 | 1.48 | 526 | 5000 | 1486 | 4.8e-06 | – | – |
| reduced GMRES + BJ(S) | **not converged** | 1 | 223 | 5.08 | 218 | 5000 | 2211 | 2.2e-06 | – | – |
| two-level (0,0) | converged | 2 | 7.95 | 7.06 | 0.89 | 8 | 1903 | 4.1e-14 | – | – |
| two-level (1,1) | converged | 1 | 58.6 | 57.7 | 0.897 | 4 | 4681 | 5.4e-14 | – | – |
| two-level (2,2) | converged | 1 | 365 | 364 | 1.22 | 3 | 6969 | 2.4e-15 | – | – |
| R2 refine m=0 | converged | 1 | 8 | 7.43 | 0.573 | 8 | 1903 | 4.7e-14 | – | – |
| R2 refine m=1 | converged | 1 | 59.5 | 58.4 | 1.08 | 4 | 4681 | 5.4e-14 | – | – |
| R2 refine m=2 | converged | 1 | 365 | 364 | 0.824 | 3 | 6969 | 2.9e-15 | – | – |

### parity:1:3 [parity_1_3_laptop_fast]  (178,432 unknowns, depth 3, d = 16)

| method | status | runs | total s | setup s | solve s | its | peak MiB | full res_inf | Δρ₀ vs ref | Δ all ADOs vs ref |
|---|---|---|---|---|---|---|---|---|---|---|
| two-level (0,0) (ref) | converged | 3 | 9.08 | 8.14 | 0.858 | 8 | 1904 | 4.1e-14 | 0 | 0 |
| R2 refine m=0 | converged | 3 | 8.95 | 8.23 | 0.662 | 8 | 1904 | 4.7e-14 | 4.8e-13 | 4.8e-13 |
| two-level (1,1) | converged | 3 | 75.9 | 74.8 | 1.12 | 4 | 4681 | 5.4e-14 | 7.1e-13 | 7.1e-13 |
| R2 refine m=1 | converged | 3 | 77.2 | 76.4 | 0.787 | 4 | 4681 | 5.4e-14 | 5.6e-13 | 5.6e-13 |

### bosonic:0.1:5 [bosonic_0.1_5_laptop]  (32,256 unknowns, depth 5, d = 16)

| method | status | runs | total s | setup s | solve s | its | peak MiB | full res_inf | Δρ₀ vs ref | Δ all ADOs vs ref |
|---|---|---|---|---|---|---|---|---|---|---|
| full GMRES + BJ | **not converged** | 1 | 184 | 1.04 | 183 | 5000 | 1129 | 0.054 | 0.64 | 0.64 |
| reduced GMRES + BJ(S) | **not converged** | 1 | 74.9 | 1.44 | 73.5 | 5000 | 894.7 | 0.048 | 0.64 | 0.64 |
| two-level (0,0) | converged | 3 | 36.8 | 35.8 | 1.01 | 7 | 1516 | 1.4e-14 | 7.3e-14 | 7.3e-14 |
| two-level (1,1) | converged | 3 | 97.9 | 96.9 | 1.32 | 4 | 2715 | 3.3e-15 | 9.8e-15 | 9.8e-15 |
| two-level (2,2) | converged | 3 | 175 | 173 | 1.34 | 3 | 3523 | 6.1e-15 | 9.6e-15 | 9.6e-15 |
| R2 refine m=0 | converged | 3 | 37.6 | 36.8 | 0.839 | 7 | 1517 | 2e-14 | 1.3e-13 | 1.3e-13 |
| R2 refine m=1 | converged | 3 | 97.6 | 96.9 | 0.694 | 4 | 2715 | 1.2e-15 | 1.6e-14 | 1.6e-14 |
| R2 refine m=2 (ref) | converged | 3 | 180 | 180 | 0.68 | 3 | 3522 | 1.9e-16 | 0 | 0 |

### bosonic:0.5:5 [bosonic_0.5_5_laptop]  (32,256 unknowns, depth 5, d = 16)

| method | status | runs | total s | setup s | solve s | its | peak MiB | full res_inf | Δρ₀ vs ref | Δ all ADOs vs ref |
|---|---|---|---|---|---|---|---|---|---|---|
| full GMRES + BJ | **not converged** | 1 | 182 | 1.01 | 181 | 5000 | 1129 | 0.23 | 0.88 | 0.88 |
| reduced GMRES + BJ(S) | **not converged** | 1 | 76 | 1.5 | 74.5 | 5000 | 894.9 | 0.23 | 0.88 | 0.88 |
| two-level (0,0) | converged | 3 | 39.9 | 37.6 | 2.31 | 15 | 1545 | 2.3e-14 | 5.2e-14 | 5.2e-14 |
| two-level (1,1) | converged | 3 | 126 | 124 | 2.46 | 8 | 2896 | 7.3e-14 | 1.1e-13 | 1.1e-13 |
| two-level (2,2) (ref) | converged | 3 | 216 | 214 | 2.53 | 6 | 3773 | 1.4e-14 | 0 | 0 |
| R2 refine m=0 | converged | 3 | 40.9 | 39.1 | 1.82 | 15 | 1545 | 1.5e-13 | 5.3e-14 | 5.7e-14 |
| R2 refine m=1 | converged | 3 | 121 | 119 | 1.66 | 9 | 2895 | 6.1e-14 | 3.7e-14 | 3.7e-14 |
| R2 refine m=2 | converged | 3 | 210 | 209 | 1.41 | 6 | 3773 | 6.5e-14 | 9e-14 | 9.1e-14 |

### anderson:5:4 [anderson_5_4_laptop]  (207,216 unknowns, depth 4, d = 4)

| method | status | runs | total s | setup s | solve s | its | peak MiB | full res_inf | Δρ₀ vs ref | Δ all ADOs vs ref |
|---|---|---|---|---|---|---|---|---|---|---|
| full GMRES + BJ | converged | 3 | 1.9 | 0.519 | 1.38 | 40 | 202.8 | 1e-13 | 3.4e-12 | 3.4e-12 |
| reduced GMRES + BJ(S) | converged | 3 | 0.551 | 0.298 | 0.256 | 38 | 137.9 | 1.3e-13 | 4.5e-12 | 4.5e-12 |
| two-level (0,0) | converged | 3 | 0.388 | 0.329 | 0.0596 | 6 | 154.3 | 3.3e-14 | 1.6e-12 | 1.6e-12 |
| two-level (1,1) | converged | 3 | 0.562 | 0.462 | 0.0992 | 4 | 232.3 | 2.1e-16 | 1.3e-13 | 1.3e-13 |
| two-level (2,2) | converged | 3 | 1.02 | 0.895 | 0.122 | 3 | 471.9 | 2.7e-16 | 2.1e-14 | 2.1e-14 |
| R2 refine m=0 | converged | 3 | 0.372 | 0.322 | 0.0529 | 7 | 151.8 | 5.2e-14 | 1.7e-12 | 1.7e-12 |
| R2 refine m=1 | converged | 3 | 0.503 | 0.443 | 0.0608 | 4 | 232.7 | 1.8e-15 | 1.7e-13 | 1.7e-13 |
| R2 refine m=2 (ref) | converged | 3 | 0.992 | 0.907 | 0.0763 | 3 | 472.1 | 1.3e-16 | 0 | 0 |

### anderson:7:4 [anderson_7_4_laptop]  (663,184 unknowns, depth 4, d = 4)

| method | status | runs | total s | setup s | solve s | its | peak MiB | full res_inf | Δρ₀ vs ref | Δ all ADOs vs ref |
|---|---|---|---|---|---|---|---|---|---|---|
| full GMRES + BJ | converged | 3 | 11.2 | 1.6 | 9.57 | 41 | 657.1 | 6.7e-14 | 1.2e-12 | 1.2e-12 |
| reduced GMRES + BJ(S) | converged | 3 | 2.5 | 0.919 | 1.58 | 39 | 424.1 | 8.4e-14 | 2.8e-12 | 2.8e-12 |
| two-level (0,0) | converged | 3 | 1.28 | 1.1 | 0.181 | 6 | 467 | 7.6e-14 | 1.4e-12 | 1.4e-12 |
| two-level (1,1) | converged | 3 | 2.5 | 1.92 | 0.588 | 4 | 733.1 | 4.8e-16 | 9.9e-14 | 9.9e-14 |
| two-level (2,2) | converged | 3 | 6.49 | 5.61 | 0.876 | 3 | 1769 | 9.3e-16 | 5.2e-14 | 5.2e-14 |
| R2 refine m=0 | converged | 3 | 1.18 | 1.03 | 0.155 | 7 | 466.8 | 1.2e-13 | 1.6e-12 | 1.6e-12 |
| R2 refine m=1 | converged | 3 | 1.8 | 1.47 | 0.351 | 4 | 733.6 | 4.7e-15 | 1.7e-13 | 1.7e-13 |
| R2 refine m=2 (ref) | converged | 3 | 6.26 | 5.74 | 0.516 | 3 | 1769 | 3.4e-16 | 0 | 0 |

### anderson:7:4 [anderson_7_4_laptop_solo]  (663,184 unknowns, depth 4, d = 4)

| method | status | runs | total s | setup s | solve s | its | peak MiB | full res_inf | Δρ₀ vs ref | Δ all ADOs vs ref |
|---|---|---|---|---|---|---|---|---|---|---|
| full GMRES + BJ | converged | 3 | 5.76 | 1.6 | 4.08 | 41 | 657.1 | 6.7e-14 | 1.2e-12 | 1.2e-12 |
| reduced GMRES + BJ(S) | converged | 3 | 1.71 | 0.824 | 0.897 | 39 | 424 | 8.4e-14 | 2.8e-12 | 2.8e-12 |
| two-level (0,0) | converged | 3 | 1.17 | 1.01 | 0.165 | 6 | 466.6 | 7.6e-14 | 1.4e-12 | 1.4e-12 |
| two-level (1,1) | converged | 3 | 1.71 | 1.42 | 0.289 | 4 | 732.5 | 4.8e-16 | 9.9e-14 | 9.9e-14 |
| two-level (2,2) | converged | 3 | 3.74 | 3.38 | 0.37 | 3 | 1769 | 9.3e-16 | 5.2e-14 | 5.2e-14 |
| R2 refine m=0 | converged | 3 | 1.17 | 1.01 | 0.153 | 7 | 466.6 | 1.2e-13 | 1.6e-12 | 1.6e-12 |
| R2 refine m=1 | converged | 3 | 1.62 | 1.42 | 0.193 | 4 | 733.8 | 4.7e-15 | 1.7e-13 | 1.7e-13 |
| R2 refine m=2 (ref) | converged | 3 | 3.65 | 3.42 | 0.229 | 3 | 1770 | 3.4e-16 | 0 | 0 |
