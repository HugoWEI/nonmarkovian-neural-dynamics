| case | method | time J / P s | its J / P | solved J / P | full ‖Ly‖∞ J / P | mem J / P MiB | max Δ⟨n_k⟩ | max Δ eig ρ₀ | max |Δρ₀| | zeros J / P |
|---|---|---|---|---|---|---|---|---|---|---|
| number:1:2 | direct:none:sector | 0.113 / 0.0902 | 0 / 0 | True / True | 7.1e-16 / 1.1e-16 | 89 / 36 | 1.0e-15 | 1.3e-15 | 2.0e-15 | 32332 / 32332 |
| number:1:2 | gmres:bj:sector | 0.137 / 0.106 | 51 / 51 | True / True | 4.9e-14 / 4.9e-14 | 87 / 32 | 1.0e-14 | 3.6e-15 | 4.4e-14 | 32332 / 32332 |
| number:1:2 | gmres:bj:spectral | 0.163 / 0.15 | 51 / 51 | True / True | 5.0e-14 / 4.9e-14 | 79 / 32 | 1.6e-14 | 3.3e-15 | 3.7e-14 | 32332 / 32332 |
| number:1:2 | gmres:none:sector | 0.209 / 0.35 | 324 / 324 | True / True | 5.0e-13 / 4.8e-13 | 20 / 27 | 4.4e-14 | 5.5e-14 | 5.9e-14 | 32332 / 32332 |
| number:1:2 | gmres:none:spectral | 0.258 / 0.706 | 324 / 324 | True / True | 5.0e-13 / 4.9e-13 | 0 / 18 | 9.0e-15 | 1.2e-14 | 1.0e-14 | 32332 / 32332 |
| number:1:2 | gmres:twolevel:sector | 0.0654 / 0.0556 | 10 / 10 | True / True | 2.2e-14 / 2.2e-14 | 47 / 33 | 5.0e-16 | 3.6e-16 | 3.6e-16 | 32332 / 32332 |
| parity:1:2 | direct:none:sector | 49.4 / 2.1 | 0 / 0 | True / True | 1.6e-15 / 8.2e-16 | 1429 / 281 | 4.0e-15 | 4.5e-15 | 4.0e-15 | 17536 / 17536 |
| parity:1:2 | gmres:bj:sector | 2.26 / 2.42 | 455 / 451 | True / True | 2.5e-13 / 1.9e-13 | 355 / 259 | 1.2e-12 | 1.6e-12 | 5.4e-13 | 17536 / 17536 |
| parity:1:2 | gmres:bj:spectral | 1.06 / 1.77 | 454 / 456 | True / True | 2.4e-13 / 2.2e-13 | 431 / 263 | 4.5e-13 | 6.7e-13 | 4.8e-13 | 17536 / 17536 |
| parity:1:2 | gmres:none:sector | 2.46 / 2.52 | 689 / 689 | True / True | 2.8e-13 / 2.8e-13 | 144 / 257 | 1.9e-14 | 3.4e-14 | 1.8e-14 | 17536 / 17536 |
| parity:1:2 | gmres:none:spectral | 0.567 / 1.59 | 689 / 689 | True / True | 2.8e-13 / 2.8e-13 | 0 / 23 | 1.7e-14 | 2.9e-14 | 1.6e-14 | 17536 / 17536 |
| parity:1:2 | gmres:twolevel:sector | 0.492 / 0.385 | 10 / 10 | True / True | 9.4e-15 / 9.4e-15 | 456 / 258 | 5.0e-16 | 1.2e-15 | 1.4e-15 | 17536 / 17536 |
| parity:1:3 | gmres:bj:sector | 266 / 221 | 5000 / 5000 | False / False | 2.3e-06 / 2.0e-06 | 3242 / 2203 | 2.5e-06 | 5.9e-06 | 4.4e-06 | 89216 / 89216 |
| parity:1:3 | gmres:bj:spectral | 143 / 219 | 5000 / 5000 | False / False | 1.8e-06 / 1.8e-06 | 3240 / 2031 | 2.1e-06 | 3.7e-06 | 4.1e-06 | 89216 / 89216 |
| parity:1:3 | gmres:none:sector | 39.2 / 18.9 | 942 / 942 | True / True | 2.4e-13 / 2.4e-13 | 997 / 1189 | 1.1e-16 | 1.1e-16 | 9.0e-17 | 89216 / 89216 |
| parity:1:3 | gmres:none:spectral | 6.1 / 15.2 | 942 / 942 | True / True | 2.4e-13 / 2.4e-13 | 176 / 117 | 1.1e-16 | 4.2e-17 | 4.2e-17 | 89216 / 89216 |
| parity:1:3 | gmres:twolevel:sector | 7 / 4.58 | 8 / 8 | True / True | 4.1e-14 / 4.1e-14 | 5340 / 1901 | 3.4e-15 | 1.5e-15 | 2.3e-15 | 89216 / 89216 |
| anderson:5:4 | direct:none:sector | 2.34 / 8.08 | 0 / 0 | True / True | 1.8e-15 / 2.2e-16 | 962 / 730 | 2.9e-15 | 3.4e-15 | 9.8e-15 | 192980 / 192980 |
| anderson:5:4 | gmres:bj:sector | 0.291 / 0.43 | 38 / 38 | True / True | 1.3e-13 / 1.3e-13 | 209 / 128 | 6.7e-16 | 2.8e-16 | 6.7e-16 | 192980 / 192980 |
| anderson:5:4 | gmres:none:sector | 0.984 / 1.62 | 189 / 189 | True / True | 1.5e-13 / 1.5e-13 | 146 / 122 | 4.4e-15 | 1.0e-15 | 4.4e-15 | 192980 / 192980 |
| anderson:5:4 | gmres:twolevel:sector | 0.31 / 0.287 | 6 / 6 | True / True | 3.3e-14 / 3.3e-14 | 282 / 146 | 5.3e-14 | 3.4e-14 | 9.8e-14 | 192980 / 192980 |
| anderson:7:4 | direct:none:sector | 24 / 86.1 | 0 / 0 | True / True | 2.2e-14 / 1.7e-15 | 4333 / 3616 | 4.1e-14 | 3.6e-14 | 8.0e-14 | 619468 / 619468 |
| anderson:7:4 | gmres:bj:sector | 1.06 / 2.65 | 39 / 39 | True / True | 8.4e-14 / 8.4e-14 | 719 / 387 | 8.9e-16 | 6.1e-16 | 9.0e-16 | 619468 / 619468 |
| anderson:7:4 | gmres:none:sector | 3.86 / 15.9 | 199 / 199 | True / True | 2.4e-13 / 2.4e-13 | 367 / 310 | 1.1e-15 | 7.2e-16 | 1.3e-15 | 619468 / 619468 |
| anderson:7:4 | gmres:twolevel:sector | 0.759 / 0.943 | 6 / 6 | True / True | 7.6e-14 / 7.6e-14 | 1016 / 438 | 2.2e-14 | 2.1e-14 | 2.2e-14 | 619468 / 619468 |
