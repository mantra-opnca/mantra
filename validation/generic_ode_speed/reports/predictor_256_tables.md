| case | start | arm | wall s | iterations | converged | mode iterations | objective vs arm without predictor | parameter deviation vs arm without predictor |
|---|---|---|---|---|---|---|---|---|
| dose_rate_mixed | 0 | exact | 0.13 | 26 | True | 1210 |  |  |
| dose_rate_mixed | 0 | exact+pred | 0.10 | 26 | True | 959 | 6.8e-14 | 1.1e-11 |
| dose_rate_mixed | 0 | adaptive | 0.13 | 26 | True | 1238 |  |  |
| dose_rate_mixed | 0 | adaptive+pred | 0.10 | 26 | True | 934 | 6.8e-14 | 1.1e-11 |
| dose_rate_mixed | 2 | exact | 0.10 | 43 | True | 1060 |  |  |
| dose_rate_mixed | 2 | exact+pred | 0.12 | 43 | True | 1184 | 1.6e-12 | 6.0e-08 |
| dose_rate_mixed | 2 | adaptive | 0.10 | 43 | True | 1060 |  |  |
| dose_rate_mixed | 2 | adaptive+pred | 0.11 | 43 | True | 1184 | 1.6e-12 | 6.0e-08 |
| mm_oral_ode | 0 | exact | 7.37 | 21 | True | 2513 |  |  |
| mm_oral_ode | 0 | exact+pred | 6.89 | 21 | True | 1896 | 4.2e-11 | 5.7e-08 |
| mm_oral_ode | 0 | adaptive | 4.24 | 21 | True | 2528 |  |  |
| mm_oral_ode | 0 | adaptive+pred | 3.79 | 21 | True | 1894 | 7.3e-12 | 1.9e-08 |
| mm_oral_ode | 2 | exact | 7.43 | 22 | True | 2603 |  |  |
| mm_oral_ode | 2 | exact+pred | 6.92 | 22 | True | 1953 | 7.4e-12 | 5.2e-10 |
| mm_oral_ode | 2 | adaptive | 4.29 | 22 | True | 2613 |  |  |
| mm_oral_ode | 2 | adaptive+pred | 3.82 | 22 | True | 1966 | 2.5e-11 | 1.0e-07 |
| mm_oral_ode_default_solver | 0 | exact | 7.42 | 21 | True | 2513 |  |  |
| mm_oral_ode_default_solver | 0 | exact+pred | 6.95 | 21 | True | 1896 | 4.2e-11 | 5.7e-08 |
| mm_oral_ode_default_solver | 0 | adaptive | 4.31 | 21 | True | 2528 |  |  |
| mm_oral_ode_default_solver | 0 | adaptive+pred | 3.83 | 21 | True | 1894 | 7.3e-12 | 1.9e-08 |
| mm_oral_ode_default_solver | 2 | exact | 7.43 | 22 | True | 2603 |  |  |
| mm_oral_ode_default_solver | 2 | exact+pred | 6.97 | 22 | True | 1953 | 7.4e-12 | 5.2e-10 |
| mm_oral_ode_default_solver | 2 | adaptive | 4.33 | 22 | True | 2613 |  |  |
| mm_oral_ode_default_solver | 2 | adaptive+pred | 3.85 | 22 | True | 1966 | 2.5e-11 | 1.0e-07 |
| one_cpt_infusion | 0 | exact | 0.19 | 24 | True | 1896 |  |  |
| one_cpt_infusion | 0 | exact+pred | 0.22 | 24 | True | 2116 | 9.0e-13 | 4.7e-09 |
| one_cpt_infusion | 0 | adaptive | 0.17 | 24 | True | 1896 |  |  |
| one_cpt_infusion | 0 | adaptive+pred | 0.21 | 24 | True | 2116 | 9.0e-13 | 4.7e-09 |
| one_cpt_infusion | 2 | exact | 1.67 | 200 | True | 17769 |  |  |
| one_cpt_infusion | 2 | exact+pred | 2.32 | 233 | True | 23017 | 6.4e-13 | 6.0e-08 |
| one_cpt_infusion | 2 | adaptive | 1.09 | 152 | True | 12938 |  |  |
| one_cpt_infusion | 2 | adaptive+pred | 1.92 | 221 | True | 19779 | 5.7e-12 | 7.2e-07 |
| one_cpt_iv_bolus | 0 | exact | 0.09 | 20 | True | 1036 |  |  |
| one_cpt_iv_bolus | 0 | exact+pred | 0.10 | 20 | True | 941 | 8.5e-15 | 3.0e-12 |
| one_cpt_iv_bolus | 0 | adaptive | 0.07 | 22 | True | 1088 |  |  |
| one_cpt_iv_bolus | 0 | adaptive+pred | 0.08 | 22 | True | 977 | 4.9e-11 | 3.1e-08 |
| one_cpt_iv_bolus | 2 | exact | 0.10 | 22 | True | 1292 |  |  |
| one_cpt_iv_bolus | 2 | exact+pred | 0.09 | 22 | True | 1027 | 2.9e-12 | 4.2e-10 |
| one_cpt_iv_bolus | 2 | adaptive | 0.07 | 20 | True | 1197 |  |  |
| one_cpt_iv_bolus | 2 | adaptive+pred | 0.07 | 20 | True | 949 | 3.4e-11 | 5.6e-08 |
| oral_with_lagtime | 0 | exact | Error: numerical failure: subject 10 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this f | | | | | |
| oral_with_lagtime | 0 | exact+pred | Error: numerical failure: subject 10 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this f | | | | | |
| oral_with_lagtime | 0 | adaptive | Error: numerical failure: subject 10 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this f | | | | | |
| oral_with_lagtime | 0 | adaptive+pred | Error: numerical failure: subject 10 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this f | | | | | |
| oral_with_lagtime | 2 | exact | 4.53 | 300 | False | 10927 |  |  |
| oral_with_lagtime | 2 | exact+pred | 0.89 | 104 | False | 8501 | 3.6e-02 | 9.4e-06 |
| oral_with_lagtime | 2 | adaptive | 4.31 | 300 | False | 10888 |  |  |
| oral_with_lagtime | 2 | adaptive+pred | 1.01 | 124 | False | 8836 | 3.2e-02 | 3.3e-06 |
| oral_with_lagtime_additive | 0 | exact | 0.18 | 9 | True | 634 |  |  |
| oral_with_lagtime_additive | 0 | exact+pred | 0.18 | 9 | True | 533 | 3.5e-09 | 2.4e-08 |
| oral_with_lagtime_additive | 0 | adaptive | 0.16 | 11 | True | 700 |  |  |
| oral_with_lagtime_additive | 0 | adaptive+pred | 0.16 | 11 | True | 605 | 1.0e-09 | 1.6e-09 |
| oral_with_lagtime_additive | 2 | exact | 0.24 | 12 | True | 753 |  |  |
| oral_with_lagtime_additive | 2 | exact+pred | 0.64 | 79 | False | 1492 | 2.7e-03 | 4.9e-02 |
| oral_with_lagtime_additive | 2 | adaptive | 0.21 | 13 | True | 784 |  |  |
| oral_with_lagtime_additive | 2 | adaptive+pred | 0.25 | 17 | True | 793 | 1.4e-08 | 3.1e-07 |
| pkpd_two_endpoint | 0 | exact | 0.16 | 4 | True | 416 |  |  |
| pkpd_two_endpoint | 0 | exact+pred | 0.15 | 4 | True | 387 | 1.2e-08 | 4.9e-08 |
| pkpd_two_endpoint | 0 | adaptive | 0.20 | 6 | True | 494 |  |  |
| pkpd_two_endpoint | 0 | adaptive+pred | 0.19 | 6 | True | 445 | 3.9e-11 | 1.3e-07 |
| pkpd_two_endpoint | 2 | exact | 0.29 | 9 | True | 619 |  |  |
| pkpd_two_endpoint | 2 | exact+pred | 0.28 | 9 | True | 562 | 6.7e-11 | 1.8e-09 |
| pkpd_two_endpoint | 2 | adaptive | 0.31 | 11 | True | 691 |  |  |
| pkpd_two_endpoint | 2 | adaptive+pred | 0.29 | 11 | True | 621 | 1.4e-08 | 4.3e-08 |
| reset_iv_washout | 0 | exact | 0.03 | 8 | True | 314 |  |  |
| reset_iv_washout | 0 | exact+pred | 0.03 | 8 | True | 271 | 3.4e-11 | 8.3e-10 |
| reset_iv_washout | 0 | adaptive | 0.03 | 9 | True | 352 |  |  |
| reset_iv_washout | 0 | adaptive+pred | 0.02 | 9 | True | 279 | 1.7e-11 | 4.1e-08 |
| reset_iv_washout | 2 | exact | 0.07 | 15 | True | 746 |  |  |
| reset_iv_washout | 2 | exact+pred | 0.04 | 15 | True | 406 | 6.6e-11 | 6.8e-07 |
| reset_iv_washout | 2 | adaptive | 0.07 | 15 | True | 746 |  |  |
| reset_iv_washout | 2 | adaptive+pred | 0.04 | 15 | True | 406 | 6.6e-11 | 6.8e-07 |
| ss_oral_q24_prehistory | 0 | exact | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory | 0 | exact+pred | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory | 0 | adaptive | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory | 0 | adaptive+pred | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory | 2 | exact | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory | 2 | exact+pred | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory | 2 | adaptive | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory | 2 | adaptive+pred | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory_upstream_init | 0 | exact | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory_upstream_init | 0 | exact+pred | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory_upstream_init | 0 | adaptive | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory_upstream_init | 0 | adaptive+pred | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory_upstream_init | 2 | exact | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory_upstream_init | 2 | exact+pred | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory_upstream_init | 2 | adaptive | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| ss_oral_q24_prehistory_upstream_init | 2 | adaptive+pred | Error: validation error: Omega has 6 free log-Cholesky coordinates (eta dimension 3) but the population has only 4 subjects; population Omega/residual estimatio | | | | | |
| three_cpt_iv | 0 | exact | Error: validation error: Omega has 21 free log-Cholesky coordinates (eta dimension 6) but the population has only 15 subjects; population Omega/residual estimat | | | | | |
| three_cpt_iv | 0 | exact+pred | Error: validation error: Omega has 21 free log-Cholesky coordinates (eta dimension 6) but the population has only 15 subjects; population Omega/residual estimat | | | | | |
| three_cpt_iv | 0 | adaptive | Error: validation error: Omega has 21 free log-Cholesky coordinates (eta dimension 6) but the population has only 15 subjects; population Omega/residual estimat | | | | | |
| three_cpt_iv | 0 | adaptive+pred | Error: validation error: Omega has 21 free log-Cholesky coordinates (eta dimension 6) but the population has only 15 subjects; population Omega/residual estimat | | | | | |
| three_cpt_iv | 2 | exact | Error: validation error: Omega has 21 free log-Cholesky coordinates (eta dimension 6) but the population has only 15 subjects; population Omega/residual estimat | | | | | |
| three_cpt_iv | 2 | exact+pred | Error: validation error: Omega has 21 free log-Cholesky coordinates (eta dimension 6) but the population has only 15 subjects; population Omega/residual estimat | | | | | |
| three_cpt_iv | 2 | adaptive | Error: validation error: Omega has 21 free log-Cholesky coordinates (eta dimension 6) but the population has only 15 subjects; population Omega/residual estimat | | | | | |
| three_cpt_iv | 2 | adaptive+pred | Error: validation error: Omega has 21 free log-Cholesky coordinates (eta dimension 6) but the population has only 15 subjects; population Omega/residual estimat | | | | | |
| tier0_random_slope | 0 | exact | 0.02 | 5 | True | 152 |  |  |
| tier0_random_slope | 0 | exact+pred | 0.02 | 5 | True | 144 | 6.4e-16 | 2.4e-14 |
| tier0_random_slope | 0 | adaptive | 0.02 | 5 | True | 152 |  |  |
| tier0_random_slope | 0 | adaptive+pred | 0.02 | 5 | True | 144 | 1.3e-15 | 6.3e-15 |
| tier0_random_slope | 2 | exact | 0.04 | 10 | True | 232 |  |  |
| tier0_random_slope | 2 | exact+pred | 0.04 | 10 | True | 216 | 7.7e-13 | 6.5e-07 |
| tier0_random_slope | 2 | adaptive | 0.03 | 9 | True | 216 |  |  |
| tier0_random_slope | 2 | adaptive+pred | 0.04 | 9 | True | 208 | 4.8e-16 | 3.6e-15 |
| two_cpt_iv | 0 | exact | 2.87 | 20 | True | 1785 |  |  |
| two_cpt_iv | 0 | exact+pred | 3.00 | 20 | True | 1845 | 1.9e-12 | 2.4e-07 |
| two_cpt_iv | 0 | adaptive | 0.81 | 21 | True | 1900 |  |  |
| two_cpt_iv | 0 | adaptive+pred | 0.92 | 21 | True | 1906 | 8.1e-13 | 2.6e-07 |
| two_cpt_iv | 2 | exact | 3.49 | 25 | True | 2217 |  |  |
| two_cpt_iv | 2 | exact+pred | 3.42 | 25 | True | 1743 | 2.9e-12 | 5.4e-08 |
| two_cpt_iv | 2 | adaptive | 1.02 | 25 | True | 2365 |  |  |
| two_cpt_iv | 2 | adaptive+pred | 0.95 | 25 | True | 1831 | 1.1e-12 | 4.5e-08 |
| two_cpt_oral_cov | 0 | exact | 15.05 | 15 | True | 3210 |  |  |
| two_cpt_oral_cov | 0 | exact+pred | 14.86 | 15 | True | 2549 | 1.2e-12 | 7.0e-07 |
| two_cpt_oral_cov | 0 | adaptive | 11.16 | 17 | True | 3432 |  |  |
| two_cpt_oral_cov | 0 | adaptive+pred | 11.00 | 17 | True | 2661 | 2.4e-10 | 1.8e-07 |
| two_cpt_oral_cov | 2 | exact | 24.00 | 25 | True | 4767 |  |  |
| two_cpt_oral_cov | 2 | exact+pred | 23.76 | 25 | True | 3687 | 1.3e-11 | 9.9e-08 |
| two_cpt_oral_cov | 2 | adaptive | 19.88 | 25 | True | 4767 |  |  |
| two_cpt_oral_cov | 2 | adaptive+pred | 19.86 | 25 | True | 3687 | 1.3e-11 | 9.9e-08 |
| warfarin_addl | 0 | exact | 0.20 | 13 | True | 815 |  |  |
| warfarin_addl | 0 | exact+pred | 0.23 | 13 | True | 809 | 5.4e-12 | 5.0e-10 |
| warfarin_addl | 0 | adaptive | 0.17 | 23 | True | 1037 |  |  |
| warfarin_addl | 0 | adaptive+pred | 0.15 | 15 | True | 855 | 1.2e-11 | 6.6e-07 |
| warfarin_addl | 2 | exact | 0.17 | 10 | True | 692 |  |  |
| warfarin_addl | 2 | exact+pred | 0.17 | 10 | True | 599 | 9.5e-10 | 4.6e-08 |
| warfarin_addl | 2 | adaptive | 0.12 | 12 | True | 755 |  |  |
| warfarin_addl | 2 | adaptive+pred | 0.12 | 12 | True | 648 | 1.7e-11 | 6.3e-10 |
| warfarin_block_omega_laplace | 0 | exact | 0.34 | 28 | True | 1634 |  |  |
| warfarin_block_omega_laplace | 0 | exact+pred | 0.40 | 28 | True | 1627 | 1.1e-12 | 6.4e-08 |
| warfarin_block_omega_laplace | 0 | adaptive | 0.20 | 24 | True | 1744 |  |  |
| warfarin_block_omega_laplace | 0 | adaptive+pred | 0.17 | 24 | True | 1226 | 6.9e-11 | 1.6e-06 |
| warfarin_block_omega_laplace | 2 | exact | 0.60 | 41 | True | 3057 |  |  |
| warfarin_block_omega_laplace | 2 | exact+pred | 0.56 | 40 | True | 2278 | 1.7e-11 | 8.0e-06 |
| warfarin_block_omega_laplace | 2 | adaptive | 0.33 | 39 | True | 2893 |  |  |
| warfarin_block_omega_laplace | 2 | adaptive+pred | 0.51 | 39 | True | 3514 | 4.7e-11 | 1.2e-06 |
| warfarin_bloq | 0 | exact | 0.46 | 31 | True | 2322 |  |  |
| warfarin_bloq | 0 | exact+pred | 0.53 | 31 | True | 2461 | 5.4e-12 | 1.2e-07 |
| warfarin_bloq | 0 | adaptive | 0.21 | 26 | True | 1784 |  |  |
| warfarin_bloq | 0 | adaptive+pred | 0.28 | 26 | True | 1983 | 2.7e-10 | 2.0e-07 |
| warfarin_bloq | 2 | exact | 0.61 | 40 | True | 3025 |  |  |
| warfarin_bloq | 2 | exact+pred | 0.63 | 40 | True | 2675 | 2.9e-11 | 2.1e-08 |
| warfarin_bloq | 2 | adaptive | 0.34 | 36 | True | 2938 |  |  |
| warfarin_bloq | 2 | adaptive+pred | 0.36 | 36 | True | 2594 | 9.0e-10 | 2.4e-07 |
| warfarin_bloq_f25 | 0 | exact | 0.40 | 27 | True | 2073 |  |  |
| warfarin_bloq_f25 | 0 | exact+pred | 0.40 | 27 | True | 1795 | 2.1e-10 | 4.4e-08 |
| warfarin_bloq_f25 | 0 | adaptive | 0.27 | 29 | True | 2295 |  |  |
| warfarin_bloq_f25 | 0 | adaptive+pred | 0.38 | 29 | True | 2674 | 1.6e-09 | 6.6e-08 |
| warfarin_bloq_f25 | 2 | exact | 0.49 | 40 | True | 2296 |  |  |
| warfarin_bloq_f25 | 2 | exact+pred | 0.56 | 41 | True | 2288 | 2.5e-09 | 8.9e-06 |
| warfarin_bloq_f25 | 2 | adaptive | 0.29 | 43 | True | 2614 |  |  |
| warfarin_bloq_f25 | 2 | adaptive+pred | 0.45 | 43 | True | 3165 | 4.0e-11 | 2.3e-06 |
| warfarin_bloq_f40 | 0 | exact | 0.32 | 25 | True | 1775 |  |  |
| warfarin_bloq_f40 | 0 | exact+pred | 0.33 | 25 | True | 1551 | 6.0e-10 | 3.9e-08 |
| warfarin_bloq_f40 | 0 | adaptive | 0.27 | 34 | True | 2410 |  |  |
| warfarin_bloq_f40 | 0 | adaptive+pred | 0.22 | 33 | True | 1834 | 1.4e-10 | 3.5e-06 |
| warfarin_bloq_f40 | 2 | exact | 0.54 | 41 | True | 2803 |  |  |
| warfarin_bloq_f40 | 2 | exact+pred | 0.47 | 39 | True | 1911 | 2.8e-10 | 5.3e-06 |
| warfarin_bloq_f40 | 2 | adaptive | 0.50 | 40 | True | 2681 |  |  |
| warfarin_bloq_f40 | 2 | adaptive+pred | 0.47 | 40 | True | 2031 | 3.2e-11 | 2.4e-06 |
| warfarin_iov | 0 | exact | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov | 0 | exact+pred | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov | 0 | adaptive | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov | 0 | adaptive+pred | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov | 2 | exact | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov | 2 | exact+pred | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov | 2 | adaptive | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov | 2 | adaptive+pred | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_bloq | 0 | exact | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_bloq | 0 | exact+pred | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_bloq | 0 | adaptive | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_bloq | 0 | adaptive+pred | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_bloq | 2 | exact | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_bloq | 2 | exact+pred | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_bloq | 2 | adaptive | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_bloq | 2 | adaptive+pred | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_uneven | 0 | exact | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_uneven | 0 | exact+pred | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_uneven | 0 | adaptive | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_uneven | 0 | adaptive+pred | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_uneven | 2 | exact | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_uneven | 2 | exact+pred | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_uneven | 2 | adaptive | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_iov_uneven | 2 | adaptive+pred | Error: unsupported feature: fit_with_optimizer does not support occasion-level random effects; use the occasion-aware evaluators in mantra_engine::occasion_exec | | | | | |
| warfarin_laplace | 0 | exact | 0.37 | 28 | True | 1708 |  |  |
| warfarin_laplace | 0 | exact+pred | 0.36 | 28 | True | 1359 | 1.4e-11 | 2.7e-07 |
| warfarin_laplace | 0 | adaptive | 0.20 | 30 | True | 1797 |  |  |
| warfarin_laplace | 0 | adaptive+pred | 0.18 | 30 | True | 1382 | 4.3e-12 | 2.2e-08 |
| warfarin_laplace | 2 | exact | 0.57 | 42 | True | 2901 |  |  |
| warfarin_laplace | 2 | exact+pred | 0.59 | 42 | True | 2489 | 2.9e-11 | 1.4e-07 |
| warfarin_laplace | 2 | adaptive | 0.28 | 41 | True | 2610 |  |  |
| warfarin_laplace | 2 | adaptive+pred | 0.38 | 41 | True | 2767 | 1.4e-11 | 2.0e-06 |
| warfarin_ode_laplace | 0 | exact | 5.18 | 28 | True | 1441 |  |  |
| warfarin_ode_laplace | 0 | exact+pred | 4.87 | 28 | True | 1070 | 9.4e-12 | 8.1e-08 |
| warfarin_ode_laplace | 0 | adaptive | 2.74 | 30 | True | 1537 |  |  |
| warfarin_ode_laplace | 0 | adaptive+pred | 2.40 | 30 | True | 1112 | 4.3e-12 | 2.2e-08 |
| warfarin_ode_laplace | 2 | exact | 7.43 | 42 | True | 2220 |  |  |
| warfarin_ode_laplace | 2 | exact+pred | 6.93 | 42 | True | 1563 | 8.1e-13 | 1.9e-09 |
| warfarin_ode_laplace | 2 | adaptive | 3.86 | 41 | True | 2167 |  |  |
| warfarin_ode_laplace | 2 | adaptive+pred | 3.34 | 41 | True | 1513 | 1.4e-11 | 2.5e-06 |
| warfarin_ode_laplace_as_shipped | 0 | exact | 5.17 | 28 | True | 1441 |  |  |
| warfarin_ode_laplace_as_shipped | 0 | exact+pred | 4.89 | 28 | True | 1070 | 9.4e-12 | 8.1e-08 |
| warfarin_ode_laplace_as_shipped | 0 | adaptive | 2.76 | 30 | True | 1537 |  |  |
| warfarin_ode_laplace_as_shipped | 0 | adaptive+pred | 2.40 | 30 | True | 1112 | 4.3e-12 | 2.2e-08 |
| warfarin_ode_laplace_as_shipped | 2 | exact | 7.44 | 42 | True | 2220 |  |  |
| warfarin_ode_laplace_as_shipped | 2 | exact+pred | 6.92 | 42 | True | 1563 | 8.1e-13 | 1.9e-09 |
| warfarin_ode_laplace_as_shipped | 2 | adaptive | 3.86 | 41 | True | 2167 |  |  |
| warfarin_ode_laplace_as_shipped | 2 | adaptive+pred | 3.36 | 41 | True | 1513 | 1.4e-11 | 2.5e-06 |
| warfarin_ss_prehistory | 0 | exact | 4.73 | 77 | False | 6406 |  |  |
| warfarin_ss_prehistory | 0 | exact+pred | 7.60 | 101 | False | 11568 | 1.6e-04 | 1.8e-01 |
| warfarin_ss_prehistory | 0 | adaptive | 12.74 | 39 | False | 24979 |  |  |
| warfarin_ss_prehistory | 0 | adaptive+pred | 10.62 | 35 | False | 20522 | 4.3e-09 | 6.0e-07 |
| warfarin_ss_prehistory | 2 | exact | 4.17 | 56 | True | 4492 |  |  |
| warfarin_ss_prehistory | 2 | exact+pred | 3.90 | 66 | False | 4028 | 3.7e-10 | 4.4e-04 |
| warfarin_ss_prehistory | 2 | adaptive | Error: numerical failure: matrix is not numerically positive definite | | | | | |
| warfarin_ss_prehistory | 2 | adaptive+pred | 3.70 | 53 | True | 3545 |  |  |

`exact+pred` against `exact`: same convergence flag on 39 of 41 case / start pairs, objective within 3e-06 (relative) on 38, more iterations on 5.
`adaptive+pred` against `adaptive`: same convergence flag on 40 of 40 case / start pairs, objective within 3e-06 (relative) on 39, more iterations on 2.
`generic_ode` cases, `exact`: 27.4 s over 4 fits, 8777 mode iterations.
`generic_ode` cases, `exact+pred`: 25.6 s over 4 fits, 6482 mode iterations.
`generic_ode` cases, `adaptive`: 15.1 s over 4 fits, 8845 mode iterations.
`generic_ode` cases, `adaptive+pred`: 13.3 s over 4 fits, 6485 mode iterations.
