#!/bin/sh
# MANTRA's own transcription of the Fujita et al. (2010) EGF-EGFR-Akt-S6 reaction network
# (Sci. Signal. 3(132):ra56, doi:10.1126/scisignal.2000810), as the PEtab benchmark collection's
# Fujita_SciSignal2010 problem states it. Every equation is written here by hand; no file of
# the collection is committed (issue #329; the files are fetched at a pinned commit by
# validation/scripts/qsp_fujita.py). Every parameter value is 1.0: the script writes the
# published values in from the fetched parameter table. Authored with `mantra model` commands
# only. Run from the repository root:
#   MANTRA=target/release/mantra MODEL=validation/qsp_calibration/fujita/model.json \
#     sh validation/qsp_calibration/fujita/build.sh
set -eu
m="$MODEL"
q() { "$MANTRA" model "$@" > /dev/null; }
q new "$m" --id fujita-scisignal-2010 --force
# Time in s; species in the model's arbitrary units (one cell of unit volume); EGF in ng/mL.
q add-parameter "$m" EGFR_turnover 1.0 --unit 1/s
q add-parameter "$m" init_AKT 1.0 --unit 1
q add-parameter "$m" init_EGFR 1.0 --unit 1
q add-parameter "$m" init_S6 1.0 --unit 1
q add-parameter "$m" reaction_1_k1 1.0 --unit "mL/(ng.s)"
q add-parameter "$m" reaction_1_k2 1.0 --unit 1/s
q add-parameter "$m" reaction_2_k1 1.0 --unit 1/s
q add-parameter "$m" reaction_2_k2 1.0 --unit 1/s
q add-parameter "$m" reaction_3_k1 1.0 --unit 1/s
q add-parameter "$m" reaction_4_k1 1.0 --unit 1/s
q add-parameter "$m" reaction_5_k1 1.0 --unit 1/s
q add-parameter "$m" reaction_5_k2 1.0 --unit 1/s
q add-parameter "$m" reaction_6_k1 1.0 --unit 1/s
q add-parameter "$m" reaction_7_k1 1.0 --unit 1/s
q add-parameter "$m" reaction_8_k1 1.0 --unit 1/s
q add-parameter "$m" reaction_9_k1 1.0 --unit 1/s
q add-parameter "$m" scaling_pAkt_tot 1.0 --unit 1
q add-parameter "$m" scaling_pEGFR_tot 1.0 --unit 1
q add-parameter "$m" scaling_pS6_tot 1.0 --unit 1
# The stimulus: EGF_0 + EGF_rate * t until EGF_end, then none (the SBML assignment rule).
q add-individual "$m" EGF_i --unit ng/mL --expression \
  "select(cmp=ge, lhs=covariate(EGF_end), rhs=time(s), then=covariate(EGF_0) + covariate(EGF_rate) * time(s), otherwise=0.0)"
q add-individual "$m" EGFR0_i --unit 1 --expression "init_EGFR"
q add-individual "$m" AKT0_i --unit 1 --expression "init_AKT"
q add-individual "$m" S60_i --unit 1 --expression "init_S6"
# Eleven mass-action reactions: v1 EGF binding (reversible), v2 pEGFR-Akt binding (reversible),
# v3 Akt phosphorylation, v4 pEGFR loss, v5 pAkt-S6 binding (reversible), v6 S6 phosphorylation,
# v7 and v8 dephosphorylation, v9 EGFR phosphorylation, v10 EGFR degradation, v11 EGFR synthesis
# at 68190 * EGFR_turnover.
q add-component "$m" generic_ode FUJITA \
  --state EGFR --state pEGFR --state pEGFR_Akt --state Akt --state pAkt --state S6 \
  --state pAkt_S6 --state pS6 --state EGF_EGFR \
  --derivative "EGFR=-(EGF_i * EGFR * reaction_1_k1 - EGF_EGFR * reaction_1_k2) - EGFR * EGFR_turnover + 68190.0 * EGFR_turnover" \
  --derivative "pEGFR=-(Akt * pEGFR * reaction_2_k1 - pEGFR_Akt * reaction_2_k2) + pEGFR_Akt * reaction_3_k1 - pEGFR * reaction_4_k1 + EGF_EGFR * reaction_9_k1" \
  --derivative "pEGFR_Akt=(Akt * pEGFR * reaction_2_k1 - pEGFR_Akt * reaction_2_k2) - pEGFR_Akt * reaction_3_k1" \
  --derivative "Akt=-(Akt * pEGFR * reaction_2_k1 - pEGFR_Akt * reaction_2_k2) + pAkt * reaction_7_k1" \
  --derivative "pAkt=pEGFR_Akt * reaction_3_k1 - (S6 * pAkt * reaction_5_k1 - pAkt_S6 * reaction_5_k2) + pAkt_S6 * reaction_6_k1 - pAkt * reaction_7_k1" \
  --derivative "S6=-(S6 * pAkt * reaction_5_k1 - pAkt_S6 * reaction_5_k2) + pS6 * reaction_8_k1" \
  --derivative "pAkt_S6=(S6 * pAkt * reaction_5_k1 - pAkt_S6 * reaction_5_k2) - pAkt_S6 * reaction_6_k1" \
  --derivative "pS6=pAkt_S6 * reaction_6_k1 - pS6 * reaction_8_k1" \
  --derivative "EGF_EGFR=(EGF_i * EGFR * reaction_1_k1 - EGF_EGFR * reaction_1_k2) - EGF_EGFR * reaction_9_k1" \
  --dosing direct:EGFR \
  --set 'initial_state={"EGFR":{"source":"individual","id":"EGFR0_i"},"Akt":{"source":"individual","id":"AKT0_i"},"S6":{"source":"individual","id":"S60_i"}}'
# The three observables, each a scaled total.
q add-output "$m" pAkt_tot --expression "scaling_pAkt_tot * (pAkt + pAkt_S6)"
q add-output "$m" pEGFR_tot --expression "scaling_pEGFR_tot * (pEGFR + pEGFR_Akt)"
q add-output "$m" pS6_tot --expression "scaling_pS6_tot * pS6"
# The benchmark's noise is a known standard deviation per record, which the study carries as
# WeightedResidualCost weights (known_inverse_variance, 1/sigma^2); these residual parameters are
# declared because an endpoint needs a law, and WeightedResidualCost reports them as not read.
q add-endpoint "$m" pAkt_tot --component FUJITA --prediction output=pAkt_tot --unit 1 \
  --likelihood additive_normal --new-residual sigma_add=SD_pAkt=0.01:1
q add-endpoint "$m" pEGFR_tot --component FUJITA --prediction output=pEGFR_tot --unit 1 \
  --likelihood additive_normal --new-residual sigma_add=SD_pEGFR=0.01:1
q add-endpoint "$m" pS6_tot --component FUJITA --prediction output=pS6_tot --unit 1 \
  --likelihood additive_normal --new-residual sigma_add=SD_pS6=0.01:1 --require compiles
