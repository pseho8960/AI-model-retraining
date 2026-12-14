# Framework specification — Stage 91 snapshot

## Inputs and trust boundary
The decision module sees only the active binary tree ensemble, legally released labeled training memberships D_O and D_U, and current unlabeled X_t. An adapter must verify release cutoffs, active model SHA, candidate membership, eligibility (non-identical membership and a subsequent evaluation period), and prevent access to operating labels and candidate model predictions. The reference implementation does not itself enforce data-store isolation. No fitting occurs before UPDATE. Model installation is at the next period. Evaluation is separate.

## Evidence
For each physical training row z, a_z = multiplicity_DU(z)/|DU| − multiplicity_DO(z)/|DO|. With active-model probability p(z) and residual r=y−p, v(x)=sum_z a_z r(z) K(x,z), where K is the fraction of trees sharing a leaf. This is the negative directional derivative of the difference in average BCE under a fixed-leaf kernel perturbation, not the actual parameter change from full retraining. w=max(0,(1−2 I[p(x)>0.5])v). F=w×4p(1−p). A positive w is evidence opposing the active prediction, not proof of correction.

Implementation: accumulate signed residuals within each tree's leaf and average across trees; no full pairwise kernel matrix. Stage 76/87 used up to 8192 signed importance draws and 2048 uniform operating rows, with NumPy SeedSequence([7601, period_index]).spawn(2) for separate operating/training RNG streams. Use sorted operating IDs and sample without replacement when above 2048. Membership sampling is exact if nonzero coefficient count ≤8192; otherwise draw with replacement proportional to absolute coefficient and aggregate signed weights. Clipping means the final sample statistic is not guaranteed unbiased.

## Information variants
F_t=mean(F); C=mean(F(1−q)); H=mean(Fq), q=max(p,1−p). U=C²/(C+H), zero when denominator zero. C+H=F_t, U=F_t(C/F_t)². C/H are proxies, not probabilities. F-Temporal is the leading research candidate; w, F-Instant, C, U and performance-only are controls.

## Policy
First positive eligible raw observation sets initial reference R0 and KEEP. Initial model compares current raw ≥R0. Every actual new active model starts a new local reference from its first positive eligible raw observation; KEEP on establishment. Subsequent comparisons use R=max(R_model,0.01R0) and V=mean of current and at most two immediately preceding eligible raw values from the same model (Instant uses raw). Clear history on model change, missing or ineligible period. S=V/(V+R); UPDATE iff V≥2R. No forced budget, no RCCDA, no extra cooldown. These are development settings, not proven optimal.

## Evaluation
On the same labeled evaluation rows, actual Gain equals wrong→right count minus right→wrong count, or old error minus candidate error. Evaluate next-period and fixed-model next-three-period counterfactuals separately from sequential policy cumulative errors. Compare pooled confusion metrics and actual UPDATE counts against ordinary periodic 3/6/9/12 and common-first-update Age baselines. Count is not measured compute cost. Equal-count analysis and no-future-information controls are required.

## Reproduction boundary
This package is a newly consolidated array-level reference implementation, not a verbatim copy of the Stage 91 experiment runner. Historical runners depend on earlier local modules, datasets, and model banks. Full replay requires those assets and an adapter; the included synthetic example tests functionality only. No claim of exact full-run parity is made.
