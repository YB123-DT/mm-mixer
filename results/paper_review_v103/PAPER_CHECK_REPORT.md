# MM-Mixer v103 manuscript review
Authors should verify each finding. Automated checks can miss issues and raise false alarms. Section notes cover the revision process. Search anchors take precedence over draft line numbers.

## Conclusion and version
The main text ends on page 8 of 15. The conclusion returns to excitement and happiness and separates reproducing teacher preferences from primary-label recognition. Input dimensions moved to Appendix F. All 13 tabular, 11 equation and 4 align environments match v102 exactly.

## Mechanical and visual checks
- PASS. All 30 labels are unique, references resolve and all 23 bibliography entries are cited. Best and second-best markers in the three main tables match column values. No overfull boxes or unresolved references. Two h floats changed to ht.
- WARN. Figure 1 on p. 1, “Dialogue history”, contains text around 6.7 pt. Some labels in Figure 2 on p. 3, “signed matrix”, are near 7.7 pt. Shorten labels before scaling. Check print legibility in Tables 1–3 on p. 5, “Per-class F1”, with some type around 7 pt.
- PASS. Figure 3 on p. 7, “1,121”, and Figure 4 on p. 8, “pairing advantage”, distinguish human hits from student gains. The 2.34 contrast uses unrounded values. Figures 5 and 6 on p. 10 retain agreement controls and intervals. Figure 7 on p. 15 explains row normalization. Tables 4–6 separate architecture, cost and target controls. Read appendix Tables 7–11 with the adjacent conditions.
- WARN. “Limitations” follows the conclusion on p. 8. Check anonymous links and submission page rules. Main protocol risk concerns test WF1 selection for IEMOCAP and MELD and the three-of-ten baseline rule. See Appendix F and experiments/o2_rival_pairing/README.md.
- References. See references.md for links covering 22 initial entries. v103 separates CDCP method and software citations and corrects an MM-DFN author name. Equivalence of the CDCP repositories remains unverified.

## Section review

H affects comparisons, M affects interpretation or reproducibility, L is editorial. Each entry ends with a strength.

- **Abstract · M · L26** `0.61`  Flag that the matched-shuffle interval includes zero. The history comparison is appropriately directional.

- **Introduction · L · L50** `cancels any preference`  Mention that finer reply cues survive cancellation. The third annotator makes the ambiguity concrete.

- **Related work · L · L69** `Decoupled`  Position the diagnostic against prior evaluation approaches as well as losses. The frequency example motivates per-turn analysis.

- **Method · M · L145** `varies $u_i$`  Point directly to Matching and scoring and preview which reference uses two versus three teachers. Masks and the KL gradient identity are explicit.

- **Experiments · H · L164** `evaluation protocol`  Give split, metric and epoch rule for IEMOCAP and MELD after merging MELD train and dev. Flag any test-based selection and mark exploratory tests near p-values. Label full-dialogue rows. Reporting MELD accuracy and M3ED fear failures helps interpretation.

- **Further analysis · M · L393** `We rotate`  Clarify that transfer measures reproduction of training teachers and explain why matched shuffling switches from MELD to M3ED. Symmetric scoring and fixed-pair removal address two distinct confounds.

- **Conclusion · M · L399** `preserving common confusions`  Name random assignment as the reference and mark the WF1 shifts as point estimates. The distinction between assignment and classification is clear.

- **Limitations · M · L402** `one fixed draw`  Identify which interventions share draws and mention input shift after history removal. Upstream context uncertainty is explicit.

- **Ethics · L · L405** `perceived emotion`  Add applicable recording and example reuse terms after verification. The warning against individual decisions is clear.

- **A. Teacher agreement · L · L441** `A shared rival`  Use leading competitor consistently. The shared-error subset effectively illustrates why agreement alone is insufficient.

- **B. Reassignment · M · L476** `Retaining two`  Specify residual allocation, dataset names, bin boundaries and shuffle seeds. Measuring the mass actually moved is valuable.

- **C. Audio · L · L526** `With IS10`  Show paired IS10 seed differences to assess reversal consistency. The text explains that retraining changes both inputs and targets.

- **D. Hard labels · L · L529** `Removing D on MELD`  Keep the 0.03 pp reversal descriptive unless supported by paired contrasts. The variants match the main table well.

- **E. Baselines · M · L549** `adapting the original`  List how each baseline blocks future turns and identify unchanged models. The two full-dialogue models are named explicitly.

- **F. Implementation · H · L577** `three previously selected`  Report CSS and SDT selection criteria, timing, seed IDs and all ten scores if available. Outcome-based selection would compromise nominal Welch inference. Timing exclusions are precise.

- **G. Teacher history · M · L593** `History from a different`  Specify donor sampling, speaker mapping, short-history handling and seed. The teacher WF1 drop usefully exposes the cost of incoherence.

- **H. Paired exchange · M · L626** `We pool ordered`  Report dialogue, turn and ordered-pair counts per corpus and rotation plus the fraction with distinct competitors. Specify interval construction for both analyses. Move the equal-mass control to G. Dialogue multiplicities and recipient weighting address pair dependence and reuse.

- **I. Errors · L · L678** `corresponding error counts`  Introduce fractional counts as means before listing them. The similar counts explain the asymmetric rates.
