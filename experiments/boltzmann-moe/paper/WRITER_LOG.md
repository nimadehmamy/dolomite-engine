
## 2026-09-26 — appendix reorganisation (edit directly)
- sec/appendix.tex now \input-only: app_theory, app_related, app_loss_curves, app_ablations, app_experiments, app_old_experiments.
- app_theory.tex (new content): expert-forms, routing (+app:rnorm), sinkhorn, repulsion, scaling, shared-compute. Verbatim.
- app_experiments.tex: impl details + app:data + app:eval (body cites them). \CC flag: app:data is STALE (describes 0.5/0.5 two-shard corpus, 7.86B/32B budgets, not §29 p2_0 10.4B) — needs rewrite.
- app_old_experiments.tex (new): old app_experiments (Full experimental record, 09-23 cmix), run status (tab:status), findings summary, all pre-09-23 subsections (degenerate ... attribution).
- Pre-existing duplicate labels fixed in moved text: sec:cost -> sec:cost-old, app:ablations (old) -> app:old-ablations.
- No numbers introduced. Em-dash count in moved files unchanged (120, incl. %% ---- separators).
- Open: body still cites tab:status and app:experiments / app:abl-sign, which now live in the superseded section.

## 2026-09-26 (late): appendix em-dash sweep
- Task: remove `---` from sec/appendix.tex + sec/appendices/*.tex. Pulled at HEAD ce1bd11.
- Found 0 prose em dashes. Only hits: 6 `%% ----` separator comments in app_old_experiments.tex
  (lines 1729,1842,1954,2049,2105,2205) and 1 Unicode em dash in the line-1 comment of app_ablations.tex.
  All comments, left alone. No edit, no commit.
