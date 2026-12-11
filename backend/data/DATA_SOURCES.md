# Data sources

- `oulad_day30_features_audited.csv`: features derived from the **Open University Learning Analytics Dataset (OULAD)**.
  Kuzilek, J., Hlosta, M. & Zdrahal, Z. (2017). *Open University Learning Analytics dataset*. Scientific Data 4, 170171.
  https://doi.org/10.1038/sdata.2017.171. Licensed **CC BY 4.0** (https://analyse.kmi.open.ac.uk/open_dataset).
  One row per student per module presentation, built from activity before course day 30. An empty
  `assessments_submitted_by_day30` means no submission and is read as 0. Rebuild from the raw tables with
  `python backend/build_oulad_features.py`.
- `PS2_Dataset.csv`: the employability / career-profile dataset provided for the PS2 problem statement
  (6,901 students, 20 columns). See RESULTS.md §7 and ANALYSIS.md §3 for its audit.
