"""OpenI (Indiana Univ., Kaggle raddar/chest-xrays-indiana-university) frozen label builder, protocol v0.3b item 2.
usage: python openi_labels.py OPENI_DIR OUT.csv
Unit = uid (study/patient proxy). One frontal image per uid (first filename sorted). Label from MeSH tags in indiana_reports.csv:
 Cardiomegaly=1 if a MeSH tag starts with 'Cardiomegaly'; Effusion=1 if a tag starts with 'Pleural Effusion'. Absence of tag => 0 (policy: unmentioned = negative; reported as limitation). Reports with missing MeSH are dropped (missing, not negative).
Prints counts for the G2 gate (>=100 distinct positive and negative patients per finding)."""
import sys, re, pandas as pd
d, out = sys.argv[1:3]; P = pd.read_csv(f"{d}/indiana_projections.csv"); R = pd.read_csv(f"{d}/indiana_reports.csv")
print(R.columns.tolist(), P.columns.tolist())
fr = P[P["projection"].str.lower() == "frontal"].sort_values("filename").drop_duplicates("uid")
R = R.dropna(subset=["MeSH"]); tags = R["MeSH"].str.split(";").apply(lambda L: [t.strip().strip('"') for t in L])
R = R.assign(Cardiomegaly=tags.apply(lambda L: int(any(t.lower().startswith("cardiomegaly") for t in L))), Effusion=tags.apply(lambda L: int(any(t.lower().startswith("pleural effusion") for t in L))))
m = fr.merge(R[["uid", "Cardiomegaly", "Effusion"]], on="uid").rename(columns={"filename": "image", "uid": "patient"})[["image", "patient", "Cardiomegaly", "Effusion"]]
m.to_csv(out, index=False)
for f in ("Cardiomegaly", "Effusion"): print(f, "pos", int(m[f].sum()), "neg", int((1 - m[f]).sum()), "gate", "PASS" if m[f].sum() >= 100 and (1 - m[f]).sum() >= 100 else "FAIL")
print("n studies", len(m), "dropped (no MeSH)", fr.uid.nunique() - len(m))
