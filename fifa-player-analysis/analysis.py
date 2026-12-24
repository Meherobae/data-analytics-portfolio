"""FIFA player EDA. Usage: python analysis.py path/to/fifa.csv"""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def money_to_eur(series):
    parts = series.astype("string").str.extract(r"^€([\d.]+)([KM]?)$")
    amount = pd.to_numeric(parts[0], errors="coerce")
    return amount * parts[1].map({"": 1, "K": 1_000, "M": 1_000_000})

def analyse(path, output):
    df = pd.read_csv(path)
    original = len(df)
    df = df.drop_duplicates(subset="ID").copy()
    df["value_eur"] = money_to_eur(df["Value"])
    df["wage_eur"] = money_to_eur(df["Wage"])
    df["growth_gap"] = df["Potential"] - df["Overall"]
    print(f"Raw rows: {original}; unique players: {len(df)}; removed: {original-len(df)}")
    print(df[["Age", "Overall", "Potential", "value_eur", "growth_gap"]].describe().round(2))
    print("Most represented nations:\n", df["Nationality"].value_counts().head())
    print("Age versus potential gap:\n", df.groupby(pd.cut(df.Age, [15,20,24,29,50]), observed=True)["growth_gap"].agg(["count","mean"]).round(2))
    print("Overall vs value Pearson correlation:", round(df[["Overall","value_eur"]].corr().iloc[0,1],3))
    shortlist = df[df.Age.le(23) & df.Potential.ge(80) & df.value_eur.gt(0) & df.value_eur.le(5_000_000)].sort_values(["growth_gap","Potential","value_eur"],ascending=[False,False,True])
    print("Under-24 shortlist (potential >= 80, value <= EUR 5m):",len(shortlist))
    output.mkdir(parents=True,exist_ok=True)
    shortlist[["ID","Name","Age","Overall","Potential","growth_gap","value_eur","Position"]].to_csv(output/"scouting_shortlist.csv",index=False)
    ax = df["Overall"].plot.hist(bins=25,color="#176B87",edgecolor="white",title="Player overall rating distribution")
    ax.set_xlabel("Overall rating"); plt.tight_layout(); plt.savefig(output/"rating_distribution.png",dpi=160); plt.close()
    age = df.groupby("Age")["growth_gap"].mean()
    ax = age.plot(color="#176B87",marker="o",title="Average potential minus overall by age")
    ax.set_ylabel("Potential gap"); plt.tight_layout(); plt.savefig(output/"age_potential.png",dpi=160); plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--output",type=Path,default=Path("outputs"))
    args=parser.parse_args(); analyse(args.csv,args.output)
