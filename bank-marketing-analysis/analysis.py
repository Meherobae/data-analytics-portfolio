"""Bank marketing EDA. Usage: python analysis.py path/to/bank.csv"""
import argparse
import csv
import io
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def load_bank(path):
    df = pd.read_csv(path,sep=";")
    if len(df.columns)==1:  # the supplied CSV wraps each semicolon record in quotes
        with open(path,encoding="utf-8-sig",newline="") as f:
            rows = [r[0] for r in csv.reader(f) if r]
        df = pd.read_csv(io.StringIO("\n".join(rows)),sep=";")
    return df

def analyse(path,output):
    df=load_bank(path)
    df.columns=df.columns.str.strip()
    before=len(df)
    df=df.drop_duplicates().copy()
    df["subscribed"]=df.y.map({"yes":1,"no":0})
    if df.subscribed.isna().any(): raise ValueError("Unexpected subscription label")
    df["prior_contact"]=df.pdays.ne(-1)
    df["days_since_prior_contact"]=df.pdays.mask(df.pdays.eq(-1))
    seasons={"dec":"Winter","jan":"Winter","feb":"Winter","mar":"Spring","apr":"Spring","may":"Spring","jun":"Summer","jul":"Summer","aug":"Summer","sep":"Autumn","oct":"Autumn","nov":"Autumn"}
    df["season"]=df.month.map(seasons)
    print(f"Rows: {before} | duplicates removed: {before-len(df)} | conversion: {df.subscribed.mean():.2%}")
    print("Missing cells in original fields:",df.drop(columns=["subscribed","prior_contact","days_since_prior_contact","season"]).isna().sum().sum())
    print("Balance by outcome:\n",df.groupby("y").balance.agg(["count","mean","median"]).round(2))
    groups={}
    for col in ["poutcome","contact","season","prior_contact"]:
        groups[col]=df.groupby(col).subscribed.agg(["size","mean"]).rename(columns={"size":"customers","mean":"conversion_rate"})
        print(col,"\n",groups[col].round(3))
    print("Negative balance conversion:",round(df.loc[df.balance.lt(0),"subscribed"].mean(),4))
    output.mkdir(parents=True,exist_ok=True)
    groups["poutcome"].to_csv(output/"conversion_by_prior_outcome.csv")
    ax=(groups["poutcome"]["conversion_rate"]*100).sort_values().plot.barh(color="#176B87",title="Subscription by previous campaign outcome")
    ax.set_xlabel("Subscription rate (%)"); plt.tight_layout(); plt.savefig(output/"prior_outcome.png",dpi=160); plt.close()
    ax=(groups["season"]["conversion_rate"]*100).plot.bar(color="#176B87",title="Subscription rate by contact season")
    ax.set_ylabel("Subscription rate (%)"); plt.tight_layout(); plt.savefig(output/"season_conversion.png",dpi=160); plt.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("csv"); p.add_argument("--output",type=Path,default=Path("outputs"))
    a=p.parse_args(); analyse(a.csv,a.output)
