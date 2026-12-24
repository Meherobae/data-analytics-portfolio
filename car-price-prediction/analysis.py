"""Car price modelling. Usage: python analysis.py path/to/CarPrice_Assignment.csv"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def analyse(path,output):
    df=pd.read_csv(path)
    print("Shape:",df.shape,"Missing:",df.isna().sum().sum(),"Duplicates:",df.duplicated().sum())
    df=df.drop_duplicates().copy()
    df["brand"]=df.CarName.str.lower().str.split().str[0].replace({"maxda":"mazda","porcshce":"porsche","toyouta":"toyota","vokswagen":"volkswagen","vw":"volkswagen"})
    X=df.drop(columns=["car_ID","CarName","price"])
    y=df.price
    num=X.select_dtypes("number").columns
    cat=X.select_dtypes(exclude="number").columns
    pre=ColumnTransformer([("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))]),cat)])
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)
    candidates={"Median baseline":DummyRegressor(strategy="median"),"Ridge":Ridge(alpha=10,solver="lsqr"),"Random forest":RandomForestRegressor(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=-1)}
    cv=KFold(n_splits=5,shuffle=True,random_state=42)
    scores={}
    for name,model in candidates.items():
        pipe=Pipeline([("preprocessing",pre),("model",model)])
        scores[name]=-cross_val_score(pipe,X_train,y_train,cv=cv,scoring="neg_mean_absolute_error").mean()
    winner=min(scores,key=scores.get)
    final=Pipeline([("preprocessing",pre),("model",candidates[winner])]).fit(X_train,y_train)
    pred=final.predict(X_test)
    print("Cross-validation MAE:",{k:round(v,2) for k,v in scores.items()})
    print("Selected:",winner,"Test MAE:",round(mean_absolute_error(y_test,pred),2),"RMSE:",round(np.sqrt(mean_squared_error(y_test,pred)),2),"R2:",round(r2_score(y_test,pred),3))
    print("Correlations with price:\n",df.select_dtypes("number").corr()["price"].drop(["price","car_ID"]).sort_values(key=abs,ascending=False).head(6).round(3))
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"actual":y_test,"predicted":pred}).to_csv(output/"test_predictions.csv",index=False)
    ax=plt.gca(); ax.scatter(y_test,pred,alpha=.75,color="#176B87")
    lo=min(y_test.min(),pred.min()); hi=max(y_test.max(),pred.max()); ax.plot([lo,hi],[lo,hi],"--",color="grey"); ax.set(xlabel="Actual price",ylabel="Predicted price",title=f"Holdout predictions: {winner}")
    plt.tight_layout(); plt.savefig(output/"actual_vs_predicted.png",dpi=160); plt.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("csv"); p.add_argument("--output",type=Path,default=Path("outputs"))
    a=p.parse_args(); analyse(a.csv,a.output)
