from src.preprocess import load_data, split_data
from src.train import train_model
from src.evaluate import evaluate
import joblib
import yaml

with open("config/config.yaml") as f:
    config=yaml.safe_load(f)

df=load_data("data/Heart.csv")

X_train,X_test,y_train,y_test=split_data(df,test_size=config["test_size"],random_state=config["random_state"])

model=train_model(X_train,y_train,n_estimators=config["n_estimators"],max_depth=config["max_depth"])

evaluate(model,X_test,y_test)

joblib.dump(model,"models/model.pkl")
joblib.dump(X_train.columns, "models/columns.pkl")