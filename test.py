from embedding._vector import System
import pandas as pd

df = pd.read_csv("./data/new_dataset.csv") 
sys = System()
sys.embedding(df["product_name_newcol"].dropna().tolist())

sys.recommend_multiple(["Franck Bella Wrist Watches"], top_k=5)
