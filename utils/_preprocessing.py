import pandas as pd

class Preprocessing:
    def __init__(self):
        pass

    def ProductColumn(self,frame:list)-> list:
        data = frame.str.split('>>').str[-1].str.replace('"]', '', regex=False).str.strip()
        return data
    
df = pd.read_csv("./data/flipkart_com-ecommerce_sample.csv")
process = Preprocessing()
df["product_name_newcol"] = process.ProductColumn(df["product_category_tree"])
print(df["product_name_newcol"])
df.to_csv("./data/new_dataset.csv")