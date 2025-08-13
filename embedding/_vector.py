from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import os

class System:
    def __init__(self, persist_path="./chroma_db"):
        self.persist_path = persist_path
        self.embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.db = Chroma(
            collection_name="product_embeddings",
            embedding_function=self.embedder,
            persist_directory=persist_path
        )

    def embedding(self, products):
        ids = [str(i) for i in range(len(products))] 
        try:
            self.db.delete(ids=ids)
        except:
            pass 

        self.db.add_texts(texts=products, ids=ids, metadatas=[{"name": p} for p in products])
        self.db.persist()
        print(f" Stored {len(products)} products locally in ChromaDB at '{self.persist_path}'.")

    def recommend_multiple(self, selected_products, top_k=5):
        query = " ".join(selected_products)
        results = self.db.similarity_search(query=query, k=top_k + len(selected_products))

        recommendations = [r for r in results if r.metadata["name"] not in selected_products][:top_k]

        print(f"\n Based on your selected products: {selected_products}")
        print(f" Top {top_k} recommended items:")
        for r in recommendations:
            print(f" - {r.metadata['name']}")
