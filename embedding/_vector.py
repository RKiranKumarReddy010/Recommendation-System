import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import euclidean_distances, cosine_similarity
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import networkx as nx
from collections import defaultdict
import re
import json
from datetime import datetime

class System:
    def __init__(self, data_path="./data/new_dataset.csv"):
        self.data_path = data_path
        self.df = None
        self.tfidf_matrix = None
        self.vectorizer = None
        self.clusters = None
        self.kmeans = None
        self.graph = None
        self.product_features = None
        
    def load_data(self):
        """Load and preprocess the dataset"""
        print("Loading dataset...")
        self.df = pd.read_csv(self.data_path)
        
        # Clean and prepare product names
        self.df['product_name_clean'] = self.df['product_name_newcol'].fillna('').str.lower()
        self.df['product_name_clean'] = self.df['product_name_clean'].str.replace(r'[^\w\s]', ' ', regex=True)
        self.df['product_name_clean'] = self.df['product_name_clean'].str.replace(r'\s+', ' ', regex=True)
        
        # Extract features for vectorization
        self.df['combined_features'] = (
            self.df['product_name_clean'].fillna('') + ' ' +
            self.df['brand'].fillna('') + ' ' +
            self.df['product_category_tree'].fillna('').str.replace('[\[\]"]', '', regex=True) + ' ' +
            self.df['description'].fillna('')
        )
        
        print(f"Loaded {len(self.df)} products")
        
    def create_tfidf_vectors(self):
        """Create TF-IDF vectors for text-based similarity"""
        print("Creating TF-IDF vectors...")
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2
        )
        
        # Fit and transform the combined features
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['combined_features'].fillna(''))
        print(f"TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        
    def euclidean_distance_recommendations(self, query_products, top_k=5, return_json=True):
        """Recommend products using Euclidean distance similarity"""
        if self.tfidf_matrix is None:
            self.create_tfidf_vectors()
        
        # Create query vector
        query_text = ' '.join(query_products).lower()
        query_vector = self.vectorizer.transform([query_text])
        
        # Calculate Euclidean distances
        distances = euclidean_distances(query_vector, self.tfidf_matrix)[0]
        
        # Get top similar products (lower distance = more similar)
        similar_indices = np.argsort(distances)[:top_k + len(query_products)]
        
        # Filter out the query products themselves
        recommendations = []
        for idx in similar_indices:
            product_name = self.df.iloc[idx]['product_name_newcol']
            if product_name not in query_products:
                recommendations.append({
                    'product_name': product_name,
                    'similarity_score': float(1 / (1 + distances[idx])),  # Convert distance to similarity
                    'euclidean_distance': float(distances[idx]),
                    'brand': str(self.df.iloc[idx]['brand']) if pd.notna(self.df.iloc[idx]['brand']) else 'Unknown',
                    'category': str(self.df.iloc[idx]['product_category_tree'])[:200] if pd.notna(self.df.iloc[idx]['product_category_tree']) else 'Unknown',
                    'price': float(self.df.iloc[idx]['retail_price']) if pd.notna(self.df.iloc[idx]['retail_price']) else None,
                    'discounted_price': float(self.df.iloc[idx]['discounted_price']) if pd.notna(self.df.iloc[idx]['discounted_price']) else None,
                    'product_id': str(self.df.iloc[idx]['pid']) if pd.notna(self.df.iloc[idx]['pid']) else None
                })
                if len(recommendations) >= top_k:
                    break
        
        if return_json:
            return {
                'method': 'euclidean_distance',
                'query_products': query_products,
                'total_recommendations': len(recommendations),
                'recommendations': recommendations,
                'timestamp': datetime.now().isoformat()
            }
        else:
            print(f"\n=== EUCLIDEAN DISTANCE RECOMMENDATIONS ===")
            print(f"Query: {query_products}")
            print(f"Top {top_k} recommendations:")
            for i, rec in enumerate(recommendations, 1):
                print(f"{i}. {rec['product_name']} (Distance: {rec['euclidean_distance']:.4f})")
                print(f"   Brand: {rec['brand']}")
                print(f"   Category: {rec['category'][:100]}...")
                print()
            return recommendations
    
    def clustering_recommendations(self, query_products, top_k=5, n_clusters=50, return_json=True):
        """Recommend products using clustering approach"""
        if self.tfidf_matrix is None:
            self.create_tfidf_vectors()
        
        # Perform K-means clustering
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.clusters = self.kmeans.fit_predict(self.tfidf_matrix)
        
        # Create query vector
        query_text = ' '.join(query_products).lower()
        query_vector = self.vectorizer.transform([query_text])
        
        # Find the cluster of the query
        query_cluster = self.kmeans.predict(query_vector)[0]
        
        # Get products from the same cluster
        cluster_products = self.df[self.clusters == query_cluster].copy()
        
        # Calculate similarity within the cluster
        cluster_indices = cluster_products.index
        cluster_tfidf = self.tfidf_matrix[cluster_indices]
        
        distances = euclidean_distances(query_vector, cluster_tfidf)[0]
        cluster_products['distance'] = distances
        
        # Sort by similarity and get recommendations
        cluster_products = cluster_products.sort_values('distance')
        
        recommendations = []
        for _, row in cluster_products.iterrows():
            if row['product_name_newcol'] not in query_products:
                recommendations.append({
                    'product_name': row['product_name_newcol'],
                    'similarity_score': float(1 / (1 + row['distance'])),
                    'euclidean_distance': float(row['distance']),
                    'brand': str(row['brand']) if pd.notna(row['brand']) else 'Unknown',
                    'category': str(row['product_category_tree'])[:200] if pd.notna(row['product_category_tree']) else 'Unknown',
                    'price': float(row['retail_price']) if pd.notna(row['retail_price']) else None,
                    'discounted_price': float(row['discounted_price']) if pd.notna(row['discounted_price']) else None,
                    'product_id': str(row['pid']) if pd.notna(row['pid']) else None,
                    'cluster_id': int(query_cluster),
                    'cluster_size': len(cluster_products)
                })
                if len(recommendations) >= top_k:
                    break
        
        if return_json:
            return {
                'method': 'clustering',
                'query_products': query_products,
                'total_recommendations': len(recommendations),
                'cluster_info': {
                    'query_cluster': int(query_cluster),
                    'cluster_size': len(cluster_products),
                    'total_clusters': n_clusters
                },
                'recommendations': recommendations,
                'timestamp': datetime.now().isoformat()
            }
        else:
            print(f"\n=== CLUSTERING RECOMMENDATIONS ===")
            print(f"Query: {query_products}")
            print(f"Found {len(cluster_products)} products in cluster {query_cluster}")
            print(f"Top {top_k} recommendations from cluster:")
            for i, rec in enumerate(recommendations, 1):
                print(f"{i}. {rec['product_name']} (Distance: {rec['euclidean_distance']:.4f})")
                print(f"   Brand: {rec['brand']}")
                print(f"   Category: {rec['category'][:100]}...")
                print()
            return recommendations
    
    def build_product_graph(self):
        """Build a product relationship graph based on features"""
        print("Building product relationship graph...")
        self.graph = nx.Graph()
        
        # Add nodes (products)
        for idx, row in self.df.iterrows():
            self.graph.add_node(idx, 
                              name=row['product_name_newcol'],
                              brand=row['brand'],
                              category=row['product_category_tree'])
        
        # Create edges based on similarity
        if self.tfidf_matrix is None:
            self.create_tfidf_vectors()
        
        # Calculate cosine similarity for graph edges
        similarity_matrix = cosine_similarity(self.tfidf_matrix)
        
        # Add edges for products with similarity > threshold
        threshold = 0.3  # Adjust this threshold as needed
        for i in range(len(self.df)):
            for j in range(i + 1, len(self.df)):
                if similarity_matrix[i][j] > threshold:
                    self.graph.add_edge(i, j, weight=similarity_matrix[i][j])
        
        print(f"Graph created with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")
    
    def graph_recommendations(self, query_products, top_k=5, return_json=True):
        """Recommend products using graph-based approach"""
        if self.graph is None:
            self.build_product_graph()
        
        # Find query product indices
        query_indices = []
        for query in query_products:
            matches = self.df[self.df['product_name_newcol'].str.contains(query, case=False, na=False)]
            if not matches.empty:
                query_indices.extend(matches.index.tolist())
        
        if not query_indices:
            if return_json:
                return {
                    'method': 'graph_based',
                    'query_products': query_products,
                    'total_recommendations': 0,
                    'error': 'No matching products found for query',
                    'recommendations': [],
                    'timestamp': datetime.now().isoformat()
                }
            else:
                print("No matching products found for query")
                return []
        
        # Get recommendations using graph traversal
        recommendations = []
        visited = set()
        
        for query_idx in query_indices:
            if query_idx in self.graph:
                # Get neighbors (directly connected products)
                neighbors = list(self.graph.neighbors(query_idx))
                
                for neighbor_idx in neighbors:
                    if neighbor_idx not in visited and neighbor_idx not in query_indices:
                        neighbor_data = self.graph.nodes[neighbor_idx]
                        edge_weight = self.graph[query_idx][neighbor_idx]['weight']
                        
                        # Get additional product info from dataframe
                        product_row = self.df.iloc[neighbor_idx]
                        
                        recommendations.append({
                            'product_name': neighbor_data['name'],
                            'similarity_score': float(edge_weight),
                            'brand': str(neighbor_data['brand']) if pd.notna(neighbor_data['brand']) else 'Unknown',
                            'category': str(neighbor_data['category'])[:200] if pd.notna(neighbor_data['category']) else 'Unknown',
                            'price': float(product_row['retail_price']) if pd.notna(product_row['retail_price']) else None,
                            'discounted_price': float(product_row['discounted_price']) if pd.notna(product_row['discounted_price']) else None,
                            'product_id': str(product_row['pid']) if pd.notna(product_row['pid']) else None,
                            'connection_type': 'direct_neighbor',
                            'graph_degree': self.graph.degree(neighbor_idx)
                        })
                        visited.add(neighbor_idx)
        
        # Sort by similarity and get top recommendations
        recommendations = sorted(recommendations, key=lambda x: x['similarity_score'], reverse=True)[:top_k]
        
        if return_json:
            return {
                'method': 'graph_based',
                'query_products': query_products,
                'total_recommendations': len(recommendations),
                'graph_info': {
                    'total_nodes': self.graph.number_of_nodes(),
                    'total_edges': self.graph.number_of_edges(),
                    'query_matches': len(query_indices)
                },
                'recommendations': recommendations,
                'timestamp': datetime.now().isoformat()
            }
        else:
            print(f"\n=== GRAPH-BASED RECOMMENDATIONS ===")
            print(f"Query: {query_products}")
            print(f"Top {top_k} recommendations from graph:")
            for i, rec in enumerate(recommendations, 1):
                print(f"{i}. {rec['product_name']} (Similarity: {rec['similarity_score']:.4f})")
                print(f"   Brand: {rec['brand']}")
                print(f"   Category: {rec['category'][:100]}...")
                print(f"   Connection: {rec['connection_type']}")
                print()
            return recommendations
    
    def recommend_all_methods(self, query_products, top_k=5, return_json=True):
        """Get recommendations using all three methods"""
        # Load data if not already loaded
        if self.df is None:
            self.load_data()
        
        # Get recommendations from all methods
        euclidean_recs = self.euclidean_distance_recommendations(query_products, top_k, return_json=True)
        clustering_recs = self.clustering_recommendations(query_products, top_k, return_json=True)
        graph_recs = self.graph_recommendations(query_products, top_k, return_json=True)
        
        if return_json:
            return {
                'query_products': query_products,
                'requested_top_k': top_k,
                'methods': {
                    'euclidean_distance': euclidean_recs,
                    'clustering': clustering_recs,
                    'graph_based': graph_recs
                },
                'summary': {
                    'total_euclidean_recommendations': euclidean_recs['total_recommendations'],
                    'total_clustering_recommendations': clustering_recs['total_recommendations'],
                    'total_graph_recommendations': graph_recs['total_recommendations']
                },
                'timestamp': datetime.now().isoformat()
            }
        else:
            print("=" * 60)
            print("RECOMMENDATION SYSTEM - ALL METHODS")
            print("=" * 60)
            print(f"Euclidean Distance: {euclidean_recs['total_recommendations']} recommendations")
            print(f"Clustering: {clustering_recs['total_recommendations']} recommendations") 
            print(f"Graph-based: {graph_recs['total_recommendations']} recommendations")
            return {
                'euclidean': euclidean_recs,
                'clustering': clustering_recs,
                'graph': graph_recs
            }
    
    def embedding(self, products):
        """Legacy method for compatibility - now just loads data"""
        print("Loading data for recommendation system...")
        self.load_data()
        print(f"System ready with {len(self.df)} products")
    
    def recommend_multiple(self, selected_products, top_k=5):
        """Legacy method for compatibility"""
        return self.recommend_all_methods(selected_products, top_k)