from embedding._vector import System
import pandas as pd
import json

# Initialize the recommendation system
sys = System()

# Load data and get recommendations using all three methods
sys.load_data()

# Test with different product queries
test_queries = [
    ["watch for men"],
    ["laptop bag"],
    ["mobile phone"],
    ["shoes for women"]
]

print("="*80)
print("RECOMMENDATION SYSTEM - JSON OUTPUT")
print("="*80)

for i, query in enumerate(test_queries, 1):
    print(f"\n{'='*20} QUERY {i}: {query} {'='*20}")
    
    # Get JSON recommendations
    recommendations = sys.recommend_all_methods(query, top_k=3, return_json=True)
    
    # Pretty print JSON
    print(json.dumps(recommendations, indent=2, ensure_ascii=False))
    
    print(f"\n{'='*60}")
    print("SUMMARY:")
    print(f"Euclidean Distance: {recommendations['summary']['total_euclidean_recommendations']} recommendations")
    print(f"Clustering: {recommendations['summary']['total_clustering_recommendations']} recommendations") 
    print(f"Graph-based: {recommendations['summary']['total_graph_recommendations']} recommendations")
    print(f"Timestamp: {recommendations['timestamp']}")
    print("="*60)
