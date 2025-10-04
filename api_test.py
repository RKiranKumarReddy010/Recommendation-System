#!/usr/bin/env python3
"""
Simple API-style script for testing the recommendation system
Returns JSON output for easy integration
"""

from embedding._vector import System
import json
import sys

def get_recommendations(query_products, top_k=5, method='all'):
    """
    Get product recommendations in JSON format
    
    Args:
        query_products (list): List of product names to search for
        top_k (int): Number of recommendations to return
        method (str): 'all', 'euclidean', 'clustering', or 'graph'
    
    Returns:
        dict: JSON formatted recommendations
    """
    # Initialize system
    sys = System()
    sys.load_data()
    
    if method == 'all':
        return sys.recommend_all_methods(query_products, top_k, return_json=True)
    elif method == 'euclidean':
        return sys.euclidean_distance_recommendations(query_products, top_k, return_json=True)
    elif method == 'clustering':
        return sys.clustering_recommendations(query_products, top_k, return_json=True)
    elif method == 'graph':
        return sys.graph_recommendations(query_products, top_k, return_json=True)
    else:
        return {"error": "Invalid method. Use 'all', 'euclidean', 'clustering', or 'graph'"}

if __name__ == "__main__":
    # Example usage
    if len(sys.argv) > 1:
        query = sys.argv[1]
        top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
        method = sys.argv[3] if len(sys.argv) > 3 else 'all'
        
        result = get_recommendations([query], top_k, method)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        # Default test
        test_queries = [
            ["watch for men"],
            ["laptop bag"],
            ["mobile phone"]
        ]
        
        for query in test_queries:
            print(f"\n{'='*50}")
            print(f"Query: {query}")
            print('='*50)
            
            result = get_recommendations(query, top_k=3, method='all')
            print(json.dumps(result, indent=2, ensure_ascii=False))
