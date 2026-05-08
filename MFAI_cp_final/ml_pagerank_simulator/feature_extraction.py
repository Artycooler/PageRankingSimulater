import pandas as pd
import networkx as nx
import numpy as np

def extract_features(G):
    """
    Extracts node-level features for a graph for the machine learning model.
    Features:
    - In-degree
    - Out-degree
    - Degree centrality
    - Clustering coefficient
    """
    n = G.number_of_nodes()
    if n == 0:
        return pd.DataFrame()
        
    # In-degree and Out-degree
    in_degrees = dict(G.in_degree())
    out_degrees = dict(G.out_degree())
    
    # Degree centrality
    # (in_degree + out_degree) / (n - 1)
    degree_centrality = nx.degree_centrality(G)
    
    # Clustering coefficient
    # Note: clustering for directed graphs is computed differently, but nx supports it.
    clustering = nx.clustering(G)
    
    # Compile features into a DataFrame, aligned with node index 0 to n-1
    # Assuming nodes are labeled 0 to n-1
    nodes = list(G.nodes())
    nodes.sort()
    
    df = pd.DataFrame(index=nodes)
    df['in_degree'] = [in_degrees.get(n, 0) for n in nodes]
    df['out_degree'] = [out_degrees.get(n, 0) for n in nodes]
    df['degree_centrality'] = [degree_centrality.get(n, 0) for n in nodes]
    df['clustering_coefficient'] = [clustering.get(n, 0) for n in nodes]
    
    return df
