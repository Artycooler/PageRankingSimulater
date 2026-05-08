import os
import networkx as nx
import pandas as pd
import numpy as np

def get_available_datasets(data_dir='data'):
    """
    Returns a list of available dataset files in the data directory.
    """
    if not os.path.exists(data_dir):
        return []
    files = os.listdir(data_dir)
    return [f for f in files if f.endswith(('.mtx', '.txt', '.csv'))]

def load_graph(file_path, max_edges=2000):
    """
    Loads a graph from a given file path. Supports .mtx, .txt, .csv.
    Samples the graph if it exceeds max_edges to prevent performance issues.
    """
    print(f"Loading dataset from {file_path}...")
    G = nx.DiGraph()

    if file_path.endswith('.mtx'):
        # Custom manual parsing of Matrix Market format without scipy
        edges = []
        with open(file_path, 'r') as f:
            header_passed = False
            for line in f:
                line = line.strip()
                if not line or line.startswith('%'):
                    continue
                
                parts = line.split()
                if not header_passed:
                    # The first non-comment line contains rows, cols, nnz
                    header_passed = True
                    continue
                
                if len(parts) >= 2:
                    # Matrix Market format is natively 1-indexed, so we subtract 1
                    u = int(float(parts[0])) - 1
                    v = int(float(parts[1])) - 1
                    edges.append((u, v))
                    
        G.add_edges_from(edges)
    elif file_path.endswith(('.csv', '.txt')):
        try:
            sep = ',' if file_path.endswith('.csv') else '\t'
            df = pd.read_csv(file_path, sep=sep, comment='#')
            if df.shape[1] >= 2:
                # Assuming first two columns are source and target nodes
                edges = df.iloc[:, :2].dropna().values
                G.add_edges_from(edges)
            else:
                raise ValueError("CSV/TXT must have at least two columns for edges.")
        except Exception as e:
            # Fallback to trying to read as standard edgelist
            G = nx.read_edgelist(file_path, create_using=nx.DiGraph)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")

    # Ensure nodes are sequential integers if they aren't already (useful for matrices)
    # Actually, relabeling nodes to 0-indexed integers is safer for matrix ops
    G = nx.convert_node_labels_to_integers(G, first_label=0, ordering='default')

    # Handle large datasets by sampling
    if max_edges and G.number_of_edges() > max_edges:
        print(f"Graph too large ({G.number_of_edges()} edges). Sampling to {max_edges} edges...")
        edges = list(G.edges())
        # Deterministic sampling for reproducibility
        np.random.seed(42)
        sampled_indices = np.random.choice(len(edges), max_edges, replace=False)
        sampled_edges = [edges[i] for i in sampled_indices]
        
        sampled_G = nx.DiGraph()
        sampled_G.add_edges_from(sampled_edges)
        
        # Relabel again to make nodes consecutive
        sampled_G = nx.convert_node_labels_to_integers(sampled_G, first_label=0)
        return sampled_G

    return G
