import numpy as np
import networkx as nx

def get_matrices(G):
    """
    Computes the Adjacency matrix (A) and Stochastic matrix (M) for a graph.
    Mathematically, for PageRank:
    A[i][j] represents an edge from j to i
    M[i][j] = A[i][j] / out_degree(j)
    """
    n = G.number_of_nodes()
    if n == 0:
        return np.array([]), np.array([])
        
    # networkx adjacency_matrix(G)[i, j] means edge i -> j
    A_nx = nx.adjacency_matrix(G).toarray()
    
    # Transpose to match mathematical convention for PageRank
    # A[i][j] = edge from j -> i
    A = A_nx.T.astype(float)
    
    # Stochastic matrix M
    M = np.zeros_like(A, dtype=float)
    out_degrees = A.sum(axis=0) # sum over rows = out-degree of column j
    
    for j in range(n):
        if out_degrees[j] > 0:
            M[:, j] = A[:, j] / out_degrees[j]
        else:
            # Handle sink nodes by distributing their rank evenly
            M[:, j] = 1.0 / n
            
    return A, M

def simulate_pagerank(M, alpha=0.85, max_iter=100, tol=1e-6):
    """
    Iteratively computes the PageRank vector using the power iteration method.
    Returns the final PageRank vector and a list of states for each iteration.
    
    Formula: PR(t+1) = alpha * M * PR(t) + (1 - alpha) / n
    """
    n = M.shape[0]
    if n == 0:
        return [], []
        
    # Step 1: Initialize PageRank vector
    pr = np.ones((n, 1)) / n
    states = [pr.copy()]
    
    for i in range(max_iter):
        # Step 2: Apply PageRank Equation
        next_pr = alpha * np.dot(M, pr) + ((1.0 - alpha) / n) * np.ones((n, 1))
        
        # Step 3: Check convergence
        diff = np.sum(np.abs(next_pr - pr))
        pr = next_pr
        states.append(pr.copy())
        
        if diff < tol:
            break
            
    # Flatten pr for easier use later
    return pr.flatten(), states

def get_networkx_pagerank(G, alpha=0.85):
    """
    Compute actual PageRank using NetworkX to compare if needed.
    """
    return nx.pagerank(G, alpha=alpha)
