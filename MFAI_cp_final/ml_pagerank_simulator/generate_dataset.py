import numpy as np
import os

def mmwrite_custom(file_path, rows, cols, data, shape):
    """Custom function to write a Matrix Market (.mtx) file without scipy."""
    with open(file_path, 'w') as f:
        # Header
        f.write("%%MatrixMarket matrix coordinate real general\n")
        f.write("% Generated sample dataset\n")
        # Dimensions
        num_rows, num_cols = shape
        num_nnz = len(data)
        f.write(f"{num_rows} {num_cols} {num_nnz}\n")
        
        # Data (Matrix Market format is 1-indexed)
        for r, c, v in zip(rows, cols, data):
            f.write(f"{r + 1} {c + 1} {v}\n")

def create_sample_mtx():
    # Ensure data directory exists
    data_dir = 'data'
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    # Create a simple directed graph representing web links
    # Let's say 10 nodes, 20 edges
    row = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9])
    col = np.array([1, 2, 2, 3, 0, 3, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 0, 0, 1])
    data = np.ones(20)

    # Add some random connections to make it more interesting but keep it small
    np.random.seed(42)
    extra_row = np.random.randint(0, 10, 10)
    extra_col = np.random.randint(0, 10, 10)
    extra_data = np.ones(10)

    row = np.concatenate((row, extra_row))
    col = np.concatenate((col, extra_col))
    data = np.concatenate((data, extra_data))

    # Save as Matrix Market format using our custom writer
    file_path = os.path.join(data_dir, 'sample_dataset.mtx')
    mmwrite_custom(file_path, row, col, data, shape=(10, 10))
    print(f"Created sample dataset at {file_path}")

if __name__ == '__main__':
    create_sample_mtx()
