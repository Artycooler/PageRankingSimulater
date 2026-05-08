# ML-Based PageRank Simulator using Real Dataset

An interactive Streamlit application that computes the Google PageRank algorithm mathematically using real-world sparse graphical datasets (like Matrix Market `.mtx`), and additionally trains a mathematical machine learning model (Ridge Regression) to predict these PageRank scores based on graph connectivity features.

## Project Structure

```text
ml_pagerank_simulator/
│
├── app.py                  # Main Streamlit interface and charting layer
├── dataset_loader.py       # Submodule for parsing .mtx, .csv, and .txt files safely
├── pagerank_math.py        # Submodule for Matrix representation and PageRank equations
├── feature_extraction.py   # Submodule analyzing node-level centrality for ML
├── ml_model.py             # Custom Ridge Regression training on feature variables
├── generate_dataset.py     # Small script generating the initial demo graph dataset
├── requirements.txt        # Dependency management
└── data/
    └── sample_dataset.mtx  # Generated sample MTX format dataset
```

## Features Implemented

1. **Data Loading (MTX Support):** Safely parses large NetworkX DiGraphs out of `.mtx` files loaded via custom manual parser. Handles automatic sampling.
2. **Mathematical Steps:** Displays calculations iteratively, viewing both the initial Adjacency matrix ($A$) and column-normalized Stochastic matrix ($M$).
3. **Step-by-Step Simulation:** Calculates the absolute values using the power iteration method $PR(t+1) = \alpha M PR(t) + \frac{1 - \alpha}{N}$.
4. **Machine Learning Pipeline:** Extracts metrics per node (in-degree, out-degree, degree centrality, clustering coefficient) and inputs them into a custom mathematical Ridge Regression model.
5. **Detailed Visualization:** Embeds NetworkX plotting, Matplotlib convergence graphing, and interactive comparative metrics (R² score, Mean Squared Error).

## Installation

Ensure you have Python installed. Next, install project requirements securely:

```bash
cd ml_pagerank_simulator
pip install -r requirements.txt
```

## Running the Application

To explore the user interface in your web browser:
```bash
streamlit run app.py
```

*Note: The platform is built specifically to detect sparse graph formats inside the `data/` directory. So if you wish to introduce other files, place them in the `data/` directory before clicking Run.*
