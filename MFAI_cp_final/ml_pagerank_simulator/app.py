import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import os
import google.generativeai as genai

from dataset_loader import get_available_datasets, load_graph
from pagerank_math import get_matrices, simulate_pagerank
from feature_extraction import extract_features
from ml_model import train_pagerank_model
from ai_agent import ToolRegistry, ReActAgent

st.set_page_config(page_title="ML-Based PageRank Simulator", layout="wide")

@st.cache_resource(show_spinner=False)
def compute_simulation(dataset_name, alpha, max_iter, max_edges):
    file_path = os.path.join('data', dataset_name)
    G = load_graph(file_path, max_edges=max_edges)
    n_nodes = G.number_of_nodes()
    if n_nodes == 0:
        return None
    A, M = get_matrices(G)
    pr_scores, states = simulate_pagerank(M, alpha=alpha, max_iter=max_iter)
    features_df = extract_features(G)
    model, mse, r2, y_test, y_pred, importances = train_pagerank_model(features_df, pr_scores)
    
    return {
        'G': G, 'A': A, 'M': M, 'pr_scores': pr_scores, 'states': states,
        'features_df': features_df, 'model': model, 'mse': mse, 'r2': r2,
        'importances': importances, 'y_test': y_test, 'y_pred': y_pred
    }

def init_agent_tools(sim_data):
    registry = ToolRegistry()
    
    def get_graph_stats():
        G = sim_data['G']
        return f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}"
        
    def get_top_nodes(n=5):
        pr = sim_data['pr_scores']
        top_idx = np.argsort(pr)[::-1][:n]
        res = [f"Node {idx}: PR={pr[idx]:.5f}"]
        for idx in top_idx:
            res.append(f"Node {idx}: PR={pr[idx]:.5f}")
        return "\n".join(res[1:])
        
    def get_node_details(node_id):
        node_id = int(node_id)
        df = sim_data['features_df']
        if node_id not in df.index:
            return f"Node {node_id} not found."
        
        pr = sim_data['pr_scores'][node_id]
        features = df.loc[node_id].to_dict()
        return f"PageRank: {pr:.5f}, Features: {features}"
        
    registry.register("get_graph_stats", "Get number of nodes and edges in the graph.", get_graph_stats)
    registry.register("get_top_nodes", "Get top nodes with highest PageRank. Input should be dict: {\"n\": 5}", get_top_nodes)
    registry.register("get_node_details", "Get features and PR for a specific node_id. Input dict: {\"node_id\": 0}", get_node_details)
    
    return registry


def main():
    st.title("🕸️ ML-Based PageRank Simulator + AI")
    st.write("Simulate PageRank mathematically and chat with an AI assistant to analyze the graph.")

    # SIDEBAR CONFIGURATION
    st.sidebar.header("Configuration")
    
    datasets = get_available_datasets('data')
    if not datasets:
        st.sidebar.error("No datasets found in 'data/' folder.")
        return
        
    selected_dataset = st.sidebar.selectbox("Select Dataset", datasets)
    
    # Parameters
    alpha = st.sidebar.slider("Damping Factor (Alpha)", 0.0, 1.0, 0.85, 0.05)
    max_iter = st.sidebar.number_input("Max Iterations", min_value=1, max_value=500, value=100)
    max_edges = st.sidebar.number_input("Max Edges (Sampling)", min_value=1, max_value=10000, value=2000)
    
    st.sidebar.markdown("---")
    gemini_api_key = st.sidebar.text_input("Gemini API Key (Optional, for AI Chat)", type="password")
    
    if st.sidebar.button("Run Simulation", type="primary"):
        st.session_state['run_sim'] = True
        st.session_state['params'] = (selected_dataset, alpha, max_iter, max_edges)
        
    if st.session_state.get('run_sim', False):
        params = st.session_state['params']
        with st.spinner("Loading Graph and Running Simulation..."):
            sim_data = compute_simulation(*params)
            
        if not sim_data:
            st.error("The loaded graph is empty.")
            return
            
        n_nodes = sim_data['G'].number_of_nodes()
        st.success(f"Successfully loaded {params[0]}! Nodes: {n_nodes}, Edges: {sim_data['G'].number_of_edges()}")
        
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Graph Representation", 
            "🧮 Mathematical Simulation", 
            "🤖 ML Approximation",
            "📈 Interactive Analysis",
            "💬 AI Assistant"
        ])
        
        # TAB 1
        with tab1:
            st.header("Graph Structure")
            vis_g = sim_data['G']
            if n_nodes > 100:
                vis_g = sim_data['G'].subgraph(list(sim_data['G'].nodes())[:100])
            fig, ax = plt.subplots(figsize=(10, 6))
            pos = nx.spring_layout(vis_g, seed=42)
            nx.draw_networkx_nodes(vis_g, pos, node_size=50, node_color='steelblue', ax=ax)
            nx.draw_networkx_edges(vis_g, pos, alpha=0.3, edge_color='gray', ax=ax)
            ax.set_axis_off()
            st.pyplot(fig)

        # TAB 2
        with tab2:
            st.header("Mathematical PageRank")
            col1, col2 = st.columns(2)
            slice_size = min(10, n_nodes)
            with col1:
                st.subheader("Adjacency Matrix (A)")
                st.dataframe(pd.DataFrame(sim_data['A'][:slice_size, :slice_size]), use_container_width=True)
            with col2:
                st.subheader("Stochastic Matrix (M)")
                st.dataframe(pd.DataFrame(sim_data['M'][:slice_size, :slice_size]), use_container_width=True)
                
            st.subheader("Step-by-Step Simulation")
            iter_cols = st.columns(min(5, len(sim_data['states'])))
            for i, col in enumerate(iter_cols):
                with col:
                    st.write(f"**Iteration {i}**")
                    st.dataframe(pd.DataFrame(sim_data['states'][i][:min(5, n_nodes)], columns=["PR"]), height=150)

            fig2, ax2 = plt.subplots(figsize=(10, 5))
            states_matrix = np.array(sim_data['states']).squeeze(-1)
            for n_idx in range(min(5, n_nodes)):
                ax2.plot(range(len(sim_data['states'])), states_matrix[:, n_idx], label=f"Node {n_idx}", marker='o', markersize=3)
            ax2.set_xlabel("Iteration")
            ax2.set_ylabel("PageRank Score")
            ax2.legend()
            st.pyplot(fig2)

        # TAB 3
        with tab3:
            st.header("ML Approximation of PageRank")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Mean Squared Error (MSE)", f"{sim_data['mse']:.6e}")
            with col2:
                st.metric("R² Score", f"{sim_data['r2']:.4f}")
                
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                st.subheader("Actual vs Predicted")
                fig3, ax3 = plt.subplots(figsize=(6, 5))
                ax3.scatter(sim_data['y_test'], sim_data['y_pred'], alpha=0.6, color='purple')
                ax3.set_xlabel("Actual PageRank")
                ax3.set_ylabel("Predicted PageRank")
                st.pyplot(fig3)
            with pcol2:
                if sim_data['model']:
                    st.subheader("Feature Importance")
                    fig4, ax4 = plt.subplots(figsize=(6, 5))
                    features = list(sim_data['features_df'].columns)
                    y_pos = np.arange(len(features))
                    importances = sim_data['importances']
                    sorted_idx = np.argsort(importances)
                    sorted_features = [features[i] for i in sorted_idx]
                    sorted_importances = importances[sorted_idx]
                    ax4.barh(y_pos, sorted_importances, align='center', color='teal')
                    ax4.set_yticks(y_pos, labels=sorted_features)
                    st.pyplot(fig4)

        # TAB 4
        with tab4:
            st.header("Results Summary")
            final_df = sim_data['features_df'].copy()
            final_df["Actual_PageRank"] = sim_data['pr_scores']
            if sim_data['model']:
                final_df["Predicted_PageRank"] = sim_data['model'].predict(sim_data['features_df'].values)
            st.dataframe(final_df.sort_values(by="Actual_PageRank", ascending=False), use_container_width=True)
            
        # TAB 5
        with tab5:
            st.header("💬 AI Assistant")
            st.write("Ask questions about the simulated graph, node features, or ML results! The agent will use tools to extract context and reason to find answers.")
            
            if not gemini_api_key:
                st.warning("Please enter your Gemini API Key in the sidebar to talk to the assistant.")
            else:
                if "messages" not in st.session_state:
                    st.session_state.messages = []
                
                for msg in st.session_state.messages:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
                        
                if prompt := st.chat_input("Ask a question (e.g. 'What is the PageRank of node 2?')"):
                    st.session_state.messages.append({"role": "user", "content": prompt})
                    with st.chat_message("user"):
                        st.markdown(prompt)
                        
                    with st.chat_message("assistant"):
                        with st.spinner("Agent is reasoning (ReAct loop)..."):
                            try:
                                genai.configure(api_key=gemini_api_key)
                                model = genai.GenerativeModel('gemini-2.5-flash')
                                
                                def llm_generate(prompt_str):
                                    resp = model.generate_content(prompt_str)
                                    return resp.text
                                    
                                registry = init_agent_tools(sim_data)
                                agent = ReActAgent(llm_generate, registry)
                                answer = agent.run(prompt)
                            except Exception as e:
                                answer = f"An error occurred: {str(e)}"
                                
                        st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})

if __name__ == '__main__':
    main()

