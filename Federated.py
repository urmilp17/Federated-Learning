import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import time

# Set page configuration
st.set_page_config(
    page_title="Federated Learning Demo",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("Federated Learning vs Centralized Learning Demo")
st.markdown("""
This application demonstrates the process of federated learning compared to traditional centralized learning 
using the Digits dataset. The data is split between 3 clients, and each client trains a model locally before 
aggregating the weights into a global model.
""")

# Sidebar for configuration
st.sidebar.header("Configuration")
rounds = st.sidebar.slider("Number of federation rounds", 1, 10, 5)
epochs = st.sidebar.slider("Epochs per round", 1, 5, 3)
batch_size = st.sidebar.slider("Batch size", 16, 64, 32, 16)

# Load and prepare data
@st.cache_data
def load_data():
    digits = load_digits()
    X, y = digits.data, digits.target
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    df = pd.DataFrame(X)
    df['label'] = y
    client_data = np.array_split(df.sample(frac=1, random_state=42), 3)
    return X, y, client_data

X, y, client_data = load_data()

# Model building functions
def build_model(input_dim, num_classes):
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', 
                  loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])
    return model

def federated_average(models):
    new_weights = []
    for weights in zip(*[m.get_weights() for m in models]):
        new_weights.append(np.mean(weights, axis=0))
    return new_weights

# Initialize models
input_dim = X.shape[1]
num_classes = len(np.unique(y))
global_model = build_model(input_dim, num_classes)
central_model = build_model(input_dim, num_classes)

# Create placeholders for metrics
fed_loss_placeholder = st.empty()
fed_acc_placeholder = st.empty()
central_placeholder = st.empty()
comparison_placeholder = st.empty()

# Progress bar
progress_bar = st.progress(0)
status_text = st.empty()

# Initialize history trackers
fed_history = {"loss": [], "acc": []}
central_history = {"loss": [], "acc": []}

# Create chart placeholders
fed_chart_placeholder = st.empty()
central_chart_placeholder = st.empty()
comparison_chart_placeholder = st.empty()

# Function to update charts
def update_charts():
    # Federated learning chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle('Federated Learning Progress')
    
    ax1.plot(range(1, len(fed_history["loss"]) + 1), fed_history["loss"])
    ax1.set_xlabel('Round')
    ax1.set_ylabel('Loss')
    ax1.set_title('Global Model Loss')
    ax1.grid(True)
    
    ax2.plot(range(1, len(fed_history["acc"]) + 1), fed_history["acc"])
    ax2.set_xlabel('Round')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Global Model Accuracy')
    ax2.grid(True)
    
    plt.tight_layout()
    fed_chart_placeholder.pyplot(fig)
    plt.close(fig)
    
    # Centralized learning chart (if available)
    if central_history["loss"]:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        fig.suptitle('Centralized Learning Progress')
        
        ax1.plot(range(1, len(central_history["loss"]) + 1), central_history["loss"])
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Central Model Loss')
        ax1.grid(True)
        
        ax2.plot(range(1, len(central_history["acc"]) + 1), central_history["acc"])
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Central Model Accuracy')
        ax2.grid(True)
        
        plt.tight_layout()
        central_chart_placeholder.pyplot(fig)
        plt.close(fig)
        
        # Comparison chart
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        fig.suptitle('Federated vs Centralized Learning')
        
        # Normalize x-axis for comparison
        fed_x = range(epochs, epochs * len(fed_history["loss"]) + 1, epochs)
        central_x = range(1, len(central_history["loss"]) + 1)
        
        ax1.plot(fed_x, fed_history["loss"], label='Federated')
        ax1.plot(central_x, central_history["loss"], label='Centralized')
        ax1.set_xlabel('Total Epochs')
        ax1.set_ylabel('Loss')
        ax1.set_title('Loss Comparison')
        ax1.legend()
        ax1.grid(True)
        
        ax2.plot(fed_x, fed_history["acc"], label='Federated')
        ax2.plot(central_x, central_history["acc"], label='Centralized')
        ax2.set_xlabel('Total Epochs')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Accuracy Comparison')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        comparison_chart_placeholder.pyplot(fig)
        plt.close(fig)

# Run federated learning
if st.sidebar.button("Start Training"):
    status_text.text("Starting federated learning...")
    
    for r in range(rounds):
        status_text.text(f"Federated Round {r+1}/{rounds}")
        local_models = []
        client_accuracies = []
        
        for i, data in enumerate(client_data):
            X_local = data.drop('label', axis=1).values
            y_local = data['label'].values
            
            local_model = build_model(input_dim, num_classes)
            local_model.set_weights(global_model.get_weights())
            
            history = local_model.fit(X_local, y_local, 
                                     epochs=epochs, batch_size=batch_size, verbose=0)
            
            local_models.append(local_model)
            client_accuracies.append(history.history['accuracy'][-1])
        
        # Aggregate weights
        avg_weights = federated_average(local_models)
        global_model.set_weights(avg_weights)
        
        # Evaluate global model
        loss, acc = global_model.evaluate(X, y, verbose=0)
        fed_history["loss"].append(loss)
        fed_history["acc"].append(acc)
        
        # Update progress
        progress = (r + 1) / rounds
        progress_bar.progress(progress)
        
        # Display metrics
        fed_loss_placeholder.metric("Global Model Loss", f"{loss:.4f}")
        fed_acc_placeholder.metric("Global Model Accuracy", f"{acc:.4f}")
        
        # Display client accuracies
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Client 1 Accuracy", f"{client_accuracies[0]:.4f}")
        with col2:
            st.metric("Client 2 Accuracy", f"{client_accuracies[1]:.4f}")
        with col3:
            st.metric("Client 3 Accuracy", f"{client_accuracies[2]:.4f}")
        
        # Update charts
        update_charts()
        
        # Add a small delay to visualize progress
        time.sleep(0.5)
    
    status_text.text("Federated learning completed! Starting centralized training...")
    
    # Run centralized learning
    history_central = central_model.fit(X, y, 
                                       epochs=rounds*epochs, 
                                       batch_size=batch_size, 
                                       verbose=0)
    
    # Store centralized history
    central_history["loss"] = history_central.history['loss']
    central_history["acc"] = history_central.history['accuracy']
    
    # Display final metrics
    central_loss = central_history["loss"][-1]
    central_acc = central_history["acc"][-1]
    
    central_placeholder.metric("Central Model Loss", f"{central_loss:.4f}")
    central_placeholder.metric("Central Model Accuracy", f"{central_acc:.4f}")
    
    # Compare results
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Federated Accuracy", f"{fed_history['acc'][-1]:.4f}", 
                 delta=f"{fed_history['acc'][-1]-central_acc:.4f}")
    with col2:
        st.metric("Centralized Accuracy", f"{central_acc:.4f}", 
                 delta=f"{central_acc-fed_history['acc'][-1]:.4f}")
    
    # Update charts with centralized results
    update_charts()
    
    status_text.text("Training completed!")

# Display initial instructions
else:
    st.info("Click 'Start Training' in the sidebar to begin the demonstration.")
    
    # Display sample data
    st.subheader("Sample Data from Digits Dataset")
    sample_df = pd.DataFrame(X[:5], columns=[f"feature_{i}" for i in range(X.shape[1])])
    sample_df['label'] = y[:5]
    st.dataframe(sample_df)
    
    # Display data distribution
    st.subheader("Data Distribution Across Clients")
    client_sizes = [len(client) for client in client_data]
    fig, ax = plt.subplots()
    ax.bar([f"Client {i+1}" for i in range(3)], client_sizes)
    ax.set_ylabel("Number of Samples")
    ax.set_title("Data Distribution Across Clients")
    st.pyplot(fig)

# Add some information about the models
with st.expander("Model Architecture Details"):
    st.write("""
    Both models use the same architecture:
    - Input layer: 64 features (from the Digits dataset)
    - Hidden layer 1: 64 neurons with ReLU activation
    - Hidden layer 2: 32 neurons with ReLU activation
    - Output layer: 10 neurons with Softmax activation (for 10 digit classes)
    
    The federated learning process:
    1. Data is split between 3 clients
    2. Each client trains a local model for specified epochs
    3. Model weights are averaged across all clients
    4. The global model is updated with averaged weights
    5. Process repeats for specified rounds
    """)

# Add footer
st.markdown("---")
st.markdown("**Federated Learning Demo** | Comparing distributed training with centralized approach")