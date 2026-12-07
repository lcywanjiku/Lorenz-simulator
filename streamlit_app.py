import streamlit as st
import pickle
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="Lorenz Attractor", layout="wide")
st.title("Ƒ Lorenz Attractor Interactive Simulator")
st.write("Provide starting conditions and generate a real-time chaotic trajectory.")

# User Inputs
st.sidebar.header("Initial Conditions")
x0 = st.sidebar.slider("Initial X", -50.0, 50.0, 10.0)
y0 = st.sidebar.slider("Initial Y", -50.0, 50.0, -5.0)
z0 = st.sidebar.slider("Initial Z", -50.0, 50.0, 35.0)

duration = st.sidebar.slider("Duration", 1.0, 100.0, 20.0)

# Load pre-trained model
try:
    with open('lorenz_model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    st.error("Error: lorenz_model.pkl not found! Please make sure the model file exists in the directory.")
    st.stop()

# Run simulation
if st.button("Run Simulation"):
    t, trajectory = model.predict([x0, y0, z0], duration=duration)
    x, y, z = trajectory

    # Display Interactive 3D Chart
    fig = go.Figure(data=[go.Scatter3d(x=x, y=y, z=z, mode='lines', line=dict(color='coral', width=2))])
    fig.update_layout(
        scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z'),
        margin=dict(l=0, r=0, b=0, t=40)
    )
    st.plotly_chart(fig, use_container_width=True)
