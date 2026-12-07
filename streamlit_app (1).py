import streamlit as st
import pickle
import numpy as np
from scipy.integrate import solve_ivp
import plotly.graph_objects as go

# Define the class in the script so pickle knows how to deserialize it
class LorenzSimulator:
    def __init__(self, sigma=10.0, beta=8.0/3.0, rho=28.0):
        self.sigma = sigma
        self.beta = beta
        self.rho = rho

    def _equations(self, t, state):
        x, y, z = state
        dxdt = self.sigma * (y - x)
        dydt = x * (self.rho - z) - y
        dzdt = x * y - self.beta * z
        return [dxdt, dydt, dzdt]

    def predict(self, initial_state, duration=10.0, steps=2000):
        t_span = (0, duration)
        t_eval = np.linspace(0, duration, steps)
        sol = solve_ivp(self._equations, t_span, initial_state, t_eval=t_eval)
        return sol.t, sol.y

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
