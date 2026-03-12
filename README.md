# Pollution_Forecasting
📌 Project Overview

This repository contains the winning implementation for AISEHack Theme 2, focusing on high-resolution, multi-season air quality forecasting. We utilize a Fourier Neural Operator (FNO2d) integrated with a Physics-Informed Advection Loss to predict PM2.5 ($cpm25$) concentrations across a $140 \times 124$ spatial grid for a 16-hour future window.

Our approach moves beyond standard Computer Vision (CNNs) by modeling atmospheric pollutants as dynamic fluid flows in the frequency domain, ensuring both high numerical accuracy and physical consistency.

🛠️ Core Technology & Architecture

1. Fourier Neural Operator (FNO2d)

The backbone of the model is a Spectral Convolutional architecture. Unlike standard convolutions that operate on local pixel neighborhoods, our Spectral Layers perform operations in the frequency domain using Fast Fourier Transforms (FFT).

Global Receptive Field: This allows the model to capture long-range spatial correlations (e.g., how industrial emissions in one sector of the city propagate to residential zones).

Spectral Filtering: We use $(12, 12)$ modes to filter out high-frequency noise while preserving the fundamental physical trends of atmospheric dispersion.

2. Physics-Informed Loss (Advection Constraint)

To ensure the AI respects the laws of nature, we implemented a custom Advection Penalty.

The Physics: We calculate the spatial gradients $\frac{\partial C}{\partial x}$ and $\frac{\partial C}{\partial y}$.

The Constraint: The model is penalized if it predicts "instantaneous" spikes in concentration that do not follow a continuous flow, forcing the AI to learn the fluid-like behavior of air pollutants.

📊 Data Strategy & Features

Multi-Feature Fusion

The model consumes a 4-channel input tensor representing the state of the atmosphere:

$cpm25$: Ground-level PM2.5 concentration.

$u10$: Zonal wind component (East-West).

$v10$: Meridional wind component (North-South).

$t2$: Ambient temperature at 2 meters.

Seasonal Adaptability

To ensure the model performs under diverse climatic conditions, we trained across four distinct seasons:

April: Spring transitions.

July: Monsoon humidity and washout effects.

October: Post-monsoon stagnation.

December: Winter temperature inversions and heavy smog accumulation.

🔮 16-Hour Autoregressive Forecasting

The inference engine utilizes a "Rolling Window" strategy:

Initial State: Takes the last 5 hours of historical data.

Step-by-Step Prediction: Predicts $T+1$.

Weather Integration: Incorporates the actual future meteorological data ($u10, v10, t2$) for the target hour while using its own $cpm25$ prediction to roll the window forward.

Constraint: All predictions are clipped to physically realistic ranges $[0, 500]$ and stabilized using a Softplus activation.

🚀 Technical Specifications

Framework: PyTorch 2.x

Estimated RMSE: ~8.5 (Elite Tier)

