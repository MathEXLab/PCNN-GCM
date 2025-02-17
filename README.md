# PCNN-GCM: Physics Constrained-Neural Network GCM

## Introduction

Climate change is driving more frequent and intense extreme weather events, which have significant impacts on ecosystems and communities worldwide. General Circulation Models (GCMs) are essential tools for understanding and projecting climate change over various time scales. However, a major challenge for modern GCMs is accurately representing small-scale atmospheric processes—particularly cloud dynamics and convection—due to their relatively coarse spatial resolution (~50 km).

Traditional methods for addressing subgrid processes in GCMs include:

- **Subgrid Parametrization Models:** These use simplified empirical relationships or theoretical approximations to represent small-scale processes. Although computationally efficient, these models often introduce significant uncertainties into climate projections.
- **Super Parametrization Models:** By embedding high-resolution Cloud Resolving Models (CRMs) within each grid cell of a GCM, these models explicitly resolve small-scale dynamics, leading to improved accuracy. However, the high computational cost of this approach makes it impractical for long-term simulations.

Recently, hybrid modeling approaches that combine physical principles with machine learning have shown promise. By leveraging high-resolution data from CRMs, deep learning (DL) emulators can be developed to model small-scale processes more efficiently. Despite these advances, ensuring long-term simulation stability remains a critical challenge.

To address this, we introduce **CondensNet**—a novel neural network architecture that enforces a key physical constraint: water vapor saturation regulation. CondensNet is composed of two main components:

- **BasicNet:** Responsible for learning robust cloud representations.
- **ConCorrNet:** A condensation correction network that adaptively refines BasicNet's outputs to prevent water vapor oversaturation, ensuring both physical consistency and accuracy.

By integrating CondensNet with the Community Atmosphere Model (CAM), we construct the **PCNN-GCM (Physics Constrained-Neural Network GCM)** framework. This hybrid DL-GCM framework operates under real-world conditions (using prescribed sea surface temperatures, sea ice concentrations, and coupling with a land model), offering a significant step forward in achieving long-term, stable climate simulations with improved computational efficiency.

This repository contains two main modules:

- **CondensNet/**:  
  The implementation of our novel CondensNet architecture, including its submodules (BasicNet for cloud representation and ConCorrNet for condensation correction) along with training scripts and configuration files.

- **host-GCM/**:  
  A GCM framework based on NCAR CESM 1.1.1 that supports both deep learning parameterization (as implemented by CondensNet) and traditional super-parameterization approaches, forming the host component of the PCNN-GCM framework.

