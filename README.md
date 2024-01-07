# Dashboard
## Phytophthora infestans Disease Spread Simulation

### Description

This Python script (`DashSBam.py`) implements a simulation of Phytophthora infestans disease spread in a plant population. The simulation includes the ability to simulate plant growth, weather variation, disease spread, and predict disease spread. Users can interactively select different activities and visualize the results.

### Activities

#### 1. Simulate Plant Growth

- Load weather data from `df_mean.csv`.
- Utilize sigmoid functions and growth stage parameters to simulate plant growth.
- Allow users to select a specific growth period (March to June or August to November).
- Generate visualizations:
  - Number of Leaves per Plant Over Time
  - Matrix for Date
  - Maximum of Leaves
  - Line Plot for Leave Growth
  - Plant Growth Simulation (GIF)

#### 2. Simulate Weather Variation

- Load weather data from `df_mean.csv`.
- Allow users to select a specific weather period (March to June or August to November).
- Introduce variations in temperature, humidity, solar radiation, and barometric pressure.
- Generate visualizations:
  - Temperature, Humidity, Solar Radiation, and Barometric Pressure for each plant over time.

## Plant Disease Spread Simulation

This repository contains code for simulating the spread of a plant disease based on weather conditions. The simulation considers various weather attributes such as temperature, humidity, solar radiation, and barometric pressure to model the spread of the disease.

### Features

- **Circular Regions of Influence:** Visualize circular regions of influence around each plant's location based on selected weather attributes.
- **Weather Variations:** Introduce variations in temperature, humidity, solar radiation, and barometric pressure to simulate realistic weather conditions.
- **Disease Spread Simulation:** Simulate the spread of the plant disease based on infection rules, optimal weather conditions, and infection probability.
- **Interactive Visualization:** Choose and visualize different weather attributes and disease spread results over time.

### Simulation Details

The simulation includes the following steps:

1. **Weather Data Processing:** Process weather data and create matrices for temperature, humidity, solar radiation, and barometric pressure.

2. **Weather Variations:** Introduce variations in weather attributes around plant locations.

3. **Circular Regions Visualization:** Display circular regions of influence around each plant's location based on selected weather attributes.

4. **Disease Spread Simulation:** Simulate the spread of the plant disease considering infection rules and weather conditions.

5. **Interactive Visualization:** Choose weather attributes and disease spread results to visualize using an interactive interface.

### Results

The simulation generates visualizations for temperature, humidity, solar radiation, barometric pressure, and disease spread over time. You can customize the display options to focus on specific attributes and months.

### Overview

This project involves the analysis and visualization of data related to plant infections and their spread over time. The dataset is manipulated using the Pandas library in Python, and the visualizations are created using the Plotly library. The main functionalities include generating matrices, heatmaps, and line plots to better understand and interpret the infection dynamics among plants.

#### Visualization

The Streamlit web app provides the following interactive visualizations:

- **Number of Infected Leaves per Plant Over Time:** Line plot depicting the number of leaves and infected leaves for a selected plant over time.
- **Maximum Infected Number of Leaves:** Matrix and heatmap visualization displaying the maximum infected leaves for each plant.
- **Matrix of Leaves for Date:** Matrix and heatmap visualization showing the number of leaves for each plant on a selected date.
- **Matrix of Infected Leaves for Date:** Matrix and heatmap visualization illustrating the number of infected leaves for each plant on a selected date.
- **Surviving Leaves:** Matrix and heatmap visualization indicating the surviving leaves for each plant on a selected date.

## Predict Disease Spread

This project provides a tool for predicting disease spread based on infection data. The functionality includes selecting a weather period, processing infection data, encoding categorical features, and training different models for predicting infection happened, infection status, and neighbor (multi-class classification).

### Usage

1. Choose "Predict Disease Spread" from the activity selection.
2. Select the weather period (March to June or August to November).
3. Specify the number of epochs, and batch size, and choose models (Neural Network, Convolutional Neural Network).
4. Train the selected models and evaluate their performance.

### Models

The application supports three models:

- **Model 1 (Infection Happened):** Binary classification for predicting if infection happened.
- **Model 2 (Infection Status):** Binary classification for predicting infection status.
- **Model 3 (Neighbor - Multi-class):** Multi-class classification for predicting neighbors.

### Evaluation Metrics

For each selected model, you can choose to display the following evaluation metrics:

- Precision
- Recall
- F1 Score
- AUC-ROC
- Accuracy

You can also visualize various metrics over epochs, including training and validation accuracies, losses, ROC curves, and confusion matrices.

### Requirements

- Python 3.9.13
- Libraries: Streamlit, Pandas, Numpy, tqdm, Plotly, Pillow (PIL)

### Instructions

1. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

2. Run the script:

   ```bash
   streamlit run DashSBam.py
   ```

3. Open the provided URL in your web browser to interact with the simulation.

Author:

Stefany-bam

License:

This project is licensed under the GPL-3.0 License.

