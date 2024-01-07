
# import packages 
import streamlit as st
import pandas as pd
import numpy as np
import ast
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import LearningRateScheduler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize
from tensorflow.keras.models import Sequential
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping
import plotly.graph_objects as go
from matplotlib import cm
import plotly.express as px
from PIL import Image, ImageDraw, ImageFont
import seaborn as sns
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization
from sklearn.metrics import confusion_matrix

st.title("Phytophthora infestans disease spread simulation")

select_activity = st.selectbox('What whould you like to do', ['- Selection Activity -', 'Simulate plant growth', 'Simulate weather variation', 'Simulate disease spread', 'Predict disease spread'])

if select_activity == 'Simulate plant growth':
    
    df_weather = pd.read_csv('https://raw.githubusercontent.com/Stefany-bam/Dashboard/main/df_mean.csv?token=GHSAT0AAAAAACMO5NYPXNCSHLJQU6VCCNLQZM26YRQ')

    def sigmoid(x, k=0.01, x0=0, max_target_leaves=40):
        """Calculates the sigmoid function for realistic plant growth from 0 to max_target_leaves.

        Args:
            x: The input value.
            k: The steepness of the sigmoid function.
            x0: The midpoint of the sigmoid function.
            max_target_leaves: The maximum number of target leaves.

        Returns:
            The value of the sigmoid function.
        """
        # Return the sigmoid function.
        return max_target_leaves / (1 + np.exp(-k * (x - x0)))

    # Update the growth stage steepness parameters (k) for slower growth
    first_growth_stage_k = 0.005
    second_growth_stage_k = 0.002
    third_growth_stage_k = 0.001
    fourth_growth_stage_k = 0.0005

    # Benford's Law probabilities for growth speeds
    growth_speed_probs = [0.301, 0.176, 0.125, 0.097, 0.079, 0.067, 0.058, 0.051, 0.045]
    growth_speed_probs = np.array(growth_speed_probs) / np.sum(growth_speed_probs)  # Normalize probabilities

    # Create empty lists to store the matrix snapshots for GIF creation
    matrix_snapshots = []

    # Create empty lists to store simulation data
    simulation_data = []

    df_weather_1 = df_weather.copy()

    df_weather_1['Date'] = pd.to_datetime(df_weather_1['Date'])

    # Extract the month from the 'Date' column
    df_weather['Month'] = df_weather_1['Date'].dt.month
    df_weather['Day'] = df_weather_1['Date'].dt.day

    select_month = st.selectbox('Select growth period', ['- Month Selection -', 'March to June', 'August to November'])

    # Define the list of months to filter
    if select_month == 'March to June':
        months_to_filter = [3, 4, 5, 6]
    elif select_month == 'August to November':
        months_to_filter = [8, 9, 10, 11]

    if select_month != '- Month Selection -':
        # Filter the DataFrame based on the 'Month' column
        filtered_df = df_weather[df_weather['Month'].isin(months_to_filter)]

        # Drop the 'Month' column if you don't need it anymore
        filtered_df = filtered_df.drop(columns=['Month'])

        # Add a new column called 'Days Elapsed' that counts from 1 to the last row
        filtered_df['Days Elapsed'] = filtered_df['Date'].rank(method='dense').astype(int)

        # Calculate the mean of each unique day
        daily_mean_df = filtered_df.groupby('Date').mean()

        # Create a new DataFrame with the daily means
        daily_mean_df = daily_mean_df.reset_index()

        # Calculate the total number of iterations
        total_iterations = int(len(daily_mean_df))

        # Basic timeline for growth stages (120 days)
        first_growth_stage_start = 14
        first_growth_stage_end = 30
        second_growth_stage_start = 31
        second_growth_stage_end = 45
        third_growth_stage_start = 46
        third_growth_stage_end = 90
        fourth_growth_stage_start = 91
        fourth_growth_stage_end = 120

        # Initialize the matrix with 1 leaf at the start of each planting period
        matrix = np.ones((10, 10))

        # Keep track of the number of leaves at the end of each growth stage
        prev_growth_stage_leaves = np.zeros((10, 10))

        # Iterate over each day in the weather data
        for day in tqdm(range(total_iterations), desc='Simulation Progress (March-July)', unit='day'):
            # Get weather data for the current day
            weather_data = daily_mean_df[daily_mean_df['Days Elapsed']==(day+1)]

            temperature = weather_data['AVERAGE Air Temperature DegC'].values
            humidity = weather_data['AVERAGE Relative Humidity %'].values
            wind_speed = weather_data['AVERAGE Wind Speed km/h'].values
            wind_direction = weather_data['AVERAGE Wind Direction Degs'].values
            rain_gauge = weather_data['TOTAL Rain Gauge mm'].values
            solar_radiation = weather_data['AVERAGE Solar Radiation Watts/m2'].values
            barometric_pressure = weather_data['AVERAGE Barometric Pressure hPa'].values

            # Check if weather_data is not empty
            if not weather_data.empty:
                weather_data_1 = weather_data.copy()
                weather_data_1 ['Date'] = pd.to_datetime(weather_data_1 ['Date'])

                # Extract month from the date string
                month = int(weather_data_1['Date'].dt.month.iloc[0])

                # Check if the current month is within the planting or harvesting months
                if month in months_to_filter:
                    # Simulate plant growth
                    growth_speeds = np.random.choice(range(1, 10), size=(10, 10), p=growth_speed_probs)

                    # Determine the growth stage and apply growth accordingly
                    for i in range(10):
                        for j in range(10):
                            num_leaves = matrix[i, j]

                            if day < first_growth_stage_start:
                                # Start with 0 leaves on the first day
                                target_leaves = prev_growth_stage_leaves[i, j]
                            elif first_growth_stage_start <= day < first_growth_stage_end:
                                # Calculate the target leaves using a sigmoid function for slow increase
                                target_leaves = prev_growth_stage_leaves[i, j] + sigmoid(day - first_growth_stage_start + 1, k=first_growth_stage_k, x0=0)
                            elif second_growth_stage_start <= day < second_growth_stage_end:
                                # Calculate the target leaves using a sigmoid function for slow increase
                                target_leaves = prev_growth_stage_leaves[i, j] + sigmoid(day - second_growth_stage_start + 1, k=second_growth_stage_k, x0=0)
                            elif third_growth_stage_start <= day < third_growth_stage_end:
                                # Calculate the target leaves using a sigmoid function for slow increase
                                target_leaves = prev_growth_stage_leaves[i, j] + sigmoid(day - third_growth_stage_start + 1, k=third_growth_stage_k, x0=0) 
                            elif fourth_growth_stage_start <= day < fourth_growth_stage_end:
                                # Calculate the target leaves using a sigmoid function for slow increase
                                target_leaves = prev_growth_stage_leaves[i, j] + sigmoid(day - fourth_growth_stage_start + 1, k=fourth_growth_stage_k, x0=0)  
                            
                            # Calculate the growth speed
                            growth_speed = max(0, min(target_leaves - num_leaves, growth_speeds[i, j]))
                            
                            # Apply growth speed and add 1 to ensure the minimum value is 1
                            matrix[i, j] = max(0, num_leaves + growth_speed)

                            # Update the previous growth stage leaves for the current plant
                            prev_growth_stage_leaves[i, j] = matrix[i, j]

                    # Append matrix snapshots
                    matrix_snapshots.append(matrix.copy())

                    # Store simulation data for each hour
                    #for hour in range(24):
                    for i in range(10):
                        for j in range(10):
                            simulation_data.append({
                                'Day': weather_data['Day'].values,
                                'Date': weather_data['Date'].values,
                                'Plant': f'Plant {i + 1}-{j + 1}',
                                'Number of Leaves': matrix[i, j]/8
                            })

        for key in simulation_data[0].keys():
            if isinstance(simulation_data[0][key], np.ndarray):
                simulation_data[0][key] = np.ravel(simulation_data[0][key])

        # Save the results to a CSV file
        results_of_growth = pd.DataFrame(simulation_data)

        columns_to_convert = ['Day', 'Number of Leaves']

        # Function to safely convert to float
        def safe_float_conversion(x):
            try:
                return int(x[0])
            except TypeError:
                return int(x)

        # Convert the object values to float
        for col in columns_to_convert:
            results_of_growth[col] = results_of_growth[col].apply(safe_float_conversion)

        # Convert the objects in 'Date' column to strings and then remove square brackets
        results_of_growth['Date'] = results_of_growth['Date'].apply(lambda x: str(x[0]))

        results_of_growth.to_csv('results_of_plant_growth.csv', index=False)

        # Plot plant growth 
        number_of_leaves_over_time = st.checkbox('Number of Leaves per Plant Over Time')
        matrix_for_date = st.checkbox('Matrix for Date')
        maximun_values = st.checkbox('Maximum of leaves')
        plot_leave_growth = st.checkbox('Line Plot for leave growth')
        gif_simulation = st.checkbox('Plant growth Simulation')

        if number_of_leaves_over_time:
            st.subheader('Number of Leaves per Plant Over Time')
            results_of_growth_copy = results_of_growth.copy()

            # Convert 'Date' column to datetime format
            results_of_growth_copy['Date'] = pd.to_datetime(results_of_growth_copy['Date'])

            # Create a pivot table to organize data into a matrix
            pivot_table = results_of_growth_copy.pivot(index='Plant', columns='Date', values='Number of Leaves')

            # Sort the index in descending order
            pivot_table = pivot_table.sort_index(ascending=False)

            # Plot the matrix using Plotly
            fig = go.Figure(data=go.Heatmap(z=pivot_table.values,
                                            x=pivot_table.columns,
                                            y=pivot_table.index,
                                            colorscale='Viridis'))

            # Update the layout for better spacing
            fig.update_layout(title='Number of Leaves per Plant',
                            xaxis=dict(title='Date', tickangle=45, showgrid=False),
                            yaxis=dict(title='Plant', categoryorder='total descending', showgrid=False),
                            width=800, height=1800)  # Adjust the width and height as needed

            # Show the plot
            st.plotly_chart(fig)

        # Get unique dates from the DataFrame
        unique_dates = results_of_growth['Date'].unique()

        # Create an empty list to store the matrices
        matrix_list = []

        # Define the size of the matrix (10x10) and total number of plants (10x10 = 100)
        matrix_size = 10
        total_plants = matrix_size * matrix_size

        # Loop through each unique date
        for date in unique_dates:
            # Filter the DataFrame for the current date
            date_df = results_of_growth[results_of_growth['Date'] == date]

            # Create an empty matrix with zeros
            matrix = np.zeros((matrix_size, matrix_size))

            # Loop through the DataFrame rows and fill the matrix with "Number of Leaves" values
            for _, row in date_df.iterrows():
                plant_name = row['Plant']
                row_idx, col_idx = map(int, plant_name.split(' ')[1].split('-'))
                matrix[row_idx - 1, col_idx - 1] = row['Number of Leaves']

            # Append the matrix to the list
            matrix_list.append(matrix)

        # Convert the list of matrices to a NumPy array
        matrix_array = np.array(matrix_list)

        if matrix_for_date:
            st.subheader('Matrix for Date')
            slider_value = st.slider('Select Date', 0, len(unique_dates) - 1, 0)

            option_for_display = st.multiselect('Display number of leave on ' + unique_dates[slider_value], ['Matrix','Image'])
            
            if 'Matrix' in option_for_display:
                # Print the first matrix as an example
                st.write("Matrix for Date:")
                st.write(matrix_array[slider_value])

            if 'Image' in option_for_display:
                # Create heatmap using Plotly
                heatmap = go.Figure(data=go.Heatmap(
                    z=matrix_array[slider_value],
                    colorscale='Greens',  # Specify the color map
                    colorbar=dict(title='Number of Leaves'),
                    x=[f'Plant {i + 1}' for i in range(10)],
                    y=[f'Plant {i + 1}' for i in range(10)],
                ))

                # Update layout
                heatmap.update_layout(
                    xaxis=dict(tickangle=-45),  # Rotate x-axis labels
                    title='Matrix image for Date',
                    xaxis_title='Plant Column',
                    yaxis_title='Plant Row',
                )

                # Streamlit app
                st.write('Number of Leaves Heatmap ')
                st.plotly_chart(heatmap)

        if maximun_values:
            st.subheader('Maximum of leaves')
            option_for_display_max = st.multiselect('', ['Maximum Matrix','Maximum Image'])

            # Create a matrix to store the maximum values for each plant (10x10)
            max_value_matrix = np.zeros((10, 10))

            # Iterate over each plant (from 'Plant 1-1' to 'Plant 10-10')
            for i in range(1, 11):
                for j in range(1, 11):
                    plant_name = f'Plant {i}-{j}'
                    plant_data = results_of_growth[results_of_growth['Plant'] == plant_name]
                    max_value = plant_data['Number of Leaves'].max()
                    max_value_matrix[i - 1, j - 1] = max_value

            if 'Maximum Matrix' in option_for_display_max:
                # Print the matrix showing the max value for each plant
                st.write("Maximum Value Matrix:")
                st.write(max_value_matrix)
            
            if 'Maximum Image' in option_for_display_max:
                # Create heatmap using Plotly
                heatmap_max = go.Figure(data=go.Heatmap(
                    z=max_value_matrix,
                    colorscale='Greens',  # Specify the color map
                    colorbar=dict(title='Maximum Number of Leaves'),
                    x=[f'Plant {i + 1}' for i in range(10)],
                    y=[f'Plant {i + 1}' for i in range(10)],
                ))

                # Update layout
                heatmap_max.update_layout(
                    xaxis=dict(tickangle=-45),  # Rotate x-axis labels
                    title='Maximum Number of Leaves for Each Plant',
                    xaxis_title='Plant Column',
                    yaxis_title='Plant Row',
                )

                # Streamlit app
                st.write('Max Number of Leaves Heatmap')
                st.plotly_chart(heatmap_max)

        if plot_leave_growth:
            st.subheader('Line Plot for leave growth')
            slider_value_row = st.slider('Select Row', 1, 10, 1)
            slider_value_column = st.slider('Select Column', 1, 10, 1)

            results_of_growth_copy = results_of_growth.copy()
            filtered_plant = results_of_growth_copy[results_of_growth_copy['Plant'] == 'Plant ' + str(slider_value_row) + '-' + str(slider_value_column)]

            # Create the line plot using plotly
            fig = px.line(filtered_plant, x='Date', y='Number of Leaves', markers=True, line_shape='linear', color_discrete_sequence=['blue'], labels={'Number of Leaves': 'Number of Leaves'})

            # Update the layout of the plot
            fig.update_layout(title='Number of Leaves for Plant ' + str(slider_value_row) + '-' + str(slider_value_column) + ' Over Time',
                            xaxis_title='Date',
                            yaxis_title='Number of Leaves',
                            showlegend=True,
                            legend_title_text='Legend')

            # Show the plot
            st.plotly_chart(fig)

        if gif_simulation:
            st.subheader('Plant growth Simulation')
            # Function to draw numbers and date on the matrix image
            def draw_numbers_and_date_on_matrix(image, matrix, date_str):
                draw = ImageDraw.Draw(image)
                font = ImageFont.load_default()  # You can also choose a custom font and size if needed

                for i in range(10):
                    for j in range(10):
                        num = matrix[i, j]
                        text_size = draw.textsize(str(num), font=font)
                        text_position = ((j * 40) + (20 - text_size[0] // 2), (i * 40) + (20 - text_size[1] // 2))
                        draw.text(text_position, str(num), fill=(255, 255, 255), font=font)

                # Draw date at the bottom of the image
                date_text_size = draw.textsize(date_str, font=font)
                date_position = ((10 * 40) // 2 - date_text_size[0] // 2, 10 * 40 - date_text_size[1] - 5)
                draw.text(date_position, date_str, fill=(255, 255, 255), font=font)

            # Convert the array values to integers
            matrix_array = matrix_array.astype(int)

            # Create a GIF to visualize the spread
            image_snapshots = []

            for i in range(len(matrix_array)):
                # Get the matrix for each day from the array
                matrix_total_leaves = matrix_array[i]

                # Create an image based on the matrix
                img_matrix = np.zeros((10, 10, 3), dtype=np.uint8)
                img_matrix[..., 1] = matrix_total_leaves * 5  # Green shades based on number of leaves

                # Resize the image for better visualization
                img_matrix = np.kron(img_matrix, np.ones((40, 40, 1), dtype=np.uint8))

                # Convert NumPy array to PIL Image
                img_matrix_pil = Image.fromarray(img_matrix)

                # Get the date for the current image
                date_str = str(unique_dates[i])

                # Draw numbers and date on the image
                draw_numbers_and_date_on_matrix(img_matrix_pil, matrix_total_leaves, date_str)

                # Add the image to the snapshots list
                image_snapshots.append(img_matrix_pil)

            # Save the snapshots as images and create a GIF
            gif_images = []
            for i, img_matrix in enumerate(image_snapshots):
                #img_matrix.save(f'matrix_snapshot_{i}.png')
                gif_images.append(img_matrix)

            # Save the GIF
            gif_images[0].save('leaves_progression.gif', save_all=True, append_images=gif_images[1:], optimize=False, duration=200, loop=0)

            # Display the GIF using Streamlit
            st.image('leaves_progression.gif', caption="Leaves Progression Over Time", width=None)

if select_activity == 'Simulate weather variation':
    # Load weather data
    df_weather = pd.read_csv('https://raw.githubusercontent.com/Stefany-bam/Dashboard/main/df_mean.csv?token=GHSAT0AAAAAACMO5NYPXNCSHLJQU6VCCNLQZM26YRQ')

    select_month = st.selectbox('Select weather period', ['- Month Selection -', 'March to June', 'August to November'])

    # Define the list of months to filter
    if select_month == 'March to June':
        months_to_filter = [3, 4, 5, 6]
    elif select_month == 'August to November':
        months_to_filter = [8, 9, 10, 11]

    if select_month != '- Month Selection -':
        df_weather_1 = df_weather.copy()
        df_weather_1['Date'] = pd.to_datetime(df_weather_1['Date'])

        # Extract the month from the 'Date' column
        df_weather['Month'] = df_weather_1['Date'].dt.month
        df_weather['Day'] = df_weather_1['Date'].dt.day


        # Filter the DataFrame based on the 'Month' column
        filtered_df = df_weather[df_weather['Month'].isin(months_to_filter)]

        # Drop the 'Month' column if you don't need it anymore
        filtered_df = filtered_df.drop(columns=['Month'])

        # Add a new column called 'Days Elapsed' that counts from 1 to the last row
        filtered_df['Days Elapsed'] = filtered_df['Date'].rank(method='dense').astype(int)

        daily_df = filtered_df.copy()

        # Calculate the mean of each unique day
        daily_mean_df = filtered_df.groupby('Date').mean()

        # Create a new DataFrame with the daily means
        daily_df = daily_df.reset_index()
        daily_df = daily_df.drop(columns=['index'])

        # Calculate the total number of iterations
        total_iterations = len(daily_mean_df)

        # Initialize a 10x10 matrix
        matrix_size = 10

        #total_iterations = len(daily_mean_df)

        def introduce_variations(temperature, humidity, temperature_plant_locations, humidity_plant_locations):
            for loc in temperature_plant_locations:
                x, y = loc
                distance_matrix = np.zeros((10, 10))

                # Calculate distance from each cell to the plant's location
                for i in range(10):
                    for j in range(10):
                        distance_matrix[i, j] = np.sqrt((x - i) ** 2 + (y - j) ** 2)

                # Define circular regions of influence around each plant's location
                temperature_circle_radius = np.random.uniform(1.0, 3.0)  # Varying radius for temperature
                
                # Generate random influence strengths for temperature
                temperature_influence_strength = np.random.uniform(0.05, 0.2)  # Varying temperature influence strength
                
                # Introduce variations in temperature based on the circular regions of influence
                for i in range(10):
                    for j in range(10):
                        distance = distance_matrix[i, j]
                        if distance <= temperature_circle_radius:
                            temperature_factor = (temperature_circle_radius - distance) / temperature_circle_radius * temperature_influence_strength
                            temperature_change = temperature_factor * (2 * np.random.random() - 1) * 2  # Between -2 and +2
                            temperature[i, j] += temperature_change
            
            for loc in humidity_plant_locations:
                x, y = loc
                distance_matrix = np.zeros((10, 10))

                # Calculate distance from each cell to the plant's location
                for i in range(10):
                    for j in range(10):
                        distance_matrix[i, j] = np.sqrt((x - i) ** 2 + (y - j) ** 2)

                # Define circular regions of influence around each plant's location
                humidity_circle_radius = np.random.uniform(0.5, 2.0)  # Varying radius for humidity
                
                # Generate random influence strengths for humidity
                humidity_influence_strength = np.random.uniform(0.02, 0.1)  # Varying humidity influence strength
                
                # Introduce variations in humidity based on the circular regions of influence
                for i in range(10):
                    for j in range(10):
                        distance = distance_matrix[i, j]
                        if distance <= humidity_circle_radius:
                            humidity_factor = (humidity_circle_radius - distance) / humidity_circle_radius * humidity_influence_strength
                            humidity[i, j] += humidity_factor

            return temperature, humidity

        def introduce_weather_variations(solar_radiation, barometric_pressure, solar_plant_locations, pressure_plant_locations):
            for loc in solar_plant_locations:
                x, y = loc
                distance_matrix = np.zeros((10, 10))

                # Calculate distance from each cell to the plant's location
                for i in range(10):
                    for j in range(10):
                        distance_matrix[i, j] = np.sqrt((x - i) ** 2 + (y - j) ** 2)

                # Define circular regions of influence around each plant's location
                solar_circle_radius = np.random.uniform(1.0, 3.0)  # Varying radius for solar radiation
                
                # Generate random influence strengths for solar radiation
                solar_influence_strength = np.random.uniform(5, 20)  # Varying solar radiation influence strength
                
                # Introduce variations in solar radiation based on the circular regions of influence
                for i in range(10):
                    for j in range(10):
                        distance = distance_matrix[i, j]
                        if distance <= solar_circle_radius:
                            solar_factor = (solar_circle_radius - distance) / solar_circle_radius * solar_influence_strength
                            solar_change = solar_factor * (2 * np.random.random() - 1) * 2  # Between -2 and +2
                            solar_radiation[i, j] += solar_change
            
            for loc in pressure_plant_locations:
                x, y = loc
                distance_matrix = np.zeros((10, 10))

                # Calculate distance from each cell to the plant's location
                for i in range(10):
                    for j in range(10):
                        distance_matrix[i, j] = np.sqrt((x - i) ** 2 + (y - j) ** 2)

                # Define circular regions of influence around each plant's location
                pressure_circle_radius = np.random.uniform(0.5, 2.0)  # Varying radius for barometric pressure
                
                # Generate random influence strengths for barometric pressure
                pressure_influence_strength = np.random.uniform(1, 5)  # Varying barometric pressure influence strength
                
                # Introduce variations in barometric pressure based on the circular regions of influence
                for i in range(10):
                    for j in range(10):
                        distance = distance_matrix[i, j]
                        if distance <= pressure_circle_radius:
                            pressure_factor = (pressure_circle_radius - distance) / pressure_circle_radius * pressure_influence_strength
                            pressure_change = pressure_factor * (2 * np.random.random() - 1) * 2  # Between -2 and +2
                            barometric_pressure[i, j] += pressure_change

            return solar_radiation, barometric_pressure

        # Create empty lists to store the temperature and humidity matrices for each day
        weather_matrices = []

        # Calculate the total number of iterations
        total_iterations = len(daily_mean_df)

        for iteration in range(total_iterations):
            weather_date = daily_df[daily_df['Days Elapsed'] == (iteration + 1)] # Get data for the current hour of the day's iteration
            
            for hour in range(24): 
                # Update initial matrices for the current day and hour
                weather_data = weather_date.iloc[hour]
                initial_temperature = weather_data['AVERAGE Air Temperature DegC']
                initial_solar_radiation = weather_data['AVERAGE Solar Radiation Watts/m2']
                initial_pressure = weather_data['AVERAGE Barometric Pressure hPa']
                
                temperature_matrix = np.ones((10, 10)) * initial_temperature
                humidity_matrix = np.ones((10, 10)) * weather_data['AVERAGE Relative Humidity %']
                solar_matrix = np.ones((10, 10)) * initial_solar_radiation
                pressure_matrix = np.ones((10, 10)) * initial_pressure

                # Generate a random number of plant locations for temperature (between 1 and 100)
                num_temperature_locations = np.random.randint(1, 101)

                # Generate a random number of plant locations for humidity (between 1 and 100)
                num_humidity_locations = np.random.randint(1, 101)

                # Generate a random number of plant locations for solar radiation (between 1 and 100)
                num_solar_locations = np.random.randint(1, 101)

                # Generate a random number of plant locations for barometric pressure (between 1 and 100)
                num_pressure_locations = np.random.randint(1, 101)

                # Generate random plant locations as tuples of (x, y) coordinates for temperature
                max_coordinate = 9  # Maximum index for a 10x10 matrix
                temperature_plant_locations = [(np.random.randint(0, max_coordinate + 1), np.random.randint(0, max_coordinate + 1)) for _ in range(num_temperature_locations)]

                # Generate random plant locations as tuples of (x, y) coordinates for humidity
                humidity_plant_locations = [(np.random.randint(0, max_coordinate + 1), np.random.randint(0, max_coordinate + 1)) for _ in range(num_humidity_locations)]

                # Generate random plant locations as tuples of (x, y) coordinates for solar radiation
                solar_plant_locations = [(np.random.randint(0, max_coordinate + 1), np.random.randint(0, max_coordinate + 1)) for _ in range(num_solar_locations)]

                # Generate random plant locations as tuples of (x, y) coordinates for barometric pressure
                pressure_plant_locations = [(np.random.randint(0, max_coordinate + 1), np.random.randint(0, max_coordinate + 1)) for _ in range(num_pressure_locations)]
                    
                # Introduce variations in weather and humidity based on the random plant locations
                temperature_matrix, humidity_matrix = introduce_variations(
                    temperature_matrix, humidity_matrix, temperature_plant_locations, humidity_plant_locations
                )

                solar_matrix, pressure_matrix = introduce_weather_variations(
                    solar_matrix, pressure_matrix, solar_plant_locations, pressure_plant_locations
                )     
                
                # Ensure variations stay within the range of +2 and -2 of the initial temperature
                temperature_matrix = np.clip(temperature_matrix, initial_temperature - 2, initial_temperature + 2)

                # Store the temperature and humidity matrices for the current day
                for i in range(10):
                    for j in range(10):
                        weather_matrices.append({
                            'Day': weather_data['Day'],
                            'Date': weather_data['Date'],
                            'Time': weather_data['Time'],
                            'Hour': hour + 1,
                            'Plant': f'Plant {i + 1}-{j + 1}',
                            'Temperature of Plant': round(temperature_matrix[i, j], 2),
                            'Humidity of Plant': round(humidity_matrix[i, j], 2),
                            'Solar Radiation of Plant': round(solar_matrix[i, j], 2),
                            'Barometric Pressure of Plant': round(pressure_matrix[i, j], 2)
                            })

        for key in weather_matrices[0].keys():
            if isinstance(weather_matrices[0][key], np.ndarray):
                weather_matrices[0][key] = np.ravel(weather_matrices[0][key])

        results_weather_matrices = pd.DataFrame(weather_matrices)

        display_weather_regions = st.checkbox('Display circular regions of influence around each plant\'s location')

        if display_weather_regions:
            # Initialize a 10x10 matrix
            matrix_size = 10

            slider_value = st.slider('Select Date', 1, total_iterations, 1)
            weather_data = daily_df[daily_df['Days Elapsed'] == slider_value]

            def introduce_variations(temperature, humidity, temperature_plant_locations, humidity_plant_locations):
                for loc in temperature_plant_locations:
                    x, y = loc
                    distance_matrix = np.zeros((10, 10))

                    # Calculate distance from each cell to the plant's location
                    for i in range(10):
                        for j in range(10):
                            distance_matrix[i, j] = np.sqrt((x - i) ** 2 + (y - j) ** 2)

                    # Define circular regions of influence around each plant's location
                    temperature_circle_radius = np.random.uniform(1.0, 3.0)  # Varying radius for temperature
                    
                    # Generate random influence strengths for temperature
                    temperature_influence_strength = np.random.uniform(0.05, 0.2)  # Varying temperature influence strength
                    
                    # Introduce variations in temperature based on the circular regions of influence
                    for i in range(10):
                        for j in range(10):
                            distance = distance_matrix[i, j]
                            if distance <= temperature_circle_radius:
                                temperature_factor = (temperature_circle_radius - distance) / temperature_circle_radius * temperature_influence_strength
                                temperature_change = temperature_factor * (2 * np.random.random() - 1) * 2  # Between -2 and +2
                                temperature[i, j] += temperature_change
                
                for loc in humidity_plant_locations:
                    x, y = loc
                    distance_matrix = np.zeros((10, 10))

                    # Calculate distance from each cell to the plant's location
                    for i in range(10):
                        for j in range(10):
                            distance_matrix[i, j] = np.sqrt((x - i) ** 2 + (y - j) ** 2)

                    # Define circular regions of influence around each plant's location
                    humidity_circle_radius = np.random.uniform(0.5, 2.0)  # Varying radius for humidity
                    
                    # Generate random influence strengths for humidity
                    humidity_influence_strength = np.random.uniform(0.02, 0.1)  # Varying humidity influence strength
                    
                    # Introduce variations in humidity based on the circular regions of influence
                    for i in range(10):
                        for j in range(10):
                            distance = distance_matrix[i, j]
                            if distance <= humidity_circle_radius:
                                humidity_factor = (humidity_circle_radius - distance) / humidity_circle_radius * humidity_influence_strength
                                humidity[i, j] += humidity_factor

                return temperature, humidity

            def introduce_weather_variations(solar_radiation, barometric_pressure, solar_plant_locations, pressure_plant_locations):
                for loc in solar_plant_locations:
                    x, y = loc
                    distance_matrix = np.zeros((10, 10))

                    # Calculate distance from each cell to the plant's location
                    for i in range(10):
                        for j in range(10):
                            distance_matrix[i, j] = np.sqrt((x - i) ** 2 + (y - j) ** 2)

                    # Define circular regions of influence around each plant's location
                    solar_circle_radius = np.random.uniform(1.0, 3.0)  # Varying radius for solar radiation
                    
                    # Generate random influence strengths for solar radiation
                    solar_influence_strength = np.random.uniform(5, 20)  # Varying solar radiation influence strength
                    
                    # Introduce variations in solar radiation based on the circular regions of influence
                    for i in range(10):
                        for j in range(10):
                            distance = distance_matrix[i, j]
                            if distance <= solar_circle_radius:
                                solar_factor = (solar_circle_radius - distance) / solar_circle_radius * solar_influence_strength
                                solar_change = solar_factor * (2 * np.random.random() - 1) * 2  # Between -2 and +2
                                solar_radiation[i, j] += solar_change
                
                for loc in pressure_plant_locations:
                    x, y = loc
                    distance_matrix = np.zeros((10, 10))

                    # Calculate distance from each cell to the plant's location
                    for i in range(10):
                        for j in range(10):
                            distance_matrix[i, j] = np.sqrt((x - i) ** 2 + (y - j) ** 2)

                    # Define circular regions of influence around each plant's location
                    pressure_circle_radius = np.random.uniform(0.5, 2.0)  # Varying radius for barometric pressure
                    
                    # Generate random influence strengths for barometric pressure
                    pressure_influence_strength = np.random.uniform(1, 5)  # Varying barometric pressure influence strength
                    
                    # Introduce variations in barometric pressure based on the circular regions of influence
                    for i in range(10):
                        for j in range(10):
                            distance = distance_matrix[i, j]
                            if distance <= pressure_circle_radius:
                                pressure_factor = (pressure_circle_radius - distance) / pressure_circle_radius * pressure_influence_strength
                                pressure_change = pressure_factor * (2 * np.random.random() - 1) * 2  # Between -2 and +2
                                barometric_pressure[i, j] += pressure_change

                return solar_radiation, barometric_pressure

            # Update initial matrices for the current day and hour
            weather_data = weather_date.iloc[hour]
            initial_temperature = weather_data['AVERAGE Air Temperature DegC']
            initial_solar_radiation = weather_data['AVERAGE Solar Radiation Watts/m2']
            initial_pressure = weather_data['AVERAGE Barometric Pressure hPa']

            temperature_matrix = np.ones((10, 10)) * initial_temperature
            humidity_matrix = np.ones((10, 10)) * weather_data['AVERAGE Relative Humidity %']
            solar_matrix = np.ones((10, 10)) * initial_solar_radiation
            pressure_matrix = np.ones((10, 10)) * initial_pressure

            # Generate a random number of plant locations for temperature (between 1 and 100)
            num_temperature_locations = np.random.randint(1, 101)

            # Generate a random number of plant locations for humidity (between 1 and 100)
            num_humidity_locations = np.random.randint(1, 101)

            # Generate a random number of plant locations for solar radiation (between 1 and 100)
            num_solar_locations = np.random.randint(1, 101)

            # Generate a random number of plant locations for barometric pressure (between 1 and 100)
            num_pressure_locations = np.random.randint(1, 101)

            # Generate random plant locations as tuples of (x, y) coordinates for temperature
            max_coordinate = 9  # Maximum index for a 10x10 matrix
            temperature_plant_locations = [(np.random.randint(0, max_coordinate + 1), np.random.randint(0, max_coordinate + 1)) for _ in range(num_temperature_locations)]

            # Generate random plant locations as tuples of (x, y) coordinates for humidity
            humidity_plant_locations = [(np.random.randint(0, max_coordinate + 1), np.random.randint(0, max_coordinate + 1)) for _ in range(num_humidity_locations)]

            # Generate random plant locations as tuples of (x, y) coordinates for solar radiation
            solar_plant_locations = [(np.random.randint(0, max_coordinate + 1), np.random.randint(0, max_coordinate + 1)) for _ in range(num_solar_locations)]

            # Generate random plant locations as tuples of (x, y) coordinates for barometric pressure
            pressure_plant_locations = [(np.random.randint(0, max_coordinate + 1), np.random.randint(0, max_coordinate + 1)) for _ in range(num_pressure_locations)]
                
            # Introduce variations in weather and humidity based on the random plant locations
            temperature_matrix, humidity_matrix = introduce_variations(
                temperature_matrix, humidity_matrix, temperature_plant_locations, humidity_plant_locations
            )

            solar_matrix, pressure_matrix = introduce_weather_variations(
                solar_matrix, pressure_matrix, solar_plant_locations, pressure_plant_locations
            )

            option_for_weather_regions = st.multiselect('Choose weather attributes', ['Temperature region','Humidity region', 'Solar Radiation region', 'Barometric region'])

            if 'Temperature region' in option_for_weather_regions:
                # Ensure variations stay within the range of +2 and -2 of the initial temperature
                temperature_matrix = np.clip(temperature_matrix, initial_temperature - 2, initial_temperature + 2)

                # Create a layout with circles representing regions of influence for temperature
                circle_shapes_temp = [
                    dict(
                        type='circle',
                        x0=x - radius,
                        y0=y - radius,
                        x1=x + radius,
                        y1=y + radius,
                        line=dict(color='red'),
                        fillcolor='rgba(255, 0, 0, 0.1)',
                    )
                    for (x, y), radius in zip(temperature_plant_locations, np.random.uniform(1.0, 3.0, num_temperature_locations))
                ]

                # Visualize the temperature matrix using Plotly
                fig_temp = px.imshow(temperature_matrix, color_continuous_scale='hot')

                fig_temp.update_layout(title="Temperature Matrix", shapes=circle_shapes_temp)

                st.write("Number of Temperature Plant Locations:", num_temperature_locations)
                st.plotly_chart(fig_temp)

            if 'Humidity region' in option_for_weather_regions:
                # Create a layout with circles representing regions of influence for humidity
                circle_shapes_humidity = [
                    dict(
                        type='circle',
                        x0=x - radius,
                        y0=y - radius,
                        x1=x + radius,
                        y1=y + radius,
                        line=dict(color='blue'),
                        fillcolor='rgba(0, 0, 255, 0.1)',
                    )
                    for (x, y), radius in zip(humidity_plant_locations, np.random.uniform(0.5, 2.0, num_humidity_locations))
                ]

                # Visualize the humidity matrix using Plotly
                fig_humidity = px.imshow(humidity_matrix, color_continuous_scale='blues')
                
                fig_humidity.update_layout(title="Humidity Matrix", shapes=circle_shapes_humidity)

                st.write("Number of Humidity Plant Locations:", num_humidity_locations)
                st.plotly_chart(fig_humidity)

            if 'Solar Radiation region' in option_for_weather_regions:
                # Create a layout with circles representing regions of influence for solar radiation
                circle_shapes_solar = [
                    dict(
                        type='circle',
                        x0=x - radius,
                        y0=y - radius,
                        x1=x + radius,
                        y1=y + radius,
                        line=dict(color='orange'),
                        fillcolor='rgba(255, 165, 0, 0.1)',
                    )
                    for (x, y), radius in zip(solar_plant_locations, np.random.uniform(1.0, 3.0, num_solar_locations))
                ]

                # Visualize the solar radiation matrix using Plotly
                fig_solar = px.imshow(solar_matrix, color_continuous_scale='YlOrBr')

                fig_solar.update_layout(title="Solar Radiation Matrix", shapes=circle_shapes_solar)

                st.write("Number of Solar Plant Locations:", num_solar_locations)
                st.plotly_chart(fig_solar)

            if 'Barometric region' in option_for_weather_regions:
                # Create a layout with circles representing regions of influence for barometric pressure
                circle_shapes_pressure = [
                    dict(
                        type='circle',
                        x0=x - radius,
                        y0=y - radius,
                        x1=x + radius,
                        y1=y + radius,
                        line=dict(color='green'),
                        fillcolor='rgba(0, 128, 0, 0.1)',
                    )
                    for (x, y), radius in zip(pressure_plant_locations, np.random.uniform(0.5, 2.0, num_pressure_locations))
                ]

                # Visualize the barometric pressure matrix using Plotly
                fig_pressure = px.imshow(pressure_matrix, color_continuous_scale='Greens')

                fig_pressure.update_layout(title="Barometric Pressure Matrix", shapes=circle_shapes_pressure)

                st.write("Number of Pressure Plant Locations:", num_pressure_locations)
                st.plotly_chart(fig_pressure)

        option_for_weather_display = st.multiselect('Choose weather ', ['Temperature results', 'Humidity results', 'Solar Radiation results', 'Barometric results'])


if select_activity == 'Simulate disease spread':
    # load data
    New_weather_data_August_November_part_1 = pd.read_csv('https://raw.githubusercontent.com/Stefany-bam/Dashboard/main/New_weather_data_August_November_first_half.csv?token=GHSAT0AAAAAACMO5NYOLPQDESSL5FX5EQUMZM266DA')
    New_weather_data_August_November_part_2 = pd.read_csv('https://raw.githubusercontent.com/Stefany-bam/Dashboard/main/New_weather_data_August_November_second_half.csv?token=GHSAT0AAAAAACMO5NYPVSKXDCMUJ2XZDFUYZM266RA')
    New_weather_data_August_November = pd.concat([New_weather_data_August_November_part_1, New_weather_data_August_November_part_2], ignore_index=True)
    New_weather_data_March_June_part_1 = pd.read_csv('https://raw.githubusercontent.com/Stefany-bam/Dashboard/main/New_weather_data_March_June_first_half.csv?token=GHSAT0AAAAAACMO5NYPL7DXVYS4QA2RE6JGZM27AHA')
    New_weather_data_March_June_part_2 = pd.read_csv('https://raw.githubusercontent.com/Stefany-bam/Dashboard/main/New_weather_data_March_June_second_half.csv?token=GHSAT0AAAAAACMO5NYPKLEUO3GMODSR4ZE4ZM27ARA')
    New_weather_data_March_June = pd.concat([New_weather_data_March_June_part_1, New_weather_data_March_June_part_2], ignore_index=True)
    df_weather = pd.read_csv('https://raw.githubusercontent.com/Stefany-bam/Dashboard/main/df_mean.csv?token=GHSAT0AAAAAACMO5NYPXNCSHLJQU6VCCNLQZM26YRQ')

    def sigmoid(x, k=0.01, x0=0, max_target_leaves=40):
        """Calculates the sigmoid function for realistic plant growth from 0 to max_target_leaves.

        Args:
            x: The input value.
            k: The steepness of the sigmoid function.
            x0: The midpoint of the sigmoid function.
            max_target_leaves: The maximum number of target leaves.

        Returns:
            The value of the sigmoid function.
        """
        # Return the sigmoid function.
        return max_target_leaves / (1 + np.exp(-k * (x - x0)))

    # Update the growth stage steepness parameters (k) for slower growth
    first_growth_stage_k = 0.005
    second_growth_stage_k = 0.002
    third_growth_stage_k = 0.001
    fourth_growth_stage_k = 0.0005

    # Benford's Law probabilities for growth speeds
    growth_speed_probs = [0.301, 0.176, 0.125, 0.097, 0.079, 0.067, 0.058, 0.051, 0.045]
    growth_speed_probs = np.array(growth_speed_probs) / np.sum(growth_speed_probs)  # Normalize probabilities

    # Create empty lists to store the matrix snapshots for GIF creation
    matrix_snapshots_A = []

    # Create empty lists to store simulation data
    simulation_data_A = []

    df_weather_1 = df_weather.copy()

    df_weather_1['Date'] = pd.to_datetime(df_weather_1['Date'])

    # Extract the month from the 'Date' column
    df_weather['Month'] = df_weather_1['Date'].dt.month
    df_weather['Day'] = df_weather_1['Date'].dt.day

    select_month = st.selectbox('Select weather period', ['- Month Selection -', 'March to June', 'August to November'])

    # Define the list of months to filter
    if select_month == 'March to June':
        months_to_filter = [3, 4, 5, 6]
        a = 1
    elif select_month == 'August to November':
        months_to_filter = [8, 9, 10, 11]
        a = 2

    if select_month != '- Month Selection -':
    ##################################################################################
        # Filter the DataFrame based on the 'Month' column
        filtered_df_A = df_weather[df_weather['Month'].isin(months_to_filter)]

        # Drop the 'Month' column if you don't need it anymore
        filtered_df_A = filtered_df_A.drop(columns=['Month'])

        # Add a new column called 'Days Elapsed' that counts from 1 to the last row
        filtered_df_A['Days Elapsed'] = filtered_df_A['Date'].rank(method='dense').astype(int)

        # Calculate the mean of each unique day
        daily_mean_df_A = filtered_df_A.groupby('Date').mean()

        # Create a new DataFrame with the daily means
        daily_mean_df_A = daily_mean_df_A.reset_index()

        # Calculate the total number of iterations
        total_iterations_A = int(len(daily_mean_df_A))

        # Basic timeline for growth stages (120 days)
        first_growth_stage_start = 14
        first_growth_stage_end = 30
        second_growth_stage_start = 31
        second_growth_stage_end = 45
        third_growth_stage_start = 46
        third_growth_stage_end = 90
        fourth_growth_stage_start = 91
        fourth_growth_stage_end = 120

        # Initialize the matrix with 1 leaf at the start of each planting period
        matrix_1 = np.ones((10, 10))

        # Keep track of the number of leaves at the end of each growth stage
        prev_growth_stage_leaves = np.zeros((10, 10))

        # Iterate over each day in the weather data
        for day in tqdm(range(total_iterations_A), desc='Simulation Progress (March-July)', unit='day'):
            # Get weather data for the current day
            weather_data_A = daily_mean_df_A[daily_mean_df_A['Days Elapsed']==(day+1)]

            temperature = weather_data_A['AVERAGE Air Temperature DegC'].values
            humidity = weather_data_A['AVERAGE Relative Humidity %'].values
            wind_speed = weather_data_A['AVERAGE Wind Speed km/h'].values
            wind_direction = weather_data_A['AVERAGE Wind Direction Degs'].values
            rain_gauge = weather_data_A['TOTAL Rain Gauge mm'].values
            solar_radiation = weather_data_A['AVERAGE Solar Radiation Watts/m2'].values
            barometric_pressure = weather_data_A['AVERAGE Barometric Pressure hPa'].values

            # Check if weather_data is not empty
            if not weather_data_A.empty:
                weather_data_1 = weather_data_A.copy()
                weather_data_1 ['Date'] = pd.to_datetime(weather_data_1 ['Date'])

                # Extract month from the date string
                month = int(weather_data_1['Date'].dt.month.iloc[0])

                # Check if the current month is within the planting or harvesting months
                if month in months_to_filter:
                    # Simulate plant growth
                    growth_speeds = np.random.choice(range(1, 10), size=(10, 10), p=growth_speed_probs)

                    # Determine the growth stage and apply growth accordingly
                    for i in range(10):
                        for j in range(10):
                            num_leaves = matrix_1[i, j]

                            if day < first_growth_stage_start:
                                # Start with 0 leaves on the first day
                                target_leaves = prev_growth_stage_leaves[i, j]
                            elif first_growth_stage_start <= day < first_growth_stage_end:
                                # Calculate the target leaves using a sigmoid function for slow increase
                                target_leaves = prev_growth_stage_leaves[i, j] + sigmoid(day - first_growth_stage_start + 1, k=first_growth_stage_k, x0=0)
                            elif second_growth_stage_start <= day < second_growth_stage_end:
                                # Calculate the target leaves using a sigmoid function for slow increase
                                target_leaves = prev_growth_stage_leaves[i, j] + sigmoid(day - second_growth_stage_start + 1, k=second_growth_stage_k, x0=0)
                            elif third_growth_stage_start <= day < third_growth_stage_end:
                                # Calculate the target leaves using a sigmoid function for slow increase
                                target_leaves = prev_growth_stage_leaves[i, j] + sigmoid(day - third_growth_stage_start + 1, k=third_growth_stage_k, x0=0) 
                            elif fourth_growth_stage_start <= day < fourth_growth_stage_end:
                                # Calculate the target leaves using a sigmoid function for slow increase
                                target_leaves = prev_growth_stage_leaves[i, j] + sigmoid(day - fourth_growth_stage_start + 1, k=fourth_growth_stage_k, x0=0)  
                            
                            # Calculate the growth speed
                            growth_speed = max(0, min(target_leaves - num_leaves, growth_speeds[i, j]))
                            
                            # Apply growth speed and add 1 to ensure the minimum value is 1
                            matrix_1[i, j] = max(0, num_leaves + growth_speed)

                            # Update the previous growth stage leaves for the current plant
                            prev_growth_stage_leaves[i, j] = matrix_1[i, j]

                    # Append matrix snapshots
                    matrix_snapshots_A.append(matrix_1.copy())

                    # Store simulation data for each hour
                    #for hour in range(24):
                    for i in range(10):
                        for j in range(10):
                            simulation_data_A.append({
                                'Day': weather_data_1['Day'].values,
                                'Date': weather_data_1['Date'].values,
                                'Plant': f'Plant {i + 1}-{j + 1}',
                                'Number of Leaves': matrix_1[i, j]/8
                            })

        for key in simulation_data_A[0].keys():
            if isinstance(simulation_data_A[0][key], np.ndarray):
                simulation_data_A[0][key] = np.ravel(simulation_data_A[0][key])

        # Save the results to a CSV file
        results_of_growth = pd.DataFrame(simulation_data_A)

        columns_to_convert_A = ['Day', 'Number of Leaves']

        # Function to safely convert to float
        def safe_float_conversion(x):
            try:
                return int(x[0])
            except TypeError:
                return int(x)

        # Convert the object values to float
        for col in columns_to_convert_A:
            results_of_growth[col] = results_of_growth[col].apply(safe_float_conversion)

        # Convert the objects in 'Date' column to strings and then remove square brackets
        results_of_growth['Date'] = results_of_growth['Date'].apply(lambda x: str(x[0]))

        # Splitting the 'Date' column based on 'T'
        results_of_growth[['Date', 'Times']] = results_of_growth['Date'].str.split('T', expand=True)
        results_of_growth = results_of_growth.drop(columns=['Times'])

    ######################################################################################################
        
        # Define the list of months to filter
        if a == 1:
            weather_data = New_weather_data_March_June.merge(results_of_growth[['Date', 'Plant', 'Number of Leaves']],
                                        on=['Date', 'Plant'], how='left')
        elif a == 2:
            weather_data = New_weather_data_August_November.merge(results_of_growth[['Date', 'Plant', 'Number of Leaves']],
                                            on=['Date', 'Plant'], how='left')

            # Load weather data
        df_weather_11 = weather_data.copy()

        # Create empty lists to store simulation data
        simulation_data = []

        df_weather_2 = df_weather_11.copy()

        df_weather_2['Date'] = pd.to_datetime(df_weather_2['Date'])

        # Extract the month from the 'Date' column
        df_weather_11['Month'] = df_weather_2['Date'].dt.month
        df_weather_11['Day'] = df_weather_2['Date'].dt.day

        # Filter the DataFrame based on the 'Month' column
        filtered_df_B = df_weather_11[df_weather_11['Month'].isin(months_to_filter)]

        # Drop the 'Month' column
        filtered_df_B = filtered_df_B.drop(columns=['Month'])

        # Add a new column called 'Days Elapsed' that counts from 1 to the last row
        filtered_df_B['Days Elapsed'] = filtered_df_B['Date'].rank(method='dense').astype(int)

        # Create a 10x10 matrix to represent the plants
        matrix_size = 10
        plant_matrix = np.zeros((matrix_size, matrix_size), dtype=int)

        # Initialize the plant matrix with infection status
        infected_leaves_matrix = np.zeros((matrix_size, matrix_size), dtype=int)
        total_leaves_matrix = np.zeros((matrix_size, matrix_size), dtype=int)

        infection_rules = {
            '10_27': {'temperature_range': (10, 27), 'base_infection_hours': 12}
        }

        def calculate_infection_hours(temperature, humidity):
            """Calculates the number of consecutive infection hours based on temperature and relative humidity."""
            for rule_key, rule in infection_rules.items():
                min_temp, max_temp = rule['temperature_range']
                if min_temp <= temperature <= max_temp and humidity > 90:
                    # Introduce variability in infection hours
                    variability_factor = np.random.uniform(0.8, 1.2)  # Adjust the range as needed
                    infection_hours = int(rule['base_infection_hours'] * variability_factor)
                    return infection_hours
            return 0

        def calculate_spread_probability(optimal_weather_conditions):
            """Calculates the probability of disease spread based on weather conditions."""
            if optimal_weather_conditions == True:
                return round(np.random.uniform(0.5, 0.9), 1)  # Higher probability when conditions are optimal
            else:
                return round(np.random.uniform(0.1, 0.2), 1)  # Lower probability when conditions are not optimal

        # Iterate over each unique plant and day
        for plant_row in tqdm(range(matrix_size), desc="Plant Rows"):
            for plant_col in tqdm(range(matrix_size), desc="Plant Columns", leave=False):
                
                plant_id = f"Plant {plant_row + 1}-{plant_col + 1}"
                plant_data = filtered_df_B[filtered_df_B['Plant'] == plant_id]

                num_infected_leaves = 0
                consecutive_infection_hours = 0

                plant_x, plant_y = plant_row, plant_col

                for _, row in plant_data.iterrows():
                    # Initialize variables
                    infection_happened = False
                    infection_spread = False
                    infected_neighbors = False 

                    temperature = row['Temperature of Plant']
                    humidity = row['Humidity of Plant']
                    total_leaves_matrix[plant_x, plant_y] = row['Number of Leaves']

                    # Calculate the number of infection hours for the current data point
                    infection_hours = calculate_infection_hours(temperature, humidity)
                    
                    if infection_hours > 0:
                        consecutive_infection_hours += 1
                    else:
                        consecutive_infection_hours = 0
                        infection_happened = False
                    
                    consecutive_infection_hours_counter = consecutive_infection_hours

                    # Check if consecutive infection hours criteria are met
                    if (infection_hours > 0) and (consecutive_infection_hours >= infection_hours) and (total_leaves_matrix[plant_x, plant_y] > 0):
                        optimal_weather_conditions = True
                        spread_probability = calculate_spread_probability(optimal_weather_conditions)

                        # Simulate disease spread
                        if round(np.random.rand(), 1) < spread_probability:
                            # Generate a random number with 30% probability
                            if np.random.rand() < 0.30:
                                num_infected_leaves = min(total_leaves_matrix[plant_x, plant_y], infected_leaves_matrix[plant_x, plant_y] + 1)
                                infected_leaves_matrix[plant_x, plant_y] = num_infected_leaves
                                infection_happened = True 
                            
                        if infected_leaves_matrix[plant_x, plant_y] > 0:
                            # Simulate disease spread to neighboring plants
                            if round(np.random.rand(), 1) < spread_probability:
                                # Generate a random number with 30% probability
                                if np.random.rand() < 0.30:
                                    # Spread infection to neighboring plants
                                    infected_neighbors = []  # Store coordinates of infected neighboring plants
                                    for r in range(max(0, plant_x - 1), min(plant_x + 2, matrix_size)):
                                        for c in range(max(0, plant_y - 1), min(plant_y + 2, matrix_size)):
                                            if (r, c) != (plant_x, plant_y): # and (infected_leaves_matrix[Row, Col] > 0):
                                                if round(np.random.rand(), 1) < spread_probability:
                                                    num_infected_leaves = min(total_leaves_matrix[r, c], infected_leaves_matrix[r, c] + 1)
                                                    infected_leaves_matrix[r, c] = num_infected_leaves
                                                    infected_neighbors.append(f"True Plant {r + 1}-{c + 1}") # Spread to Plant
                                                else:
                                                    infected_neighbors.append(f"False Plant {r + 1}-{c + 1}") # Not spread to Plant
                                            else:
                                                infected_neighbors.append(f"False Plant {r + 1}-{c + 1}") # Not spread to Plant  
                                    # infected_neighbors = spread_to_neighbors(plant_row, plant_col, spread_probability)
                                    infection_spread = True
                            
                    else:
                        optimal_weather_conditions = False
                        spread_probability = calculate_spread_probability(optimal_weather_conditions)
                        
                        # Simulate disease spread
                        if round(np.random.rand(), 1) < spread_probability:
                            # Generate a random number with 20% probability
                            if np.random.rand() < 0.20:
                                num_infected_leaves = min(total_leaves_matrix[plant_x, plant_y], infected_leaves_matrix[plant_x, plant_y] + 1)
                                infected_leaves_matrix[plant_x, plant_y] = num_infected_leaves
                                infection_happened = True
                
                        # Simulate disease spread to neighboring plants
                        if round(np.random.rand(), 1) < spread_probability:
                                # Generate a random number with 20% probability
                                if np.random.rand() < 0.20:
                                    # Spread infection to neighboring plants
                                    infected_neighbors = []  # Store coordinates of infected neighboring plants
                                    for r in range(max(0, plant_x - 1), min(plant_x + 2, matrix_size)):
                                        for c in range(max(0, plant_y - 1), min(plant_y + 2, matrix_size)):
                                            if (r, c) != (plant_x, plant_y): # and (infected_leaves_matrix[Row, Col] > 0):
                                                if round(np.random.rand(), 1) < spread_probability:
                                                    num_infected_leaves = min(total_leaves_matrix[r, c], infected_leaves_matrix[r, c] + 1)
                                                    infected_leaves_matrix[r, c] = num_infected_leaves
                                                    infected_neighbors.append(f"True Plant {r + 1}-{c + 1}") # Spread to Plant
                                                else:
                                                    infected_neighbors.append(f"False Plant {r + 1}-{c + 1}") # Not spread to Plant
                                            else:
                                                infected_neighbors.append(f"False Plant {r + 1}-{c + 1}") # Not spread to Plant  
                                    # infected_neighbors = spread_to_neighbors(plant_row, plant_col, spread_probability)
                                    infection_spread = True
                    
                    simulation_data.append({
                        'Plant': f"Plant {plant_x + 1}-{plant_y + 1}",
                        'Day': row['Days Elapsed'],
                        'Time': row['Time'],
                        'Temperature of Plant': row['Temperature of Plant'],
                        'Humidity of Plant': row['Humidity of Plant'],
                        'Hour': row['Hour'],
                        'Date': row['Date'],
                        'Number of Leaves': total_leaves_matrix[plant_x, plant_y],
                        'Number of Infected Leaves': infected_leaves_matrix[plant_x, plant_y],
                        'Consecutive Infection Hours': consecutive_infection_hours_counter,
                        'Infection Hours': infection_hours,
                        'Infection Happened': infection_happened,
                        'Infection Spread': infection_spread,
                        'Infected Neighbors': infected_neighbors  # Include the infected neighbors
                    })

        # Create a DataFrame from simulation data
        results = pd.DataFrame(simulation_data)

        df_exploded = results.explode('Infected Neighbors') #.explode('Infection Spread Location')

        # Reset the index to reorganize the DataFrame
        df_exploded.reset_index(drop=True, inplace=True)

        # Replace 'False' with 'False False' in 'Infected Neighbors'
        df_exploded['Infected Neighbors'] = df_exploded['Infected Neighbors'].replace('False', 'False False')

        # Split the 'Infected Neighbors' column into two columns
        df_exploded[['Infection Status', 'Neighbor']] = df_exploded['Infected Neighbors'].str.split(' ', 1, expand=True)

        # Then, replace NaN values with False
        df_exploded['Infection Status'] = df_exploded['Infection Status'].fillna('False')
        df_exploded['Neighbor'] = df_exploded['Neighbor'].fillna('False')

        df_exploded.to_csv('results_of_infected_leaves.csv', index=False)

        df_results = results.copy()
        filtered_df_1 = filtered_df_B.copy()

        df_results = df_results.drop(columns=['Number of Leaves', 'Time'])
        filtered_df_1 = filtered_df_1.drop(columns=['DateTime', 'Days Elapsed', 'Day'])

        # Define the desired column order
        desired_columns = ['Plant', 'Day', 'Temperature of Plant', 'Humidity of Plant', 'Hour',
                        'Date', 'Number of Leaves', 'Number of Infected Leaves',
                        'Consecutive Infection Hours', 'Infection Hours', 'Infection Happened',
                        'Infection Spread', 'Infected Neighbors', 'Infection Spread Location', 'Time', 'Solar Radiation of Plant',
                        'Barometric Pressure of Plant', 'AVERAGE Wind Speed km/h',
                        'AVERAGE Wind Direction Degs', 'VWSP Vector Wind Spd km/h',
                        'VWDIR Vector Wind Dir Degs', 'TOTAL Rain Gauge mm']

        # Function to sort dataframe columns based on desired order and existing columns
        def sort_dataframe_columns(dataframe, desired_columns):
            existing_columns = [col for col in desired_columns if col in dataframe.columns]
            return dataframe[existing_columns]

        # Reorder the columns in the dataframes based on existing columns
        sorted_df = sort_dataframe_columns(df_results, desired_columns)
        sorted_filtered_df_1 = sort_dataframe_columns(filtered_df_1, desired_columns)

        # Create a new column by combining values from existing columns using .loc indexer
        sorted_df['Combined_Column'] = sorted_df['Plant'] + ' ' + sorted_df['Hour'].astype(str) + ' ' + sorted_df['Date']

        sorted_filtered_df_1['Combined_Column'] = sorted_filtered_df_1['Plant'] + ' ' + sorted_filtered_df_1['Hour'].astype(str) + ' ' + sorted_filtered_df_1['Date']

        # Sort df_March_April based on the specified columns
        sorted_df_2 = sorted_df.sort_values(by=['Combined_Column'])

        # Sort filtered_df_2 based on the specified columns
        sorted_filtered_df_2 = sorted_filtered_df_1.sort_values(by=['Combined_Column'])

    ################################################################################################

        # Plot plant growth 
        number_of_infected_leaves_over_time = st.checkbox('Number of Infected Leaves per Plant Over Time')
        infected_values_max = st.checkbox('Maximum Infected number of leaves')
        matrix_for_date = st.checkbox('Matrix of Leaves for Date')
        infected_matrix_for_date = st.checkbox('Matrix of Infected Leaves for Date')
        Surviving_leave = st.checkbox('Surviving Leaves')

        if number_of_infected_leaves_over_time:
            st.subheader('Number of Infected Leaves per Plant Over Time')
            slider_value_row_infected = st.slider('Select Row of Plant', 1, 10, 1)
            slider_value_column_infected = st.slider('Select Column of Plant', 1, 10, 1)

            plant_name = 'Plant ' + str(slider_value_row_infected) + '-' + str(slider_value_column_infected)

            filtered_results_march = df_exploded.copy()

            filtered_plant = filtered_results_march[filtered_results_march['Plant'] == 'Plant ' + str(slider_value_row_infected) + '-' + str(slider_value_column_infected)]

            # Create a set of (date, hour) tuples for efficient lookup
            filtered_plant_dates_hours = set(zip(filtered_plant['Date'], filtered_plant['Time']))

            # Create the line plots using plotly
            fig = go.Figure()

            fig.add_trace(go.Scatter(x=filtered_plant['Day'], y=filtered_plant['Number of Leaves'],
                                    mode='lines+markers',
                                    name='Number of Leaves',
                                    line=dict(color='blue'),
                                    marker=dict(color='blue')
                                    ))

            # Initialize a variable to store the 'Number of Infected Leaves' value
            infected_leaves_value = None

            for index, row in filtered_results_march.iterrows():
                if row['Number of Infected Leaves'] > 0:
                    date_hour = (row['Date'], row['Time'])

                    if (row['Infection Happened'] == True) and (row['Plant'] == plant_name):
                        marker_color = 'pink'
                        marker_size = 10
                        infected_leaves_value = row['Number of Infected Leaves']  # Store the value

                    elif ((row['Infection Status'] == 'True') and (row['Neighbor'] == plant_name) and (date_hour in filtered_plant_dates_hours)):
                        # Use .loc to filter the DataFrame and extract the value
                        relevant_row = filtered_results_march[
                            (filtered_results_march['Plant'] == plant_name) &
                            (filtered_results_march['Date'] == row['Date']) &
                            (filtered_results_march['Time'] == row['Time'])
                        ]
                        if not relevant_row.empty:
                            infected_leaves_value = relevant_row.iloc[0]['Number of Infected Leaves']  # Store the value
                            marker_color = 'green'
                            marker_size = 10

                    else:
                        marker_color = 'black'  # Default color
                        marker_size = 3  # Smaller size for default

                    if row['Plant'] == plant_name or ((row['Infection Status'] == 'True') and (row['Neighbor'] == plant_name) and (date_hour in filtered_plant_dates_hours)):
                        # Add a marker with a tooltip showing the 'Number of Infected Leaves' value
                        fig.add_trace(go.Scatter(x=[row['Day']], y=[infected_leaves_value],
                                                mode='markers',
                                                name='Infection',
                                                marker=dict(color=marker_color, size=marker_size),
                                                text=[f'Number of Infected Leaves: {infected_leaves_value}'],  # Tooltip text
                                                showlegend=False
                                                ))

            # Add a line indicating the number of infected leaves
            infected_leaves_line = go.Scatter(x=filtered_plant['Day'], y=filtered_plant['Number of Infected Leaves'],
                                            mode='lines', name='Infected Leaves', line=dict(color='black'))

            fig.add_trace(infected_leaves_line)

            # Add a line indicating the colors' meanings and include it in the legend
            color_legend = {
                'Infection within plant': 'pink',
                'Propagation from other plant': 'green',
                'No Infection': 'black'
            }

            for label, color in color_legend.items():
                fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(color=color),
                                        name=label, showlegend=True))

            fig.update_layout(title='Number of Leaves for ' + str(slider_value_row_infected) + '-' + str(slider_value_column_infected) + ' Over Time',
                            xaxis_title='Day',
                            yaxis_title='Number of Leaves',
                            showlegend=True,
                            legend_title_text='Legend')

            # Show the plot
            st.plotly_chart(fig)

        if infected_values_max:
            st.subheader('Maximum Infected number of leaves')

            option_for_displaying_infected = st.multiselect('Display Number of Infected Leaves', ['Matrix for Infected Leaves','Image for Infected Leaves'])

            # Create a matrix to store the maximum values for each plant (10x10)
            max_value_matrix_infected = np.zeros((10, 10))

            # Iterate over each plant (from 'Plant 1-1' to 'Plant 10-10')
            for i in range(1, 11):
                for j in range(1, 11):
                    plant_name = f'Plant {i}-{j}'
                    plant_data = sorted_df_2[sorted_df_2['Plant'] == plant_name]
                    max_value_infected = plant_data['Number of Infected Leaves'].max()
                    max_value_matrix_infected[i - 1, j - 1] = max_value_infected

            if 'Matrix for Infected Leaves' in option_for_displaying_infected:
                # Print the matrix showing the max value for each plant
                st.write("Maximum Value Matrix:")
                st.write(max_value_matrix_infected)

            if 'Image for Infected Leaves' in option_for_displaying_infected:
                # Create a heatmap using Plotly
                fig = go.Figure(data=go.Heatmap(
                    z=max_value_matrix_infected,
                    colorscale='YlOrBr',
                    x=[f'Plant {i + 1}' for i in range(10)],
                    y=[f'Plant {i + 1}' for i in range(10)],
                    colorbar=dict(title='Max Number of Infected Leaves')
                ))

                # Customize layout
                fig.update_layout(
                    xaxis=dict(title='Plant Column'),
                    yaxis=dict(title='Plant Row'),
                    title='Max Number of Leaves for Each Plant'
                )

                st.plotly_chart(fig)

        unique_dates_for_infected = sorted_df_2['Date'].unique()

        # Create an empty list to store the matrices
        matrix_list_infected = []
        matrix_list_leave = []

        # Define the size of the matrix (10x10) and total number of plants (10x10 = 100)
        matrix_size = 10
        total_plants = matrix_size * matrix_size

        # Loop through each unique date
        for date in unique_dates_for_infected:
            # Filter the DataFrame for the current date
            date_df = sorted_df_2[sorted_df_2['Date'] == date]

            # Create an empty matrix with zeros
            matrix = np.zeros((matrix_size, matrix_size))

            # Loop through the DataFrame rows and fill the matrix with "Number of Leaves" values
            for _, row in date_df.iterrows():
                plant_name = row['Plant']
                row_idx, col_idx = map(int, plant_name.split(' ')[1].split('-'))
                matrix[row_idx - 1, col_idx - 1] = row['Number of Infected Leaves']

            # Append the matrix to the list
            matrix_list_infected.append(matrix)

        # Loop through each unique date
        for date in unique_dates_for_infected:
            # Filter the DataFrame for the current date
            date_df = results_of_growth[results_of_growth['Date'] == date]

            # Create an empty matrix with zeros
            matrix = np.zeros((matrix_size, matrix_size))

            # Loop through the DataFrame rows and fill the matrix with "Number of Leaves" values
            for _, row in date_df.iterrows():
                plant_name = row['Plant']
                row_idx, col_idx = map(int, plant_name.split(' ')[1].split('-'))
                matrix[row_idx - 1, col_idx - 1] = row['Number of Leaves']

            # Append the matrix to the list
            matrix_list_leave.append(matrix)

        # Convert the list of matrices to a NumPy array
        matrix_array_infected = np.array(matrix_list_infected)
        matrix_array_leave = np.array(matrix_list_leave)

        if infected_matrix_for_date:
            st.subheader('Matrix of Infected Leaves for Date')
            slider_value_A = st.slider('Please select a Date', 0, len(unique_dates_for_infected) - 1, 0)

            option_for_display = st.multiselect('Display number of infected leave on ' + unique_dates_for_infected[slider_value_A], ['Infection Matrix','Infection Image'])
            
            if 'Infection Matrix' in option_for_display:
                # Print the first matrix as an example
                st.write("Infection Matrix on Date:")
                st.write(matrix_array_infected[slider_value_A])

            if 'Infection Image' in option_for_display:
                # Create heatmap using Plotly
                heatmap = go.Figure(data=go.Heatmap(
                    z=matrix_array_infected[slider_value_A],
                    colorscale='Greens',  # Specify the color map
                    colorbar=dict(title='Number of Infection Leaves'),
                    x=[f'Plant {i + 1}' for i in range(10)],
                    y=[f'Plant {i + 1}' for i in range(10)],
                ))

                # Update layout
                heatmap.update_layout(
                    xaxis=dict(tickangle=-45),  # Rotate x-axis labels
                    title='Infection Matrix image for Date',
                    xaxis_title='Plant Column',
                    yaxis_title='Plant Row',
                )

                # Streamlit app
                st.write('Number of Infection Leaves Heatmap ')
                st.plotly_chart(heatmap)

        if matrix_for_date:
            st.subheader('Matrix of Leaves for Date')
            slider_value_B = st.slider('Select the Date', 0, len(unique_dates_for_infected) - 1, 0)

            option_for_display = st.multiselect('Display number of leave on ' + unique_dates_for_infected[slider_value_B], ['Leave Matrix','Leave Image'])
            
            if 'Leave Matrix' in option_for_display:
                # Print the first matrix as an example
                st.write("Matrix for Date:")
                st.write(matrix_array_leave[slider_value_B])

            if 'Leave Image' in option_for_display:
                # Create heatmap using Plotly
                heatmap = go.Figure(data=go.Heatmap(
                    z=matrix_array_leave[slider_value_B],
                    colorscale='Greens',  # Specify the color map
                    colorbar=dict(title='Number of Leaves'),
                    x=[f'Plant {i + 1}' for i in range(10)],
                    y=[f'Plant {i + 1}' for i in range(10)],
                ))

                # Update layout
                heatmap.update_layout(
                    xaxis=dict(tickangle=-45),  # Rotate x-axis labels
                    title='Matrix image for Date',
                    xaxis_title='Plant Column',
                    yaxis_title='Plant Row',
                )

                # Streamlit app
                st.write('Number of Leaves Heatmap ')
                st.plotly_chart(heatmap)

        if Surviving_leave:
            slider_value_Surviving = st.slider('Select Date', 0, len(unique_dates_for_infected) - 1, 0)
            
            option_for_display_Surviving = st.multiselect('Surviving Leaves on day ' + unique_dates_for_infected[slider_value_Surviving ], ['Matrix of Surviving Leaves','Image of Surviving Leaves'])

            # Subtract the two matrices to get the remainder
            remainder_matrix = matrix_array_leave[slider_value_Surviving] - matrix_array_infected[slider_value_Surviving]

            if 'Matrix of Surviving Leaves' in option_for_display_Surviving:
                st.write("Matrix of Surviving Leaves:")
                st.write(remainder_matrix)

            if 'Image of Surviving Leaves' in option_for_display_Surviving:
                # Create heatmap using Plotly
                heatmap = go.Figure(data=go.Heatmap(
                    z=remainder_matrix,
                    colorscale='Greens',  # Specify the color map
                    colorbar=dict(title='Number of Leaves'),
                    x=[f'Plant {i + 1}' for i in range(10)],
                    y=[f'Plant {i + 1}' for i in range(10)],
                ))

                # Update layout
                heatmap.update_layout(
                    xaxis=dict(tickangle=-45),  # Rotate x-axis labels
                    title='Matrix image for Date',
                    xaxis_title='Plant Column',
                    yaxis_title='Plant Row',
                )

                # Streamlit app
                st.write("Image of Surviving Leaves:")
                st.plotly_chart(heatmap)

if select_activity == 'Predict disease spread':
    df_March_June_part_1 = pd.read_csv('https://raw.githubusercontent.com/Stefany-bam/Dashboard/main/Infection_data_March_June_Update_first_half.csv?token=GHSAT0AAAAAACMO5NYOY6LCDBEVAKTSXSRCZM27CAA')
    df_March_June_part_2 = pd.read_csv('https://raw.githubusercontent.com/Stefany-bam/Dashboard/main/Infection_data_March_June_Update_second_half.csv?token=GHSAT0AAAAAACMO5NYOHDVRAOPU2UBGVDG2ZM27CBQ')
    df_March_June = pd.concat([df_March_June_part_1, df_March_June_part_2], ignore_index=True)
    df_Auguset_November_part_1 = pd.read_csv('https://raw.githubusercontent.com/Stefany-bam/Dashboard/main/Infection_data_Auguset_November_Update_first_half.csv?token=GHSAT0AAAAAACMO5NYP63BFBRLFZ24LGCS2ZM27DGQ')
    df_Auguset_November_part_2 = pd.read_csv('https://raw.githubusercontent.com/Stefany-bam/Dashboard/main/Infection_data_Auguset_November_Update_second_half.csv?token=GHSAT0AAAAAACMO5NYPJ7IOQQLVBXYCZWL6ZM27DJA')
    df_Auguset_November = pd.concat([df_Auguset_November_part_1, df_Auguset_November_part_2], ignore_index=True)

    select_month = st.selectbox('Select weather period', ['- Month Selection -', 'March to June', 'August to November'])

    # Define the list of months to filter
    if select_month == 'March to June':
        df = df_March_June.copy()
    elif select_month == 'August to November':
        df = df_Auguset_November.copy()

    if select_month != '- Month Selection -':
        # Function to process each value and convert to a unique list
        def process_value(value):
            if value == 'False':
                return [False]
            else:
                return list(set(ast.literal_eval(value)))
            
        # Apply the process_value function to each value in the 'Infected Neighbors' column
        df['Infected Neighbors'] = df['Infected Neighbors'].apply(process_value)
        # Explode the 'Infected Neighbors' column to create a new DataFrame
        df = df.explode('Infected Neighbors').reset_index(drop=True)

        # Replace 'False' with 'False False' in 'Infected Neighbors'
        df['Infected Neighbors'] = df['Infected Neighbors'].replace(False, 'False False')

        # Split the 'Infected Neighbors' column into two columns
        df[['Infection Status', 'Neighbor']] = df['Infected Neighbors'].str.split(' ', 1, expand=True)

        df['Infection Status'] = df['Infection Status'].replace({True: 1, False: 0})
        df['Infection Happened'] = df['Infection Happened'].replace({True: 1, False: 0})

        df = df.drop(columns=['Combined_Column', 'Infected Neighbors'])
        df_copy = df.copy()

        # Convert categorical variables to numerical representations
        categorical_columns = ['Plant', 'Date', 'Time', 'Infection Status', 'Neighbor']
        for column in categorical_columns:
            le = LabelEncoder()
            df_copy[column] = le.fit_transform(df_copy[column])

        # Select relevant columns
        selected_columns = ['Plant', 'Day', 'Temperature of Plant', 'Humidity of Plant', 'Hour',
            'Date', 'Number of Infected Leaves', 'Consecutive Infection Hours',
            'Infection Hours', 'Infection Happened', 'Infection Spread',
            'Number of Leaves', 'Time', 'Solar Radiation of Plant',
            'Barometric Pressure of Plant', 'AVERAGE Wind Speed km/h',
            'AVERAGE Wind Direction Degs', 'VWSP Vector Wind Spd km/h',
            'VWDIR Vector Wind Dir Degs', 'TOTAL Rain Gauge mm', 'Infection Status',
            'Neighbor']

        df_algo = df_copy[selected_columns]

        # Define features and labels
        X = df_algo.drop(['Infection Happened', 'Infection Status', 'Neighbor'], axis=1)
        y_infection_happened = df_algo['Infection Happened']
        y_infection_status = df_algo['Infection Status']
        y_neighbor = df_algo['Neighbor']

        # Split the data into training and testing sets
        X_train, X_test, y_train_infection_happened, y_test_infection_happened, \
        y_train_infection_status, y_test_infection_status, \
        y_train_neighbor, y_test_neighbor = train_test_split(
            X, y_infection_happened, y_infection_status, y_neighbor, test_size=0.2, random_state=42)

        y_train_neighbor_encoded = to_categorical(y_train_neighbor, num_classes=101)
        y_test_neighbor_encoded = to_categorical(y_test_neighbor, num_classes=101)

        # Standardize numeric features
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        option_for_algorithm = st.multiselect('Choose your model', ['Neural Network','Convolutional Neural Network'])

        if 'Neural Network' in option_for_algorithm:
            dropout_rate = 0.3

            # Define the NN architecture
            def create_nn_model(input_shape):
                input_layer = Input(shape=input_shape)
                hidden_layer1 = Dense(256, activation='relu')(input_layer)
                hidden_layer1 = BatchNormalization()(hidden_layer1)
                hidden_layer2 = Dense(128, activation='relu')(hidden_layer1)
                hidden_layer2 = BatchNormalization()(hidden_layer2)
                hidden_layer3 = Dense(64, activation='relu')(hidden_layer2)
                hidden_layer3 = BatchNormalization()(hidden_layer3)
                hidden_layer4 = Dense(32, activation='relu')(hidden_layer3)
                hidden_layer4 = BatchNormalization()(hidden_layer4)
                dropout_layer1 = Dropout(rate=dropout_rate, seed=2023)(hidden_layer4)
                hidden_layer5 = Dense(16, activation='relu')(dropout_layer1)
                dropout_layer2 = Dropout(rate=dropout_rate, seed=2023)(hidden_layer5)
                return Model(inputs=input_layer, outputs=dropout_layer2)

            # Create Model 1: Infection Happened (Binary Classification)
            model1 = create_nn_model((X_train.shape[1],))
            output_layer1 = Dense(1, activation='sigmoid')(model1.output)
            model1 = Model(inputs=model1.input, outputs=output_layer1)
            model1.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

            # Create Model 2: Infection Status (Binary Classification)
            model2 = create_nn_model((X_train.shape[1],))
            output_layer2 = Dense(1, activation='sigmoid')(model2.output)
            model2 = Model(inputs=model2.input, outputs=output_layer2)
            model2.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

            # Create Model 3: Neighbor (Multi-class Classification)
            model3 = create_nn_model((X_train.shape[1],))
            output_layer3 = Dense(101, activation='softmax')(model3.output)  # Number of classes for 'Neighbor'
            model3 = Model(inputs=model3.input, outputs=output_layer3)
            model3.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

            y_train_infection_happened = y_train_infection_happened.astype('float32')
            y_train_infection_status = y_train_infection_status.astype('float32')
            y_train_neighbor_encoded = y_train_neighbor_encoded.astype('int64')

            # Define a learning rate schedule
            def lr_schedule(epoch):
                if epoch < 30:
                    return 0.001
                elif epoch < 60:
                    return 0.0005
                else:
                    return 0.0001

            # Create a learning rate scheduler
            lr_scheduler = LearningRateScheduler(lr_schedule)

            early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

            slider_value_epochs = st.slider('Please select number of epochs', 1, 100, 3)
            slider_value_batch_size = st.select_slider('Please select batch size', options=['1024','512', '256', '128', '64', '32'])

            # Train each model0
            early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

            option_for_model = st.multiselect('Choose your model', ['Model 1 (Infection Happened)','Model 2 (Infection Status)','Model 3 (Neighbor - Multi-class)'])
            
            if 'Model 1 (Infection Happened)' in option_for_model:
                history1 = model1.fit(X_train, y_train_infection_happened, validation_data=(X_test, y_test_infection_happened), epochs=slider_value_epochs, batch_size=int(slider_value_batch_size), callbacks=[early_stopping, lr_scheduler])
                    
                # For Model 1 (Infection Happened)
                y_pred1 = model1.predict(X_test)
                y_pred1_binary = (y_pred1 > 0.5).astype(int)  # Convert probabilities to binary predictions

                precision1 = precision_score(y_test_infection_happened, y_pred1_binary)
                recall1 = recall_score(y_test_infection_happened, y_pred1_binary)
                f1_score1 = f1_score(y_test_infection_happened, y_pred1_binary)
                roc_auc1 = roc_auc_score(y_test_infection_happened, y_pred1)
                loss1, accuracy1 = model1.evaluate(X_test, y_test_infection_happened)

                evluation_precision1 = st.checkbox('Precision - Model 1')
                evluation_Recall1 = st.checkbox('Recall - Model 1')
                evluation_F1_Score1 = st.checkbox('F1 Score - Model 1')
                evluation_AUC_ROC1 = st.checkbox('AUC-ROC - Model 1')
                evluation_Accuracy1 = st.checkbox('Accuracy - Model 1')

                plot_accuracies_1 = st.checkbox('Plot all the Accuracies - Model 1')
                plot_validation_and_training_accuracy_1 = st.checkbox('Training and Validation Accuracies Over Epochs - Model 1')
                plot_validation_and_training_loss_1 = st.checkbox('Training and Validation Loss Over Epochs - Model 1')
                plot_roc_curve_1 = st.checkbox('ROC Curve - Model 1')
                confusion_matrix_1 = st.checkbox('Confusion Matrix - Model 1')
                
                if evluation_precision1:
                    st.write('Precision: {:.2f}%'.format(precision1 * 100))
                if evluation_Recall1:
                    st.write('Recall: {:.2f}%'.format(recall1 * 100))
                if evluation_F1_Score1:
                    st.write('F1 Score: {:.2f}%'.format(f1_score1 * 100))
                if evluation_AUC_ROC1:
                    st.write('AUC-ROC: {:.2f}%'.format(roc_auc1 * 100))
                if evluation_Accuracy1:
                    st.write('Accuracy: {:.2f}%'.format(accuracy1 * 100))
                
                if plot_accuracies_1:
                    # Create a bar chart
                    fig = go.Figure()

                    fig.add_trace(go.Bar(x=['Precision'], y=[precision1 * 100], name='Precision', marker=dict(color='blue')))
                    fig.add_trace(go.Bar(x=['Recall'], y=[recall1 * 100], name='Recall', marker=dict(color='green')))
                    fig.add_trace(go.Bar(x=['F1 Score'], y=[f1_score1 * 100], name='F1 Score', marker=dict(color='orange')))
                    fig.add_trace(go.Bar(x=['ROC AUC'], y=[roc_auc1 * 100], name='ROC AUC', marker=dict(color='red')))
                    fig.add_trace(go.Bar(x=['Accuracy'], y=[accuracy1 * 100], name='Accuracy', marker=dict(color='purple')))

                    fig.update_layout(title='Model Evaluation Metrics',
                                    xaxis=dict(title='Metrics'),
                                    yaxis=dict(title='Value'),
                                    barmode='group')

                    # Display the bar chart in Streamlit
                    st.subheader('Model Evaluation Metrics - Model 1')
                    st.plotly_chart(fig)

                if plot_validation_and_training_accuracy_1:
                    # Extracting training and validation accuracies over epochs
                    train_accuracies = history1.history['accuracy']
                    val_accuracies = history1.history['val_accuracy']

                    # Plotting accuracies over epochs using Plotly
                    fig = go.Figure()

                    fig.add_trace(go.Scatter(x=list(range(1, len(train_accuracies) + 1)), y=train_accuracies * 100,
                                            mode='lines+markers', name='Training Accuracy'))
                    fig.add_trace(go.Scatter(x=list(range(1, len(val_accuracies) + 1)), y=val_accuracies * 100,
                                            mode='lines+markers', name='Validation Accuracy'))

                    fig.update_layout(title='Training and Validation Accuracies Over Epochs',
                                    xaxis=dict(title='Epochs'),
                                    yaxis=dict(title='Accuracy'),
                                    legend=dict(x=0, y=1, traceorder='normal'))

                    # Display the plot in Streamlit
                    st.subheader('Accuracies Over Epochs - Model 1')
                    st.plotly_chart(fig)

                if plot_validation_and_training_loss_1:
                    # Extracting training and validation losses over epochs
                    train_losses = history1.history['loss']
                    val_losses = history1.history['val_loss']

                    # Plotting accuracies and losses over epochs using Plotly
                    fig = go.Figure()

                    fig.add_trace(go.Scatter(x=list(range(1, len(train_losses) + 1)), y=train_losses,
                                            mode='lines+markers', name='Training Loss'))
                    fig.add_trace(go.Scatter(x=list(range(1, len(val_losses) + 1)), y=val_losses,
                                            mode='lines+markers', name='Validation Loss'))

                    fig.update_layout(title='Training and Validation Metrics Over Epochs',
                                    xaxis=dict(title='Epochs'),
                                    yaxis=dict(title='Value'),
                                    legend=dict(x=0, y=1, traceorder='normal'))

                    # Display the plot in Streamlit
                    st.subheader('Losses Over Epochs - Model 1')
                    st.plotly_chart(fig)

                if plot_roc_curve_1:
                    # Calculate ROC curve
                    fpr1, tpr1, thresholds1 = roc_curve(y_test_infection_happened, y_pred1)

                    # Create the ROC curve trace
                    roc_curve_trace = go.Scatter(x=fpr1, y=tpr1, mode='lines', name='Model 1 (Infection Happened)')

                    # Layout settings
                    layout = go.Layout(
                        title='ROC Curve - Model 1',
                        xaxis=dict(title='False Positive Rate'),
                        yaxis=dict(title='True Positive Rate'),
                    )

                    # Create the figure
                    fig = go.Figure(data=[roc_curve_trace], layout=layout)

                    # Streamlit app
                    st.subheader('ROC Curve Visualization - Model 1')

                    # Plot the ROC curve using st.plotly_chart
                    st.plotly_chart(fig)

                if confusion_matrix_1:
                    # Calculate confusion matrix
                    cm1 = confusion_matrix(y_test_infection_happened, y_pred1_binary)

                    # Create a Seaborn heatmap
                    plt.figure(figsize=(8, 6))
                    sns.heatmap(cm1, annot=True, fmt='d', cmap='Blues', cbar=False)
                    plt.xlabel('Predicted Labels')
                    plt.ylabel('True Labels')
                    plt.title('Confusion Matrix - Model 1 (Infection Happened)')

                    # Display the confusion matrix in Streamlit
                    st.subheader('Confusion Matrix Visualization')
                    st.pyplot(plt)

            if 'Model 2 (Infection Status)' in option_for_model:
                    history2 = model2.fit(X_train, y_train_infection_status, validation_data=(X_test, y_test_infection_status), epochs=slider_value_epochs, batch_size=int(slider_value_batch_size), callbacks=[early_stopping, lr_scheduler])
                    # For Model 2 (Infection Status)
                    y_pred2 = model2.predict(X_test)
                    y_pred2_binary = (y_pred2 > 0.5).astype(int)  # Convert probabilities to binary predictions

                    precision2 = precision_score(y_test_infection_status, y_pred2_binary)
                    recall2 = recall_score(y_test_infection_status, y_pred2_binary)
                    f1_score2 = f1_score(y_test_infection_status, y_pred2_binary)
                    roc_auc2 = roc_auc_score(y_test_infection_status, y_pred2)
                    loss2, accuracy2 = model2.evaluate(X_test, y_test_infection_status)

                    evluation_precision2 = st.checkbox('Precision - Model 2')
                    evluation_Recall2 = st.checkbox('Recall - Model 2')
                    evluation_F1_Score2 = st.checkbox('F1 Score - Model 2')
                    evluation_AUC_ROC2 = st.checkbox('AUC-ROC - Model 2')
                    evluation_Accuracy2 = st.checkbox('Accuracy - Model 2')

                    plot_accuracies_2 = st.checkbox('Plot all the Accuracies - Model 2')
                    plot_validation_and_training_accuracy_2 = st.checkbox('Training and Validation Accuracies Over Epochs - Model 2')
                    plot_validation_and_training_loss_2 = st.checkbox('Training and Validation Loss Over Epochs - Model 2')
                    plot_roc_curve_2 = st.checkbox('ROC Curve - Model 2')
                    confusion_matrix_2 = st.checkbox('Confusion Matrix - Model 2')

                    if evluation_precision2:
                        st.write('Precision: {:.2f}%'.format(precision2 * 100))
                    if evluation_Recall2:
                        st.write('Recall: {:.2f}%'.format(recall2 * 100))
                    if evluation_F1_Score2:
                        st.write('F1 Score: {:.2f}%'.format(f1_score2 * 100))
                    if evluation_AUC_ROC2:
                        st.write('AUC-ROC: {:.2f}%'.format(roc_auc2 * 100))
                    if evluation_Accuracy2:
                        st.write('Accuracy: {:.2f}%'.format(accuracy2 * 100))
                    
                    if plot_accuracies_2:
                        # Create a bar chart
                        fig = go.Figure()

                        fig.add_trace(go.Bar(x=['Precision'], y=[precision2 * 100], name='Precision', marker=dict(color='blue')))
                        fig.add_trace(go.Bar(x=['Recall'], y=[recall2 * 100], name='Recall', marker=dict(color='green')))
                        fig.add_trace(go.Bar(x=['F1 Score'], y=[f1_score2 * 100], name='F1 Score', marker=dict(color='orange')))
                        fig.add_trace(go.Bar(x=['ROC AUC'], y=[roc_auc2 * 100], name='ROC AUC', marker=dict(color='red')))
                        fig.add_trace(go.Bar(x=['Accuracy'], y=[accuracy2 * 100], name='Accuracy', marker=dict(color='purple')))

                        fig.update_layout(title='Model Evaluation Metrics',
                                        xaxis=dict(title='Metrics'),
                                        yaxis=dict(title='Value'),
                                        barmode='group')

                        # Display the bar chart in Streamlit
                        st.subheader('Model Evaluation Metrics - Model 2')
                        st.plotly_chart(fig)

                    if plot_validation_and_training_accuracy_2:
                        # Extracting training and validation accuracies over epochs
                        train_accuracies = history2.history['accuracy']
                        val_accuracies = history2.history['val_accuracy']

                        # Plotting accuracies over epochs using Plotly
                        fig = go.Figure()

                        fig.add_trace(go.Scatter(x=list(range(1, len(train_accuracies) + 1)), y=train_accuracies * 100,
                                                mode='lines+markers', name='Training Accuracy'))
                        fig.add_trace(go.Scatter(x=list(range(1, len(val_accuracies) + 1)), y=val_accuracies * 100,
                                                mode='lines+markers', name='Validation Accuracy'))

                        fig.update_layout(title='Training and Validation Accuracies Over Epochs',
                                        xaxis=dict(title='Epochs'),
                                        yaxis=dict(title='Accuracy'),
                                        legend=dict(x=0, y=1, traceorder='normal'))

                        # Display the plot in Streamlit
                        st.subheader('Accuracies Over Epochs - Model 2')
                        st.plotly_chart(fig)

                    if plot_validation_and_training_loss_2:
                        # Extracting training and validation losses over epochs
                        train_losses = history2.history['loss']
                        val_losses = history2.history['val_loss']

                        # Plotting accuracies and losses over epochs using Plotly
                        fig = go.Figure()

                        fig.add_trace(go.Scatter(x=list(range(1, len(train_losses) + 1)), y=train_losses,
                                                mode='lines+markers', name='Training Loss'))
                        fig.add_trace(go.Scatter(x=list(range(1, len(val_losses) + 1)), y=val_losses,
                                                mode='lines+markers', name='Validation Loss'))

                        fig.update_layout(title='Training and Validation Metrics Over Epochs',
                                        xaxis=dict(title='Epochs'),
                                        yaxis=dict(title='Value'),
                                        legend=dict(x=0, y=1, traceorder='normal'))

                        # Display the plot in Streamlit
                        st.subheader('Losses Over Epochs - Model 2')
                        st.plotly_chart(fig)

                    if plot_roc_curve_2:
                        # Calculate ROC curve
                        fpr2, tpr2, thresholds2 = roc_curve(y_test_infection_happened, y_pred2)

                        # Create the ROC curve trace
                        roc_curve_trace = go.Scatter(x=fpr2, y=tpr2, mode='lines', name='Model 2 (Infection Happened)')

                        # Layout settings
                        layout = go.Layout(
                            title='ROC Curve - Model 2',
                            xaxis=dict(title='False Positive Rate'),
                            yaxis=dict(title='True Positive Rate'),
                        )

                        # Create the figure
                        fig = go.Figure(data=[roc_curve_trace], layout=layout)

                        # Streamlit app
                        st.subheader('ROC Curve Visualization - Model 2')

                        # Plot the ROC curve using st.plotly_chart
                        st.plotly_chart(fig)

                    if confusion_matrix_2:
                        # Calculate confusion matrix
                        cm2 = confusion_matrix(y_test_infection_happened, y_pred2_binary)

                        # Create a Seaborn heatmap
                        plt.figure(figsize=(8, 6))
                        sns.heatmap(cm2, annot=True, fmt='d', cmap='Blues', cbar=False)
                        plt.xlabel('Predicted Labels')
                        plt.ylabel('True Labels')
                        plt.title('Confusion Matrix - Model 2 (Infection Happened)')

                        # Display the confusion matrix in Streamlit
                        st.subheader('Confusion Matrix Visualization')
                        st.pyplot(plt)

            if 'Model 3 (Neighbor - Multi-class)' in option_for_model:
                    history3 = model3.fit(X_train, y_train_neighbor_encoded, validation_data=(X_test, y_test_neighbor_encoded), epochs=slider_value_epochs, batch_size=int(slider_value_batch_size), callbacks=[early_stopping, lr_scheduler])
                    # For Model 3 (Neighbor - Multi-class)
                    y_pred3 = model3.predict(X_test)
                    y_pred3_classes = np.argmax(y_pred3, axis=1)  # Convert probabilities to class labels
                    y_test_neighbor_classes = np.argmax(y_test_neighbor_encoded, axis=1)

                    precision3 = precision_score(y_test_neighbor_classes, y_pred3_classes, average='micro')
                    recall3 = recall_score(y_test_neighbor_classes, y_pred3_classes, average='micro')
                    f1_score3 = f1_score(y_test_neighbor_classes, y_pred3_classes, average='micro')

                    # For multi-class AUC-ROC, you need to binarize the labels and calculate ROC-AUC for each class
                    y_test_neighbor_binary = label_binarize(y_test_neighbor_classes, classes=np.arange(101))  # Assuming 101 classes

                    # Calculate ROC-AUC for each class
                    roc_auc3 = roc_auc_score(y_test_neighbor_binary, y_pred3, average='micro')
                    loss3, accuracy3 = model3.evaluate(X_test, y_test_neighbor_encoded)

                    evluation_precision3 = st.checkbox('Precision - Model 3')
                    evluation_Recall3 = st.checkbox('Recall - Model 3')
                    evluation_F1_Score3 = st.checkbox('F1 Score - Model 3')
                    evluation_AUC_ROC3 = st.checkbox('Micro-average AUC-ROC - Model 3')
                    evluation_Accuracy3 = st.checkbox('Accuracy - Model 3')

                    plot_accuracies_3 = st.checkbox('Plot all the Accuracies - Model 3')
                    plot_validation_and_training_accuracy_3 = st.checkbox('Training and Validation Accuracies Over Epochs - Model 3')
                    plot_validation_and_training_loss_3 = st.checkbox('Training and Validation Loss Over Epochs - Model 3')
                    plot_roc_curve_3 = st.checkbox('ROC Curve - Model 3')

                    if evluation_precision3:
                        st.write('Precision: {:.2f}%'.format(precision3 * 100))
                    if evluation_Recall3:
                        st.write('Recall: {:.2f}%'.format(recall3 * 100))
                    if evluation_F1_Score3:
                        st.write('F1 Score: {:.2f}%'.format(f1_score3 * 100))
                    if evluation_AUC_ROC3:
                        st.write('Micro-average AUC-ROC: {:.2f}%'.format(roc_auc3 * 100))
                    if evluation_Accuracy3:
                        st.write('Accuracy: {:.2f}%'.format(accuracy3 * 100))
                    
                    if plot_accuracies_3:
                        # Create a bar chart
                        fig = go.Figure()

                        fig.add_trace(go.Bar(x=['Precision'], y=[precision3 * 100], name='Precision', marker=dict(color='blue')))
                        fig.add_trace(go.Bar(x=['Recall'], y=[recall3 * 100], name='Recall', marker=dict(color='green')))
                        fig.add_trace(go.Bar(x=['F1 Score'], y=[f1_score3 * 100], name='F1 Score', marker=dict(color='orange')))
                        fig.add_trace(go.Bar(x=['Micro-average AUC-ROC'], y=[roc_auc3 * 100], name='ROC AUC', marker=dict(color='red')))
                        fig.add_trace(go.Bar(x=['Accuracy'], y=[accuracy3 * 100], name='Accuracy', marker=dict(color='purple')))

                        fig.update_layout(title='Model Evaluation Metrics',
                                        xaxis=dict(title='Metrics'),
                                        yaxis=dict(title='Value'),
                                        barmode='group')

                        # Display the bar chart in Streamlit
                        st.subheader('Model Evaluation Metrics - Model 3')
                        st.plotly_chart(fig)

                    if plot_validation_and_training_accuracy_3:
                        # Extracting training and validation accuracies over epochs
                        train_accuracies = history3.history['accuracy']
                        val_accuracies = history3.history['val_accuracy']

                        # Plotting accuracies over epochs using Plotly
                        fig = go.Figure()

                        fig.add_trace(go.Scatter(x=list(range(1, len(train_accuracies) + 1)), y=train_accuracies * 100,
                                                mode='lines+markers', name='Training Accuracy'))
                        fig.add_trace(go.Scatter(x=list(range(1, len(val_accuracies) + 1)), y=val_accuracies * 100,
                                                mode='lines+markers', name='Validation Accuracy'))

                        fig.update_layout(title='Training and Validation Accuracies Over Epochs',
                                        xaxis=dict(title='Epochs'),
                                        yaxis=dict(title='Accuracy'),
                                        legend=dict(x=0, y=1, traceorder='normal'))

                        # Display the plot in Streamlit
                        st.subheader('Accuracies Over Epochs - Model 3')
                        st.plotly_chart(fig)

                    if plot_validation_and_training_loss_3:
                        # Extracting training and validation losses over epochs
                        train_losses = history3.history['loss']
                        val_losses = history3.history['val_loss']

                        # Plotting accuracies and losses over epochs using Plotly
                        fig = go.Figure()

                        fig.add_trace(go.Scatter(x=list(range(1, len(train_losses) + 1)), y=train_losses,
                                                mode='lines+markers', name='Training Loss'))
                        fig.add_trace(go.Scatter(x=list(range(1, len(val_losses) + 1)), y=val_losses,
                                                mode='lines+markers', name='Validation Loss'))

                        fig.update_layout(title='Training and Validation Metrics Over Epochs',
                                        xaxis=dict(title='Epochs'),
                                        yaxis=dict(title='Value'),
                                        legend=dict(x=0, y=1, traceorder='normal'))

                        # Display the plot in Streamlit
                        st.subheader('Losses Over Epochs - Model 3')
                        st.plotly_chart(fig)

                    if plot_roc_curve_3:
                        # Calculate ROC curve
                        fpr3, tpr3, thresholds3 = roc_curve(y_test_neighbor_binary.ravel(), y_pred3.ravel())

                        # Create the ROC curve trace
                        roc_curve_trace = go.Scatter(x=fpr3, y=tpr3, mode='lines', name='Model 3 (Neighbor - Multi-class)')

                        # Layout settings
                        layout = go.Layout(
                            title='ROC Curve - Model 3',
                            xaxis=dict(title='False Positive Rate'),
                            yaxis=dict(title='True Positive Rate'),
                        )

                        # Create the figure
                        fig = go.Figure(data=[roc_curve_trace], layout=layout)

                        # Streamlit app
                        st.subheader('ROC Curve Visualization - Model 3')

                        # Plot the ROC curve using st.plotly_chart
                        st.plotly_chart(fig)

        if 'Convolutional Neural Network' in option_for_algorithm:
            # Reshape the data into 3D arrays
            X_train_reshaped = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)

            dropout_rate = 0.3

            # Define the CNN architecture
            def create_cnn_model(input_shape):
                input_layer = Input(shape=input_shape)
                # 1D Convolutional layers
                conv1 = Conv1D(32, kernel_size=3, activation='relu')(input_layer)
                maxpool1 = MaxPooling1D(pool_size=2)(conv1)
                conv2 = Conv1D(64, kernel_size=3, activation='relu')(maxpool1)
                maxpool2 = MaxPooling1D(pool_size=2)(conv2)
                # Flatten layer to transition from convolution to dense layers
                flatten = Flatten()(maxpool2)
                # Dense layers
                dense1 = Dense(256, activation='relu')(flatten)
                dense1 = BatchNormalization()(dense1)
                dense2 = Dense(128, activation='relu')(dense1)
                dense2 = BatchNormalization()(dense2)
                dense3 = Dense(64, activation='relu')(dense2)
                dense3 = BatchNormalization()(dense3)
                dense4 = Dense(32, activation='relu')(dense3)
                dense4 = BatchNormalization()(dense4)
                dropout1 = Dropout(rate=dropout_rate, seed=2023)(dense4)
                dense5 = Dense(16, activation='relu')(dropout1)
                dropout2 = Dropout(rate=dropout_rate, seed=2023)(dense5)
                return Model(inputs=input_layer, outputs=dropout2)

            # Create Model 1: Infection Happened (Binary Classification)
            model1_CNN = create_cnn_model((X_train_reshaped.shape[1], 1))
            output_layer1_CNN = Dense(1, activation='sigmoid')(model1_CNN.output)
            model1_CNN = Model(inputs=model1_CNN.input, outputs=output_layer1_CNN)
            model1_CNN.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

            # Create Model 2: Infection Status (Binary Classification)
            model2_CNN = create_cnn_model((X_train_reshaped.shape[1], 1))
            output_layer2_CNN = Dense(1, activation='sigmoid')(model2_CNN.output)
            model2_CNN = Model(inputs=model2_CNN.input, outputs=output_layer2_CNN)
            model2_CNN.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

            # Create Model 3: Neighbor (Multi-class Classification)
            model3_CNN = create_cnn_model((X_train_reshaped.shape[1], 1))
            output_layer3_CNN = Dense(101, activation='softmax')(model3_CNN.output)  # Number of classes for 'Neighbor'
            model3_CNN = Model(inputs=model3_CNN.input, outputs=output_layer3_CNN)
            model3_CNN.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

            y_train_infection_happened = y_train_infection_happened.astype('float32')
            y_train_infection_status = y_train_infection_status.astype('float32')
            y_train_neighbor_encoded = y_train_neighbor_encoded.astype('int64')

            # Define a learning rate schedule
            def lr_schedule(epoch):
                if epoch < 30:
                    return 0.001
                elif epoch < 60:
                    return 0.0005
                else:
                    return 0.0001

            # Create a learning rate scheduler
            lr_scheduler = LearningRateScheduler(lr_schedule)

            early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

            slider_value_epochs_CNN = st.slider('Please select number of epochs for CNN', 1, 100, 3)
            slider_value_batch_size_CNN = st.select_slider('Please select batch size for CNN', options=['1024', '512', '256', '128', '64', '32'])

            # Train each model
            early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

            option_for_model_CNN = st.multiselect('Choose your model', ['Model 1 (Infection Happened) CNN','Model 2 (Infection Status) CNN','Model 3 (Neighbor - Multi-class) CNN'])
            
            if 'Model 1 (Infection Happened) CNN' in option_for_model_CNN:
                history1_CNN = model1_CNN.fit(X_train, y_train_infection_happened, validation_data=(X_test, y_test_infection_happened), epochs=slider_value_epochs_CNN, batch_size=int(slider_value_batch_size_CNN), callbacks=[early_stopping, lr_scheduler])
                # For Model 1 (Infection Happened)
                y_pred1_CNN = model1_CNN.predict(X_test)
                y_pred1_binary_CNN = (y_pred1_CNN > 0.5).astype(int)  # Convert probabilities to binary predictions

                precision1_CNN = precision_score(y_test_infection_happened, y_pred1_binary_CNN)
                recall1_CNN = recall_score(y_test_infection_happened, y_pred1_binary_CNN)
                f1_score1_CNN = f1_score(y_test_infection_happened, y_pred1_binary_CNN)
                roc_auc1_CNN = roc_auc_score(y_test_infection_happened, y_pred1_CNN)
                loss1_CNN, accuracy1_CNN = model1_CNN.evaluate(X_test, y_test_infection_happened)

                evluation_precision1_CNN = st.checkbox('Precision - Model 1 CNN')
                evluation_Recall1_CNN = st.checkbox('Recall - Model 1 CNN')
                evluation_F1_Score1_CNN = st.checkbox('F1 Score - Model 1 CNN')
                evluation_AUC_ROC1_CNN = st.checkbox('AUC-ROC - Model 1 CNN')
                evluation_Accuracy1_CNN = st.checkbox('Accuracy - Model 1 CNN')

                plot_accuracies_1_CNN = st.checkbox('Plot all the Accuracies - Model 1 CNN')
                plot_validation_and_training_accuracy_1_CNN = st.checkbox('Training and Validation Accuracies Over Epochs - Model 1 CNN')
                plot_validation_and_training_loss_1_CNN = st.checkbox('Training and Validation Loss Over Epochs - Model 1 CNN')
                plot_roc_curve_1_CNN = st.checkbox('ROC Curve - Model 1 CNN')
                confusion_matrix_1_CNN = st.checkbox('Confusion Matrix - Model 1 CNN')

                if evluation_precision1_CNN:
                    st.write('Precision: {:.2f}%'.format(precision1_CNN * 100))
                if evluation_Recall1_CNN:
                    st.write('Recall: {:.2f}%'.format(recall1_CNN * 100))
                if evluation_F1_Score1_CNN:
                    st.write('F1 Score: {:.2f}%'.format(f1_score1_CNN * 100))
                if evluation_AUC_ROC1_CNN:
                    st.write('AUC-ROC: {:.2f}%'.format(roc_auc1_CNN * 100))
                if evluation_Accuracy1_CNN:
                    st.write('Accuracy: {:.2f}%'.format(accuracy1_CNN * 100))
                
                if plot_accuracies_1_CNN:
                    # Create a bar chart
                    fig = go.Figure()

                    fig.add_trace(go.Bar(x=['Precision'], y=[precision1_CNN * 100], name='Precision', marker=dict(color='blue')))
                    fig.add_trace(go.Bar(x=['Recall'], y=[recall1_CNN * 100], name='Recall', marker=dict(color='green')))
                    fig.add_trace(go.Bar(x=['F1 Score'], y=[f1_score1_CNN * 100], name='F1 Score', marker=dict(color='orange')))
                    fig.add_trace(go.Bar(x=['ROC AUC'], y=[roc_auc1_CNN * 100], name='ROC AUC', marker=dict(color='red')))
                    fig.add_trace(go.Bar(x=['Accuracy'], y=[accuracy1_CNN * 100], name='Accuracy', marker=dict(color='purple')))

                    fig.update_layout(title='Model Evaluation Metrics',
                                    xaxis=dict(title='Metrics'),
                                    yaxis=dict(title='Value'),
                                    barmode='group')

                    # Display the bar chart in Streamlit
                    st.subheader('Model Evaluation Metrics - Model 1 CNN')
                    st.plotly_chart(fig)

                if plot_validation_and_training_accuracy_1_CNN:
                    # Extracting training and validation accuracies over epochs
                    train_accuracies = history1_CNN.history['accuracy']
                    val_accuracies = history1_CNN.history['val_accuracy']

                    # Plotting accuracies over epochs using Plotly
                    fig = go.Figure()

                    fig.add_trace(go.Scatter(x=list(range(1, len(train_accuracies) + 1)), y=train_accuracies * 100,
                                            mode='lines+markers', name='Training Accuracy'))
                    fig.add_trace(go.Scatter(x=list(range(1, len(val_accuracies) + 1)), y=val_accuracies * 100,
                                            mode='lines+markers', name='Validation Accuracy'))

                    fig.update_layout(title='Training and Validation Accuracies Over Epochs',
                                    xaxis=dict(title='Epochs'),
                                    yaxis=dict(title='Accuracy'),
                                    legend=dict(x=0, y=1, traceorder='normal'))

                    # Display the plot in Streamlit
                    st.subheader('Accuracies Over Epochs - Model 1 CNN')
                    st.plotly_chart(fig)

                if plot_validation_and_training_loss_1_CNN:
                    # Extracting training and validation losses over epochs
                    train_losses = history1_CNN.history['loss']
                    val_losses = history1_CNN.history['val_loss']

                    # Plotting accuracies and losses over epochs using Plotly
                    fig = go.Figure()

                    fig.add_trace(go.Scatter(x=list(range(1, len(train_losses) + 1)), y=train_losses,
                                            mode='lines+markers', name='Training Loss'))
                    fig.add_trace(go.Scatter(x=list(range(1, len(val_losses) + 1)), y=val_losses,
                                            mode='lines+markers', name='Validation Loss'))

                    fig.update_layout(title='Training and Validation Metrics Over Epochs',
                                    xaxis=dict(title='Epochs'),
                                    yaxis=dict(title='Value'),
                                    legend=dict(x=0, y=1, traceorder='normal'))

                    # Display the plot in Streamlit
                    st.subheader('Losses Over Epochs - Model 1 CNN')
                    st.plotly_chart(fig)

                if plot_roc_curve_1_CNN:
                    # Calculate ROC curve
                    fpr1_CNN, tpr1_CNN, thresholds1_CNN = roc_curve(y_test_infection_happened, y_pred1_CNN)

                    # Create the ROC curve trace
                    roc_curve_trace = go.Scatter(x=fpr1_CNN, y=tpr1_CNN, mode='lines', name='Model 1 (Infection Happened) CNN')

                    # Layout settings
                    layout = go.Layout(
                        title='ROC Curve - Model 1 CNN',
                        xaxis=dict(title='False Positive Rate'),
                        yaxis=dict(title='True Positive Rate'),
                    )

                    # Create the figure
                    fig = go.Figure(data=[roc_curve_trace], layout=layout)

                    # Streamlit app
                    st.subheader('ROC Curve Visualization - Model 1 CNN')

                    # Plot the ROC curve using st.plotly_chart
                    st.plotly_chart(fig)

                if confusion_matrix_1_CNN:
                    # Calculate confusion matrix
                    cm1_CNN = confusion_matrix(y_test_infection_happened, y_pred1_binary_CNN)

                    # Create a Seaborn heatmap
                    plt.figure(figsize=(8, 6))
                    sns.heatmap(cm1_CNN, annot=True, fmt='d', cmap='Blues', cbar=False)
                    plt.xlabel('Predicted Labels')
                    plt.ylabel('True Labels')
                    plt.title('Confusion Matrix - Model 1 (Infection Happened) CNN')

                    # Display the confusion matrix in Streamlit
                    st.subheader('Confusion Matrix Visualization')
                    st.pyplot(plt)

            if 'Model 2 (Infection Status) CNN' in option_for_model_CNN:
                    history2_CNN = model2_CNN.fit(X_train, y_train_infection_status, validation_data=(X_test, y_test_infection_status), epochs=slider_value_epochs_CNN, batch_size=int(slider_value_batch_size_CNN), callbacks=[early_stopping, lr_scheduler])
                    # For Model 2 (Infection Status)
                    y_pred2_CNN = model2_CNN.predict(X_test)
                    y_pred2_binary_CNN = (y_pred2_CNN > 0.5).astype(int)  # Convert probabilities to binary predictions

                    precision2_CNN = precision_score(y_test_infection_status, y_pred2_binary_CNN)
                    recall2_CNN = recall_score(y_test_infection_status, y_pred2_binary_CNN)
                    f1_score2_CNN = f1_score(y_test_infection_status, y_pred2_binary_CNN)
                    roc_auc2_CNN = roc_auc_score(y_test_infection_status, y_pred2_CNN)
                    loss2_CNN, accuracy2_CNN = model2_CNN.evaluate(X_test, y_test_infection_status)

                    evluation_precision2_CNN = st.checkbox('Precision - Model 2 CNN')
                    evluation_Recall2_CNN = st.checkbox('Recall - Model 2 CNN')
                    evluation_F1_Score2_CNN = st.checkbox('F1 Score - Model 2 CNN')
                    evluation_AUC_ROC2_CNN = st.checkbox('AUC-ROC - Model 2 CNN')
                    evluation_Accuracy2_CNN = st.checkbox('Accuracy - Model 2 CNN')

                    plot_accuracies_2_CNN = st.checkbox('Plot all the Accuracies - Model 2 CNN')
                    plot_validation_and_training_accuracy_2_CNN = st.checkbox('Training and Validation Accuracies Over Epochs - Model 2 CNN')
                    plot_validation_and_training_loss_2_CNN = st.checkbox('Training and Validation Loss Over Epochs - Model 2 CNN')
                    plot_roc_curve_2_CNN = st.checkbox('ROC Curve - Model 2 CNN')
                    confusion_matrix_2_CNN = st.checkbox('Confusion Matrix - Model 2 CNN')

                    if evluation_precision2_CNN:
                        st.write('Precision: {:.2f}%'.format(precision2_CNN * 100))
                    if evluation_Recall2_CNN:
                        st.write('Recall: {:.2f}%'.format(recall2_CNN * 100))
                    if evluation_F1_Score2_CNN:
                        st.write('F1 Score: {:.2f}%'.format(f1_score2_CNN * 100))
                    if evluation_AUC_ROC2_CNN:
                        st.write('AUC-ROC: {:.2f}%'.format(roc_auc2_CNN * 100))
                    if evluation_Accuracy2_CNN:
                        st.write('Accuracy: {:.2f}%'.format(accuracy2_CNN * 100))
                    
                    if plot_accuracies_2_CNN:
                        # Create a bar chart
                        fig = go.Figure()

                        fig.add_trace(go.Bar(x=['Precision'], y=[precision2_CNN * 100], name='Precision', marker=dict(color='blue')))
                        fig.add_trace(go.Bar(x=['Recall'], y=[recall2_CNN * 100], name='Recall', marker=dict(color='green')))
                        fig.add_trace(go.Bar(x=['F1 Score'], y=[f1_score2_CNN * 100], name='F1 Score', marker=dict(color='orange')))
                        fig.add_trace(go.Bar(x=['ROC AUC'], y=[roc_auc2_CNN * 100], name='ROC AUC', marker=dict(color='red')))
                        fig.add_trace(go.Bar(x=['Accuracy'], y=[accuracy2_CNN * 100], name='Accuracy', marker=dict(color='purple')))

                        fig.update_layout(title='Model Evaluation Metrics',
                                        xaxis=dict(title='Metrics'),
                                        yaxis=dict(title='Value'),
                                        barmode='group')

                        # Display the bar chart in Streamlit
                        st.subheader('Model Evaluation Metrics - Model 2 CNN')
                        st.plotly_chart(fig)

                    if plot_validation_and_training_accuracy_2_CNN:
                        # Extracting training and validation accuracies over epochs
                        train_accuracies = history2_CNN.history['accuracy']
                        val_accuracies = history2_CNN.history['val_accuracy']

                        # Plotting accuracies over epochs using Plotly
                        fig = go.Figure()

                        fig.add_trace(go.Scatter(x=list(range(1, len(train_accuracies) + 1)), y=train_accuracies * 100,
                                                mode='lines+markers', name='Training Accuracy'))
                        fig.add_trace(go.Scatter(x=list(range(1, len(val_accuracies) + 1)), y=val_accuracies * 100,
                                                mode='lines+markers', name='Validation Accuracy'))

                        fig.update_layout(title='Training and Validation Accuracies Over Epochs',
                                        xaxis=dict(title='Epochs'),
                                        yaxis=dict(title='Accuracy'),
                                        legend=dict(x=0, y=1, traceorder='normal'))

                        # Display the plot in Streamlit
                        st.subheader('Accuracies Over Epochs - Model 2 CNN')
                        st.plotly_chart(fig)

                    if plot_validation_and_training_loss_2_CNN:
                        # Extracting training and validation losses over epochs
                        train_losses = history2_CNN.history['loss']
                        val_losses = history2_CNN.history['val_loss']

                        # Plotting accuracies and losses over epochs using Plotly
                        fig = go.Figure()

                        fig.add_trace(go.Scatter(x=list(range(1, len(train_losses) + 1)), y=train_losses,
                                                mode='lines+markers', name='Training Loss'))
                        fig.add_trace(go.Scatter(x=list(range(1, len(val_losses) + 1)), y=val_losses,
                                                mode='lines+markers', name='Validation Loss'))

                        fig.update_layout(title='Training and Validation Metrics Over Epochs',
                                        xaxis=dict(title='Epochs'),
                                        yaxis=dict(title='Value'),
                                        legend=dict(x=0, y=1, traceorder='normal'))

                        # Display the plot in Streamlit
                        st.subheader('Losses Over Epochs - Model 2 CNN')
                        st.plotly_chart(fig)

                    if plot_roc_curve_2_CNN:
                        # Calculate ROC curve
                        fpr2_CNN, tpr2_CNN, thresholds2_CNN = roc_curve(y_test_infection_happened, y_pred2_CNN)

                        # Create the ROC curve trace
                        roc_curve_trace = go.Scatter(x=fpr2_CNN, y=tpr2_CNN, mode='lines', name='Model 2 (Infection Happened) CNN')

                        # Layout settings
                        layout = go.Layout(
                            title='ROC Curve - Model 2 CNN',
                            xaxis=dict(title='False Positive Rate'),
                            yaxis=dict(title='True Positive Rate'),
                        )

                        # Create the figure
                        fig = go.Figure(data=[roc_curve_trace], layout=layout)

                        # Streamlit app
                        st.subheader('ROC Curve Visualization - Model 2 CNN')

                        # Plot the ROC curve using st.plotly_chart
                        st.plotly_chart(fig)

                    if confusion_matrix_2_CNN:
                        # Calculate confusion matrix
                        cm2_CNN = confusion_matrix(y_test_infection_happened, y_pred2_binary_CNN)

                        # Create a Seaborn heatmap
                        plt.figure(figsize=(8, 6))
                        sns.heatmap(cm2_CNN, annot=True, fmt='d', cmap='Blues', cbar=False)
                        plt.xlabel('Predicted Labels')
                        plt.ylabel('True Labels')
                        plt.title('Confusion Matrix - Model 2 (Infection Happened) CNN')

                        # Display the confusion matrix in Streamlit
                        st.subheader('Confusion Matrix Visualization')
                        st.pyplot(plt)

            if 'Model 3 (Neighbor - Multi-class) CNN' in option_for_model_CNN:
                history3_CNN = model3_CNN.fit(X_train, y_train_neighbor_encoded, validation_data=(X_test, y_test_neighbor_encoded), epochs=slider_value_epochs_CNN, batch_size=int(slider_value_batch_size_CNN), callbacks=[early_stopping, lr_scheduler])
                # For Model 3 (Neighbor - Multi-class)
                y_pred3_CNN = model3_CNN.predict(X_test)
                y_pred3_classes_CNN = np.argmax(y_pred3_CNN, axis=1)  # Convert probabilities to class labels
                y_test_neighbor_classes = np.argmax(y_test_neighbor_encoded, axis=1)

                precision3_CNN = precision_score(y_test_neighbor_classes, y_pred3_classes_CNN, average='micro')
                recall3_CNN = recall_score(y_test_neighbor_classes, y_pred3_classes_CNN, average='micro')
                f1_score3_CNN = f1_score(y_test_neighbor_classes, y_pred3_classes_CNN, average='micro')

                # For multi-class AUC-ROC, you need to binarize the labels and calculate ROC-AUC for each class
                y_test_neighbor_binary = label_binarize(y_test_neighbor_classes, classes=np.arange(101))  # Assuming 101 classes

                # Calculate ROC-AUC for each class
                roc_auc3_CNN = roc_auc_score(y_test_neighbor_binary, y_pred3_CNN, average='micro')
                loss3_CNN, accuracy3_CNN = model3_CNN.evaluate(X_test, y_test_neighbor_encoded)

                evluation_precision3_CNN = st.checkbox('Precision - Model 3 CNN')
                evluation_Recall3_CNN = st.checkbox('Recall - Model 3 CNN')
                evluation_F1_Score3_CNN = st.checkbox('F1 Score - Model 3 CNN')
                evluation_AUC_ROC3_CNN = st.checkbox('Micro-average AUC-ROC - Model 3 CNN')
                evluation_Accuracy3_CNN = st.checkbox('Accuracy - Model 3 CNN')

                plot_accuracies_3_CNN = st.checkbox('Plot all the Accuracies - Model 3 CNN')
                plot_validation_and_training_accuracy_3_CNN = st.checkbox('Training and Validation Accuracies Over Epochs - Model 3 CNN')
                plot_validation_and_training_loss_3_CNN = st.checkbox('Training and Validation Loss Over Epochs - Model 3 CNN')
                plot_roc_curve_3_CNN = st.checkbox('ROC Curve - Model 3 CNN')

                if evluation_precision3_CNN:
                    st.write('Precision: {:.2f}%'.format(precision3_CNN * 100))
                if evluation_Recall3_CNN:
                    st.write('Recall: {:.2f}%'.format(recall3_CNN * 100))
                if evluation_F1_Score3_CNN:
                    st.write('F1 Score: {:.2f}%'.format(f1_score3_CNN * 100))
                if evluation_AUC_ROC3_CNN:
                    st.write('Micro-average AUC-ROC: {:.2f}%'.format(roc_auc3_CNN * 100))
                if evluation_Accuracy3_CNN:
                    st.write('Accuracy: {:.2f}%'.format(accuracy3_CNN * 100))
                
                if plot_accuracies_3_CNN:
                    # Create a bar chart
                    fig = go.Figure()

                    fig.add_trace(go.Bar(x=['Precision'], y=[precision3_CNN * 100], name='Precision', marker=dict(color='blue')))
                    fig.add_trace(go.Bar(x=['Recall'], y=[recall3_CNN * 100], name='Recall', marker=dict(color='green')))
                    fig.add_trace(go.Bar(x=['F1 Score'], y=[f1_score3_CNN * 100], name='F1 Score', marker=dict(color='orange')))
                    fig.add_trace(go.Bar(x=['Micro-average AUC-ROC'], y=[roc_auc3_CNN * 100], name='ROC AUC', marker=dict(color='red')))
                    fig.add_trace(go.Bar(x=['Accuracy'], y=[accuracy3_CNN * 100], name='Accuracy', marker=dict(color='purple')))

                    fig.update_layout(title='Model Evaluation Metrics',
                                    xaxis=dict(title='Metrics'),
                                    yaxis=dict(title='Value'),
                                    barmode='group')

                    # Display the bar chart in Streamlit
                    st.subheader('Model Evaluation Metrics - Model 3 CNN')
                    st.plotly_chart(fig)

                if plot_validation_and_training_accuracy_3_CNN:
                    # Extracting training and validation accuracies over epochs
                    train_accuracies = history3_CNN.history['accuracy']
                    val_accuracies = history3_CNN.history['val_accuracy']

                    # Plotting accuracies over epochs using Plotly
                    fig = go.Figure()

                    fig.add_trace(go.Scatter(x=list(range(1, len(train_accuracies) + 1)), y=train_accuracies * 100,
                                            mode='lines+markers', name='Training Accuracy'))
                    fig.add_trace(go.Scatter(x=list(range(1, len(val_accuracies) + 1)), y=val_accuracies * 100,
                                            mode='lines+markers', name='Validation Accuracy'))

                    fig.update_layout(title='Training and Validation Accuracies Over Epochs',
                                    xaxis=dict(title='Epochs'),
                                    yaxis=dict(title='Accuracy'),
                                    legend=dict(x=0, y=1, traceorder='normal'))

                    # Display the plot in Streamlit
                    st.subheader('Accuracies Over Epochs - Model 3 CNN')
                    st.plotly_chart(fig)

                if plot_validation_and_training_loss_3_CNN:
                    # Extracting training and validation losses over epochs
                    train_losses = history3_CNN.history['loss']
                    val_losses = history3_CNN.history['val_loss']

                    # Plotting accuracies and losses over epochs using Plotly
                    fig = go.Figure()

                    fig.add_trace(go.Scatter(x=list(range(1, len(train_losses) + 1)), y=train_losses,
                                            mode='lines+markers', name='Training Loss'))
                    fig.add_trace(go.Scatter(x=list(range(1, len(val_losses) + 1)), y=val_losses,
                                            mode='lines+markers', name='Validation Loss'))

                    fig.update_layout(title='Training and Validation Metrics Over Epochs',
                                    xaxis=dict(title='Epochs'),
                                    yaxis=dict(title='Value'),
                                    legend=dict(x=0, y=1, traceorder='normal'))

                    # Display the plot in Streamlit
                    st.subheader('Losses Over Epochs - Model 3 CNN')
                    st.plotly_chart(fig)

                if plot_roc_curve_3_CNN:
                    # Calculate ROC curve
                    fpr3_CNN, tpr3_CNN, thresholds3_CNN = roc_curve(y_test_neighbor_binary.ravel(), y_pred3_CNN.ravel())

                    # Create the ROC curve trace
                    roc_curve_trace = go.Scatter(x=fpr3_CNN, y=tpr3_CNN, mode='lines', name='Model 3 (Neighbor - Multi-class) CNN')

                    # Layout settings
                    layout = go.Layout(
                        title='ROC Curve - Model 3 CNN',
                        xaxis=dict(title='False Positive Rate'),
                        yaxis=dict(title='True Positive Rate'),
                    )

                    # Create the figure
                    fig = go.Figure(data=[roc_curve_trace], layout=layout)

                    # Streamlit app
                    st.subheader('ROC Curve Visualization - Model 3 CNN')

                    # Plot the ROC curve using st.plotly_chart
                    st.plotly_chart(fig)
