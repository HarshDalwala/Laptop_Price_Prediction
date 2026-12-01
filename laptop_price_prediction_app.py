import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR


# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Laptop Price Prediction App",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Laptop Price Prediction App")
st.caption("Explore laptop data, train regression models, and predict laptop prices.")


# ---------------------------------------------------------
# Data Collection
# ---------------------------------------------------------
base_folder = Path(
    r"C:\Users\admin\Desktop\Tops Technology\Machine Learning\data set\0 Projects\0 Final Projects\Project 1 - Regression Problem - Laptop\Laptop_Price_Prediction.csv"
)

# If the full path is unavailable, check the Python file's folder.
if not base_folder.exists():
    local_folder = Path(__file__).resolve().parent

    possible_files = [
        local_folder / "Laptop_Price_Prediction.csv",
        local_folder / "Laptop_Price_Prediction(1).csv"
    ]

    dataset_path = next(
        (file for file in possible_files if file.exists()),
        None
    )
else:
    dataset_path = base_folder

if dataset_path is None:
    st.error(
        "Dataset file not found. Please check the CSV path or keep "
        "'Laptop_Price_Prediction.csv' in the same folder as this Python file."
    )
    st.stop()

df_original = pd.read_csv(dataset_path)


# ---------------------------------------------------------
# Required Columns
# ---------------------------------------------------------
required_columns = [
    "Brand",
    "Processor_Speed",
    "RAM_Size",
    "Storage_Capacity",
    "Screen_Size",
    "Weight",
    "Price"
]

missing_columns = [
    column for column in required_columns
    if column not in df_original.columns
]

if missing_columns:
    st.error(f"Required columns are missing: {missing_columns}")
    st.stop()

df_original = df_original[required_columns].copy()


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------
df = df_original.copy()

# Remove extra spaces from text values
df["Brand"] = df["Brand"].astype("string").str.strip()

# Convert numerical columns to numeric format
numeric_columns = [
    "Processor_Speed",
    "RAM_Size",
    "Storage_Capacity",
    "Screen_Size",
    "Weight",
    "Price"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Count and remove duplicate rows
duplicate_count = df.duplicated().sum()
df.drop_duplicates(inplace=True)

# Remove rows where target Price is missing
df.dropna(subset=["Price"], inplace=True)

# Fill numerical missing values using median
for column in numeric_columns:
    if df[column].isnull().sum() > 0:
        df[column] = df[column].fillna(df[column].median())

# Fill missing Brand using mode
if df["Brand"].isnull().sum() > 0:
    df["Brand"] = df["Brand"].fillna(df["Brand"].mode()[0])

if df.empty:
    st.error("No usable records are available after data cleaning.")
    st.stop()

target_column = "Price"
feature_columns = [
    "Brand",
    "Processor_Speed",
    "RAM_Size",
    "Storage_Capacity",
    "Screen_Size",
    "Weight"
]

num_col = [
    "Processor_Speed",
    "RAM_Size",
    "Storage_Capacity",
    "Screen_Size",
    "Weight"
]

cat_col = ["Brand"]


# ---------------------------------------------------------
# Sidebar: Navigation ONLY
# ---------------------------------------------------------
st.sidebar.header("Navigation")

if "active_section" not in st.session_state:
    st.session_state.active_section = "Data Collection"

if st.sidebar.button("Data Collection", use_container_width=True):
    st.session_state.active_section = "Data Collection"

if st.sidebar.button("Data Cleaning", use_container_width=True):
    st.session_state.active_section = "Data Cleaning"

if st.sidebar.button("EDA - Exploratory Data Analysis", use_container_width=True):
    st.session_state.active_section = "EDA"

if st.sidebar.button("Train-Test Split", use_container_width=True):
    st.session_state.active_section = "Train-Test Split"

if st.sidebar.button("Model Training - 10 Models", use_container_width=True):
    st.session_state.active_section = "Model Training"

if st.sidebar.button("Best Model", use_container_width=True):
    st.session_state.active_section = "Best Model"

if st.sidebar.button("Prediction", use_container_width=True):
    st.session_state.active_section = "Prediction"

active_section = st.session_state.active_section


# ---------------------------------------------------------
# Model List
# ---------------------------------------------------------
model_list = [
    "Decision Tree Regressor",
    "Random Forest Regressor",
    "Gradient Boosting Regressor",
    "Linear Regression",
    "Ridge Regression",
    "Lasso Regression",
    "K-Nearest Neighbors Regressor",
    "AdaBoost Regressor",
    "Support Vector Regressor",
    "Polynomial Regression"
]


# ---------------------------------------------------------
# Main Screen: Section-specific Settings
# ---------------------------------------------------------
test_size = st.session_state.get("test_size", 0.2)
random_state = st.session_state.get("random_state", 42)

analysis_type = None
col_name = None
col1_name = None
multi_columns = None

if active_section == "Train-Test Split":
    st.header("Train-Test Split Settings")

    test_size = st.slider(
        "Select Test Size",
        min_value=0.1,
        max_value=0.5,
        value=float(test_size),
        step=0.1,
        key="test_size"
    )

    random_state = st.number_input(
        "Select Random State",
        min_value=0,
        max_value=1000,
        value=int(random_state),
        step=1,
        key="random_state"
    )

elif active_section == "EDA":
    st.header("EDA - Exploratory Data Analysis")

    analysis_type = st.selectbox(
        "Select a feature for analysis",
        [
            "Univariate Analysis",
            "Bivariate Analysis",
            "Multivariate Analysis"
        ],
        key="eda_analysis_type"
    )

    if analysis_type == "Univariate Analysis":
        col_name = st.selectbox(
            "Select the column for Univariate Analysis",
            df.columns.tolist(),
            key="eda_univariate_column"
        )

    elif analysis_type == "Bivariate Analysis":
        col1_name = st.selectbox(
            "Select a feature for comparison with Price",
            feature_columns,
            key="eda_bivariate_column"
        )

    elif analysis_type == "Multivariate Analysis":
        multi_columns = st.multiselect(
            "Select numerical columns for Multivariate Analysis",
            num_col,
            default=num_col[:min(4, len(num_col))],
            key="eda_multivariate_columns"
        )


# ---------------------------------------------------------
# Train-Test Split
# ---------------------------------------------------------
x = df[feature_columns].copy()
y = df[target_column].copy()

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=test_size,
    random_state=int(random_state)
)


# ---------------------------------------------------------
# Data Preprocessing
# Encoding: One-Hot Encoding
# Scaling: StandardScaler on numerical columns
# ---------------------------------------------------------
x_train_encoded = pd.get_dummies(x_train)
x_test_encoded = pd.get_dummies(x_test)

# Keep the same columns in train and test data
x_test_encoded = x_test_encoded.reindex(
    columns=x_train_encoded.columns,
    fill_value=0
)

encoded_columns = x_train_encoded.columns.tolist()

# Scaling numerical columns
scaler = StandardScaler()

x_train_processed = x_train_encoded.copy()
x_test_processed = x_test_encoded.copy()

if num_col:
    x_train_processed[num_col] = scaler.fit_transform(
        x_train_encoded[num_col]
    )

    x_test_processed[num_col] = scaler.transform(
        x_test_encoded[num_col]
    )

x_train_processed = x_train_processed.astype(float)
x_test_processed = x_test_processed.astype(float)

# Clear previously trained models if train-test settings change.
current_training_config = (float(test_size), int(random_state))

if (
    "saved_training_config" in st.session_state
    and st.session_state.saved_training_config != current_training_config
):
    for key in [
        "trained_models",
        "model_results",
        "best_model",
        "best_model_name",
        "saved_training_config"
    ]:
        st.session_state.pop(key, None)


# ---------------------------------------------------------
# Model Creation
# ---------------------------------------------------------
def create_models():
    return {
        "Decision Tree Regressor": DecisionTreeRegressor(
            random_state=int(random_state)
        ),

        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            random_state=int(random_state),
            n_jobs=-1
        ),

        "Gradient Boosting Regressor": GradientBoostingRegressor(
            random_state=int(random_state)
        ),

        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(),

        "Lasso Regression": Lasso(max_iter=10000),

        "K-Nearest Neighbors Regressor": KNeighborsRegressor(
            n_neighbors=5
        ),

        "AdaBoost Regressor": AdaBoostRegressor(
            random_state=int(random_state)
        ),

        "Support Vector Regressor": SVR(),

        "Polynomial Regression": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            LinearRegression()
        )
    }


# ---------------------------------------------------------
# Model Evaluation
# ---------------------------------------------------------
def evaluate_model(model, x_test_data, y_test_data):
    prediction = model.predict(x_test_data)

    mse = mean_squared_error(y_test_data, prediction)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_data, prediction)
    r2 = r2_score(y_test_data, prediction)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    }


# ---------------------------------------------------------
# Model Download
# Download includes model and required preprocessing objects.
# ---------------------------------------------------------
def download_model(model, model_name, file_name, button_label):
    model_package = {
        "model": model,
        "model_name": model_name,
        "scaler": scaler,
        "numeric_columns": num_col,
        "feature_columns": feature_columns,
        "encoded_columns": encoded_columns,
        "target_column": target_column
    }

    model_bytes = pickle.dumps(model_package)

    st.download_button(
        label=button_label,
        data=model_bytes,
        file_name=file_name,
        mime="application/octet-stream"
    )


# ---------------------------------------------------------
# Data Collection
# ---------------------------------------------------------
if active_section == "Data Collection":
    st.header("Data Collection")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", f"{df_original.shape[0]:,}")
    col2.metric("Total Columns", df_original.shape[1])
    col3.metric("Target Column", target_column)

    st.subheader("Dataset Path")
    st.write(str(dataset_path))

    st.subheader("Dataset Preview")
    st.dataframe(df_original.head(), use_container_width=True)

    st.subheader("Dataset Columns")
    st.write(df_original.columns.tolist())

    st.subheader("Laptop Brand Distribution")
    brand_chart = px.pie(
        df,
        names="Brand",
        title="Laptop Records by Brand"
    )
    st.plotly_chart(brand_chart, use_container_width=True)


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------
elif active_section == "Data Cleaning":
    st.header("Data Cleaning")

    col1, col2, col3 = st.columns(3)
    col1.metric("Original Rows", f"{df_original.shape[0]:,}")
    col2.metric("Cleaned Rows", f"{df.shape[0]:,}")
    col3.metric("Duplicates Removed", int(duplicate_count))

    st.subheader("Missing Values Before Cleaning")
    missing_before = df_original.isnull().sum().reset_index()
    missing_before.columns = ["Column", "Missing Values"]
    st.dataframe(missing_before, use_container_width=True)

    st.subheader("Missing Values After Cleaning")
    missing_after = df.isnull().sum().reset_index()
    missing_after.columns = ["Column", "Missing Values"]
    st.dataframe(missing_after, use_container_width=True)

    st.subheader("Cleaning Steps")
    st.write("1. Removed extra spaces from Brand values.")
    st.write("2. Converted numerical columns into numeric format.")
    st.write("3. Removed duplicate rows.")
    st.write("4. Removed rows where target Price was missing.")
    st.write("5. Filled numerical missing values using the median.")
    st.write("6. Filled missing Brand values using the mode.")

    st.subheader("Cleaned Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)


# ---------------------------------------------------------
# EDA - Exploratory Data Analysis
# ---------------------------------------------------------
elif active_section == "EDA":
    col1, col2 = st.columns(2)

    if analysis_type == "Univariate Analysis":
        if col_name in num_col + [target_column]:
            chart1 = px.histogram(
                df,
                x=col_name,
                title=f"Distribution of {col_name}"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.box(
                df,
                y=col_name,
                title=f"Box Plot of {col_name}"
            )
            col2.plotly_chart(chart2, use_container_width=True)

        elif col_name in cat_col:
            brand_count = df[col_name].value_counts().reset_index()
            brand_count.columns = [col_name, "Count"]

            chart1 = px.bar(
                brand_count,
                x=col_name,
                y="Count",
                title=f"Count of {col_name}"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.pie(
                brand_count,
                names=col_name,
                values="Count",
                title=f"Distribution of {col_name}"
            )
            col2.plotly_chart(chart2, use_container_width=True)

    elif analysis_type == "Bivariate Analysis":
        if col1_name in num_col:
            chart1 = px.scatter(
                df,
                x=col1_name,
                y=target_column,
                title=f"{col1_name} vs Laptop Price"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            eda_df = df.copy()
            range_column = f"{col1_name}_Range"
            eda_df[range_column] = pd.cut(
                eda_df[col1_name],
                bins=5,
                duplicates="drop"
            ).astype(str)

            chart2 = px.box(
                eda_df,
                x=range_column,
                y=target_column,
                title=f"Laptop Price by {col1_name} Range"
            )
            col2.plotly_chart(chart2, use_container_width=True)

        else:
            average_price = (
                df.groupby(col1_name)[target_column]
                .mean()
                .reset_index()
                .sort_values(target_column, ascending=False)
            )

            chart1 = px.bar(
                average_price,
                x=col1_name,
                y=target_column,
                title=f"Average Laptop Price by {col1_name}"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.box(
                df,
                x=col1_name,
                y=target_column,
                title=f"Price Distribution by {col1_name}"
            )
            col2.plotly_chart(chart2, use_container_width=True)

    elif analysis_type == "Multivariate Analysis":
        if len(multi_columns) >= 2:
            chart1 = px.scatter_matrix(
                df,
                dimensions=multi_columns,
                color="Brand",
                title="Laptop Features Scatter Matrix by Brand"
            )
            st.plotly_chart(chart1, use_container_width=True)
        else:
            st.info("Please select at least two numerical columns.")


# ---------------------------------------------------------
# Train-Test Split Summary
# ---------------------------------------------------------
elif active_section == "Train-Test Split":
    st.subheader("Train-Test Split Summary")

    st.write(f"X Train Shape: {x_train.shape}")
    st.write(f"X Test Shape: {x_test.shape}")
    st.write(f"Y Train Shape: {y_train.shape}")
    st.write(f"Y Test Shape: {y_test.shape}")

    st.subheader("Encoding and Scaling")
    st.write("Categorical Columns:", cat_col)
    st.write("Numerical Columns:", num_col)
    st.write("Encoded Training Shape:", x_train_encoded.shape)
    st.write("Encoded Testing Shape:", x_test_encoded.shape)

    st.success(
        "One-Hot Encoding and Standard Scaling completed. "
        "The scaler was fitted on training data only."
    )


# ---------------------------------------------------------
# Model Training: 10 Models
# ---------------------------------------------------------
elif active_section == "Model Training":
    st.header("Train 10 Regression Models")

    st.write("Click the button below to train and compare all 10 models.")

    if st.button("Train All 10 Models"):
        all_models = create_models()
        trained_models = {}
        result_list = []

        progress = st.progress(0)
        status = st.empty()

        for index, (name, model) in enumerate(all_models.items()):
            status.write(f"Training: {name}")

            model.fit(x_train_processed, y_train)
            trained_models[name] = model

            scores = evaluate_model(
                model,
                x_test_processed,
                y_test
            )
            scores["Model"] = name
            result_list.append(scores)

            progress.progress((index + 1) / len(all_models))

        results_df = pd.DataFrame(result_list)
        results_df = results_df.sort_values(
            "RMSE",
            ascending=True
        ).reset_index(drop=True)

        st.session_state.trained_models = trained_models
        st.session_state.model_results = results_df
        st.session_state.trained_test_size = test_size
        st.session_state.trained_random_state = int(random_state)
        st.session_state.saved_training_config = current_training_config

        st.success("All 10 regression models trained successfully!")
        status.empty()

    if "model_results" in st.session_state:
        st.subheader("Model Performance Comparison")
        st.dataframe(
            st.session_state.model_results,
            use_container_width=True
        )

        st.subheader("Model Performance Chart")
        chart = px.bar(
            st.session_state.model_results,
            x="Model",
            y="RMSE",
            title="RMSE Comparison (Lower is Better)",
            text_auto=".2f"
        )
        st.plotly_chart(chart, use_container_width=True)

        st.subheader("Download Specific Model")
        download_choice = st.selectbox(
            "Select a model to download",
            list(st.session_state.trained_models.keys()),
            key="download_laptop_model"
        )

        download_model(
            st.session_state.trained_models[download_choice],
            download_choice,
            download_choice.lower().replace(" ", "_") + ".pkl",
            "Download Selected Model"
        )

    else:
        st.info("Click 'Train All 10 Models' to train the models.")


# ---------------------------------------------------------
# Best Model
# ---------------------------------------------------------
elif active_section == "Best Model":
    st.header("Best Model Selection")

    if "model_results" in st.session_state:
        results_df = st.session_state.model_results.copy()

        # Best model is selected using the lowest RMSE.
        best_model_name = results_df.iloc[0]["Model"]
        best_model = st.session_state.trained_models[best_model_name]
        best_result = results_df.iloc[0]

        st.subheader("Model Comparison")
        st.dataframe(results_df, use_container_width=True)

        st.success(f"Best Model: {best_model_name}")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("MAE", f"{best_result['MAE']:,.2f}")
        col2.metric("MSE", f"{best_result['MSE']:,.2f}")
        col3.metric("RMSE", f"{best_result['RMSE']:,.2f}")
        col4.metric("R² Score", f"{best_result['R2 Score']:.4f}")

        st.session_state.best_model = best_model
        st.session_state.best_model_name = best_model_name

        download_model(
            best_model,
            best_model_name,
            "laptop_best_model.pkl",
            "Download Best Model"
        )

        y_pred = best_model.predict(x_test_processed)

        comparison_df = pd.DataFrame({
            "Actual Price": y_test.values,
            "Predicted Price": y_pred
        })

        st.subheader("Actual vs Predicted Price")
        chart = px.scatter(
            comparison_df,
            x="Actual Price",
            y="Predicted Price",
            title="Actual Price vs Predicted Price"
        )
        st.plotly_chart(chart, use_container_width=True)

    else:
        st.info("First go to Model Training and train all 10 models.")


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------
elif active_section == "Prediction":
    st.header("Laptop Price Prediction")
    st.write("Enter laptop details to predict the estimated price.")

    if "best_model" not in st.session_state:
        st.warning("Please train all 10 models and select the Best Model first.")

    else:
        best_model = st.session_state.best_model
        best_model_name = st.session_state.best_model_name

        st.info(f"Prediction Model: {best_model_name}")

        with st.form("laptop_prediction_form"):
            col1, col2 = st.columns(2)

            with col1:
                brand = st.selectbox(
                    "Laptop Brand",
                    sorted(df["Brand"].unique().tolist())
                )

                processor_speed = st.number_input(
                    "Processor Speed (GHz)",
                    min_value=float(df["Processor_Speed"].min()),
                    max_value=float(df["Processor_Speed"].max()),
                    value=float(df["Processor_Speed"].median()),
                    step=0.1
                )

                ram_size = st.selectbox(
                    "RAM Size (GB)",
                    sorted(df["RAM_Size"].unique().tolist())
                )

            with col2:
                storage_capacity = st.selectbox(
                    "Storage Capacity (GB)",
                    sorted(df["Storage_Capacity"].unique().tolist())
                )

                screen_size = st.number_input(
                    "Screen Size (inches)",
                    min_value=float(df["Screen_Size"].min()),
                    max_value=float(df["Screen_Size"].max()),
                    value=float(df["Screen_Size"].median()),
                    step=0.1
                )

                weight = st.number_input(
                    "Weight (kg)",
                    min_value=float(df["Weight"].min()),
                    max_value=float(df["Weight"].max()),
                    value=float(df["Weight"].median()),
                    step=0.1
                )

            predict_button = st.form_submit_button("Predict Laptop Price")

        if predict_button:
            input_data = pd.DataFrame([{
                "Brand": brand,
                "Processor_Speed": processor_speed,
                "RAM_Size": ram_size,
                "Storage_Capacity": storage_capacity,
                "Screen_Size": screen_size,
                "Weight": weight
            }])

            # Apply the same encoding used during model training.
            input_encoded = pd.get_dummies(input_data)
            input_encoded = input_encoded.reindex(
                columns=encoded_columns,
                fill_value=0
            )

            # Apply the fitted scaler to numerical columns.
            if num_col:
                input_encoded[num_col] = scaler.transform(
                    input_encoded[num_col]
                )

            input_encoded = input_encoded.astype(float)

            prediction = best_model.predict(input_encoded)[0]

            st.subheader("Prediction Result")
            st.success("Laptop price prediction completed!")

            st.metric(
                "Estimated Laptop Price",
                f"₹ {prediction:,.2f}"
            )

            st.caption(f"Prediction generated using {best_model_name}.")
