
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Smart Home Energy Predictor",
    page_icon="⚡",
    layout="wide"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #e0f7fa, #e8eaf6);
}

.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #102a43;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #486581;
    font-size: 18px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #ffffff, #dbeafe);
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #bfdbfe;
    box-shadow: 2px 3px 10px #b0bec5;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #06b6d4);
    color: white;
    border-radius: 10px;
    height: 45px;
    font-weight: bold;
    border: none;
}

div.stButton > button:hover {
    background: #1d4ed8;
    color: white;
}

h1, h2, h3 {
    color: #102a43;
}

</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown(
    '<p class="main-title">⚡ Smart Home Energy Predictor</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI Powered Electricity Consumption Prediction System</p>',
    unsafe_allow_html=True
)

st.image(
    "https://images.unsplash.com/photo-1558002038-1055907df827",
    caption="Smart Home Automation and Energy Management",
    use_container_width=True
)

st.divider()


# ---------------- LOAD DATASET ----------------

url = "https://raw.githubusercontent.com/sana2029/Energy-Consumption-in-Smart-Homes/main/smart_home_energy_consumption.csv"


@st.cache_data
def load_data():
    data = pd.read_csv(url)
    data = data.drop_duplicates()

    columns = [
        "Temperature",
        "Humidity",
        "Household_Size",
        "Appliances",
        "Hours_Used",
        "Electricity_Consumption"
    ]

    data = data[columns]

    data[columns] = data[columns].apply(
        pd.to_numeric, errors="coerce"
    )

    data = data.dropna(subset=columns)

    return data


try:
    df = load_data()

except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()


# ---------------- DATASET OVERVIEW ----------------

st.header("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", len(df))

col2.metric(
    "Average Consumption",
    f"{df['Electricity_Consumption'].mean():.2f}"
)

col3.metric(
    "Average Temperature",
    f"{df['Temperature'].mean():.2f} °C"
)

col4.metric(
    "Total Appliances (Average)",
    f"{df['Appliances'].mean():.1f}"
)


with st.expander("🔍 View Dataset"):
    st.dataframe(df, use_container_width=True)

with st.expander("📋 Dataset Information"):
    st.write("Dataset Description")
    st.write(df.describe())

    st.write("Missing Values")
    st.write(df.isnull().sum())

    st.write("Duplicate Records")
    st.write(df.duplicated().sum())


st.divider()


# ---------------- DATA VISUALIZATION ----------------

st.header("📈 Data Visualization")

tab1, tab2, tab3, tab4 = st.tabs([
    "Consumption Distribution",
    "Scatter Plot",
    "Feature Analysis",
    "Correlation Heatmap"
])


# Histogram

with tab1:

    fig = px.histogram(
        df,
        x="Electricity_Consumption",
        nbins=30,
        title="Electricity Consumption Distribution",
        color_discrete_sequence=["#2563eb"]
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title="Electricity Consumption",
        yaxis_title="Number of Homes"
    )

    st.plotly_chart(fig, use_container_width=True)


# Scatter Plot

with tab2:

    fig = px.scatter(
        df,
        x="Appliances",
        y="Electricity_Consumption",
        color="Household_Size",
        size="Hours_Used",
        title="Appliances vs Electricity Consumption",
        color_continuous_scale="Turbo"
    )

    st.plotly_chart(fig, use_container_width=True)


# Feature Analysis

with tab3:

    selected_feature = st.selectbox(
        "Select Feature",
        [
            "Temperature",
            "Humidity",
            "Household_Size",
            "Appliances",
            "Hours_Used"
        ]
    )

    fig = px.scatter(
        df,
        x=selected_feature,
        y="Electricity_Consumption",
        color="Electricity_Consumption",
        title=f"{selected_feature} vs Electricity Consumption",
        color_continuous_scale="Viridis"
    )

    st.plotly_chart(fig, use_container_width=True)


# Correlation Heatmap

with tab4:

    corr = df.corr()

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    ax.set_title("Feature Correlation Heatmap")

    st.pyplot(fig)


st.divider()


# ---------------- MODEL TRAINING ----------------

st.header("🧠 Neural Network Model Training")

x = df[
    [
        "Temperature",
        "Humidity",
        "Household_Size",
        "Appliances",
        "Hours_Used"
    ]
]

y = df["Electricity_Consumption"]


# Split Dataset

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)


# Feature Scaling

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)

x_test_scaled = scaler.transform(x_test)


# Neural Network Model

model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    max_iter=1000,
    random_state=42
)


# Train Model

with st.spinner("Training Neural Network Model..."):

    model.fit(x_train_scaled, y_train)

    y_pred = model.predict(x_test_scaled)


# Model Evaluation

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


st.success("Neural Network Model Trained Successfully!")


col1, col2, col3 = st.columns(3)

col1.metric("MSE", f"{mse:.3f}")

col2.metric("RMSE", f"{rmse:.3f}")

col3.metric("R² Score", f"{r2:.3f}")


st.divider()


# ---------------- ACTUAL VS PREDICTED GRAPH ----------------

st.header("📉 Actual vs Predicted Consumption")

result_df = pd.DataFrame({
    "Actual Consumption": y_test.values,
    "Predicted Consumption": y_pred
})

fig = px.scatter(
    result_df,
    x="Actual Consumption",
    y="Predicted Consumption",
    title="Actual vs Predicted Electricity Consumption",
    color="Predicted Consumption",
    color_continuous_scale="Viridis"
)

fig.add_trace(
    go.Scatter(
        x=[
            result_df["Actual Consumption"].min(),
            result_df["Actual Consumption"].max()
        ],
        y=[
            result_df["Actual Consumption"].min(),
            result_df["Actual Consumption"].max()
        ],
        mode="lines",
        name="Perfect Prediction",
        line=dict(color="red", dash="dash")
    )
)

st.plotly_chart(fig, use_container_width=True)


st.divider()


# ---------------- USER INPUT PREDICTION ----------------

st.header("🏠 Electricity Consumption Prediction")

st.write(
    "Enter your household details below to predict electricity consumption."
)

col1, col2 = st.columns(2)

with col1:

    Temperature = st.number_input(
        "🌡️ Enter Temperature (°C)",
        min_value=0.0,
        max_value=60.0,
        value=25.0,
        step=0.5
    )

    Humidity = st.number_input(
        "💧 Enter Humidity",
        min_value=0.0,
        max_value=100.0,
        value=50.0
    )

    Household_Size = st.number_input(
        "👨‍👩‍👧 Household Size",
        min_value=1,
        max_value=20,
        value=4
    )


with col2:

    Appliances = st.number_input(
        "🔌 Number of Appliances",
        min_value=1,
        max_value=100,
        value=5
    )

    Hours_Used = st.number_input(
        "⏱️ Hours Used",
        min_value=0.0,
        max_value=24.0,
        value=8.0,
        step=0.5
    )


# Create User DataFrame

user_data = pd.DataFrame([{
    "Temperature": Temperature,
    "Humidity": Humidity,
    "Household_Size": Household_Size,
    "Appliances": Appliances,
    "Hours_Used": Hours_Used
}])


# Prediction Button

if st.button("⚡ Predict Electricity Consumption"):

    user_data_scaled = scaler.transform(user_data)

    prediction = model.predict(user_data_scaled)

    st.subheader("🎯 Prediction Result")

    st.metric(
        "Predicted Electricity Consumption",
        f"{prediction[0]:.2f}"
    )

    st.success("Prediction Completed Successfully!")

    st.write("Your Input Details")

    st.dataframe(user_data, use_container_width=True)


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#334155;">
        <h4>⚡ Smart Home Energy Prediction System</h4>
        <p>Developed using Python, Streamlit and Neural Networks</p>
        <p>Machine Learning Project | MLPRegressor</p>
    </div>
    """,
    unsafe_allow_html=True
  )
 
