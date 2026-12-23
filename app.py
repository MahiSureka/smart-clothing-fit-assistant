
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Smart Clothing Fit Assistant",
    page_icon="👗",
    layout="centered"
)

# Load saved files
@st.cache_resource
def load_files():
    model = joblib.load("clothing_fit_model.pkl")
    catalogue = joblib.load("clothing_catalogue.pkl")
    return model, catalogue

model, catalogue = load_files()

# Title
st.title("👗 Smart Clothing Fit Assistant")
st.write("Find the clothing size most likely to fit you.")

st.divider()

# 1. Garment selection
st.subheader("1. Select your garment")

item_ids = list(catalogue.keys())

selected_item = st.selectbox(
    "Choose a garment",
    item_ids,
    format_func=lambda x: (
        f"Item {x} — {catalogue[x]['category']}"
    )
)

garment = catalogue[selected_item]

st.write("**Category:**", garment["category"])
st.write("**Available sizes:**", garment["sizes"])

st.divider()

# 2. User measurements
st.subheader("2. Enter your details")

weight = st.number_input(
    "Weight (lbs)",
    min_value=50.0,
    max_value=300.0,
    value=137.0
)

height = st.number_input(
    "Height (inches)",
    min_value=54.0,
    max_value=78.0,
    value=68.0
)

age = st.number_input(
    "Age",
    min_value=13,
    max_value=100,
    value=25
)

bust_size = st.selectbox(
    "Bust size",
    [
        "30a", "30b", "32a", "32b", "32c",
        "34a", "34b", "34c", "34d",
        "36a", "36b", "36c", "36d",
        "38a", "38b", "38c", "Unknown"
    ]
)

body_type = st.selectbox(
    "Body type",
    [
        "hourglass", "athletic", "pear", "petite",
        "full bust", "straight & narrow", "Unknown"
    ]
)

st.divider()

# 3. Automatic size recommendation
st.subheader("3. Find your best-fitting size")

if st.button("Recommend my size", type="primary"):

    fit_index = list(model.classes_).index("fit")

    size_results = []

    for available_size in garment["sizes"]:

        candidate = pd.DataFrame([{
            "weight": weight,
            "height": height,
            "age": age,
            "bust size": bust_size,
            "body type": body_type,
            "category": garment["category"],
            "rented for": garment["rented for"],
            "size": available_size,
            "item_id": str(selected_item)
        }])

        prediction = str(
            model.predict(candidate).ravel()[0]
        ).lower()

        scores = model.predict_proba(candidate)[0]

        fit_probability = scores[fit_index] * 100

        size_results.append({
            "Size": available_size,
            "Predicted category": prediction.upper(),
            "Fit probability (%)": round(fit_probability, 2)
        })

    # Compare available sizes
    results = pd.DataFrame(size_results)

    results = results.sort_values(
        by="Fit probability (%)",
        ascending=False
    ).reset_index(drop=True)

    # Best size
    best_size = results.iloc[0]

    st.divider()
    st.subheader("Your size recommendation")

    st.success(
        f"Recommended size: {best_size['Size']}"
    )

    st.write(
        f"**Estimated fit probability:** "
        f"{best_size['Fit probability (%)']}%"
    )

    st.write(
        f"**Predicted category:** "
        f"{best_size['Predicted category']}"
    )

    st.caption(
        "This is the size with the highest estimated probability "
        "of fitting among the available sizes."
    )

    # Comparison table
    st.subheader("Comparison of available sizes")

    st.dataframe(
        results,
        hide_index=True,
        use_container_width=True
    )

    # Probability chart
    st.subheader("Fit probability by size")

    chart_data = results.set_index("Size")[
        "Fit probability (%)"
    ]

    st.bar_chart(chart_data)

    st.caption(
        "Probabilities are model estimates, not guarantees "
        "of real-world clothing fit."
    )
