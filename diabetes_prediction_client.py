import pickle
import streamlit as st
import pandas as pd

# Load the complete trained pipeline saved during model training.
# The pickle file must be in the same directory as this file.
with open("diabetes_prediction_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

# Configure the Streamlit page.
st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="centered"
)

# Set up the Input menu
def display():
    """Display the user interface and perform risk prediction."""

    st.title("DIABETES RISK PREDICTION")

    st.image("Assets\\cover-pic.avif")

    st.write(
        "Enter the patient's medical, demographic and lifestyle "
        "details below to predict the diabetes risk category."
    )

    st.info(
        "This application provides a machine-learning-based risk "
        "prediction and is not a substitute for professional medical diagnosis."
    )

    # Use a form so the model runs only after the user submits
    # all required patient information.
    with st.form("diabetes_prediction_form"):
        st.subheader("Patient Information")

        # Numerical and categorical inputs.
        age = st.slider("Age", min_value=1, max_value=100, value=30)
        gender = st.radio("Gender", ("Female", "Male"), horizontal=True)
        bmi = st.number_input(
            "BMI", min_value=0.0, max_value=100.0,
            value=25.0, step=0.1, format="%.1f"
        )
        blood_pressure = st.number_input(
            "Blood Pressure (Systolic)",
            min_value=0.0, max_value=300.0, value=120.0, step=1.0
        )
        fasting_glucose = st.number_input(
            "Fasting Glucose Level",
            min_value=0.0, value=100.0, step=1.0
        )
        insulin_level = st.number_input(
            "Insulin Level", min_value=0.0, value=100.0, step=1.0
        )
        hba1c_level = st.number_input(
            "HbA1c Level", min_value=0.0, max_value=30.0,
            value=5.5, step=0.1, format="%.1f"
        )
        cholesterol_level = st.number_input(
            "Cholesterol Level", min_value=0.0, value=180.0, step=1.0
        )
        triglycerides_level = st.number_input(
            "Triglycerides Level", min_value=0.0, value=150.0, step=1.0
        )

        physical_activity = st.selectbox(
            "Physical Activity Level", ("Low", "Moderate", "High")
        )

        daily_calorie = st.number_input(
            "Average Daily Calorie Intake (Kcal)",
            min_value=0.0, value=2000.0, step=50.0
        )
        sugar_intake = st.number_input(
            "Average Daily Sugar Intake (grams)",
            min_value=0.0, value=30.0, step=1.0
        )
        sleep_hours = st.slider(
            "Average Daily Sleep Hours",
            min_value=0.0, max_value=24.0, value=7.0, step=0.5
        )
        stress_level = st.slider(
            "Stress Level (0 = Low, 10 = High)",
            min_value=0, max_value=10, value=5
        )

        family_history = st.toggle(
            "Family Diabetes History (On = Yes, Off = No)"
        )
        family_history_value = "Yes" if family_history else "No"

        waist_circumference = st.number_input(
            "Waist Circumference (cm)",
            min_value=0.0, value=80.0, step=0.5
        )

        predict_button = st.form_submit_button("Predict Diabetes Risk")

    # Continue only after the user presses the prediction button.
    if predict_button:
        input_data = pd.DataFrame({
            "age": [age],
            "gender": [gender],
            "bmi": [bmi],
            "blood_pressure": [blood_pressure],
            "fasting_glucose_level": [fasting_glucose],
            "insulin_level": [insulin_level],
            "HbA1c_level": [hba1c_level],
            "cholesterol_level": [cholesterol_level],
            "triglycerides_level": [triglycerides_level],
            "physical_activity_level": [physical_activity],
            "daily_calorie_intake": [daily_calorie],
            "sugar_intake_grams_per_day": [sugar_intake],
            "sleep_hours": [sleep_hours],
            "stress_level": [stress_level],
            "family_history_diabetes": [family_history_value],
            "waist_circumference_cm": [waist_circumference]
        })

        try:
            # The saved pipeline performs the same encoding,
            # scaling and Logistic Regression prediction used
            # during model training.
            prediction = model.predict(input_data)
            predicted_class = int(prediction[0])

            # The target encoder used during training represents:
            # 0 = Low Risk, 1 = Prediabetes, 2 = High Risk.
            prediction_mapping = {
                0: "Low Risk",
                1: "Prediabetes",
                2: "High Risk"
            }
            predicted_category = prediction_mapping.get(
                predicted_class, "Unknown"
            )

            # Display the result according to the predicted class.
            st.divider()
            st.subheader("Prediction Result")

            if predicted_category == "Low Risk":
                st.success(
                    f"Predicted Diabetes Risk: {predicted_category}"
                )
            elif predicted_category == "Prediabetes":
                st.warning(
                    f"Predicted Diabetes Risk: {predicted_category}"
                )
            elif predicted_category == "High Risk":
                st.error(
                    f"Predicted Diabetes Risk: {predicted_category}"
                )
            else:
                st.info(
                    f"Predicted Diabetes Risk: {predicted_category}"
                )

            # Show the exact values submitted by the user.
            with st.expander("View Submitted Patient Data"):
                st.dataframe(input_data, width='stretch')

        except Exception as error:
            # Display a readable error if the input format does
            # not match the trained model or the model file is invalid.
            st.error(
                "Prediction could not be completed. "
                "Please verify the input values and model file."
            )
            st.exception(error)


# Run the Streamlit interface.
if __name__ == "__main__":
    display()
