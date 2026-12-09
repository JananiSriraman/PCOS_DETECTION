
import os
import gradio as gr
import pandas as pd
import joblib
import spaces
# ==========================================
# LOAD MODEL AND PREPROCESSING FILES
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def locate_file(filename):
    """Search for a file inside the Space repository."""
    for root, dirs, files in os.walk(BASE_DIR):
        if filename in files:
            return os.path.join(root, filename)
    return None


model = None
label_encoders = None
feature_order = None

try:
    model_path = locate_file("xgb_pcod_model.pkl")
    encoder_path = locate_file("label_encoders.pkl")
    feature_path = locate_file("feature_order.pkl")

    print("Application directory:", BASE_DIR)
    print("Model path:", model_path)
    print("Encoder path:", encoder_path)
    print("Feature order path:", feature_path)

    if not all([model_path, encoder_path, feature_path]):
        raise FileNotFoundError(
            "Could not locate all three model files."
        )

    model = joblib.load(model_path)
    label_encoders = joblib.load(encoder_path)
    feature_order = joblib.load(feature_path)

    print("Model and preprocessing files loaded successfully.")
@spaces.GPU
def gpu_warmup():
    return None

gpu_warmup()

except Exception as e:
    print("MODEL LOADING ERROR:", repr(e))


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_pcod(
    age, weight, height, cycle_length,
    irregular_periods, facial_hair, acne, hair_loss,
    mood_swings, stress_levels, physical_activity,
    sugar_cravings, sleep_quality, family_history_pcod,
    married, children
):

    try:
        if model is None or label_encoders is None or feature_order is None:
            return "Model is unavailable. Please check the application logs."

        # Validate numerical inputs
        if any(value is None for value in [
            age, weight, height, cycle_length, children
        ]):
            return "Please complete all numerical fields."

        if age <= 0 or weight <= 0 or height <= 0:
            return "Please enter valid age, weight and height."

        if cycle_length <= 0 or children < 0:
            return "Please enter valid cycle length and number of children."

        # Calculate BMI
        bmi = round(weight / ((height / 100) ** 2), 1)

        # Prepare input data
        input_data = pd.DataFrame([{
            "age": age,
            "weight": weight,
            "height": height,
            "cycle_length": cycle_length,
            "irregular_periods": irregular_periods,
            "facial_hair": facial_hair,
            "acne": acne,
            "hair_loss": hair_loss,
            "mood_swings": mood_swings,
            "stress_levels": stress_levels,
            "physical_activity": physical_activity,
            "sugar_cravings": sugar_cravings,
            "sleep_quality": sleep_quality,
            "family_history_pcod": family_history_pcod,
            "married": married,
            "children": children,
            "bmi": bmi
        }])

        # Apply saved label encoders
        for column, encoder in label_encoders.items():
            if column in input_data.columns:
                input_data[column] = encoder.transform(
                    input_data[column].astype(str)
                )

        # Match training feature order
        missing_columns = [
            col for col in feature_order
            if col not in input_data.columns
        ]

        if missing_columns:
            return f"Missing required model features: {missing_columns}"

        input_data = input_data[feature_order]

        # Predict probability
        probabilities = model.predict_proba(input_data)[0]

        probability = float(probabilities[1])

        prediction = (
            "⚠️ High Risk of PCOD/PCOS"
            if probability > 0.5
            else "✅ Low Risk of PCOD/PCOS"
        )

        return (
            f"{prediction}\n"
            f"Predicted Probability: {probability:.2%}\n\n"
            "This is an ML-based screening result, not a medical diagnosis."
        )

    except Exception as e:
        print("PREDICTION ERROR:", repr(e))
        return f"Prediction error: {str(e)}"


# ==========================================
# CUSTOM CSS
# ==========================================

custom_css = """
body {
    background-color: #000000 !important;
}

.gradio-container {
    background-color: #000000 !important;
    color: #FFA500 !important;
}

label, .block-title, .block-label {
    color: #FFA500 !important;
}

button {
    background-color: #FFA500 !important;
    color: #000000 !important;
    font-weight: bold;
}

textarea, input, select {
    background-color: #1a1a1a !important;
    color: #FFA500 !important;
    border: 1px solid #FFA500 !important;
}
"""


# ==========================================
# GRADIO INTERFACE
# ==========================================

with gr.Blocks(css=custom_css) as demo:

    gr.Markdown(
        """
        <h1 style="color:#FFA500">
        🌸 FemDetect - PCOD/PCOS Prediction
        </h1>
        """
    )

    gr.Markdown(
        """
        <p style="color:#FFA500">
        Predict PCOD/PCOS risk using questionnaire data.
        </p>
        """
    )

    with gr.Row():

        with gr.Column():

            age = gr.Number(label="Age", value=25)
            weight = gr.Number(label="Weight (kg)", value=60)
            height = gr.Number(label="Height (cm)", value=160)
            cycle_length = gr.Number(
                label="Cycle Length (days)", value=28
            )

            irregular_periods = gr.Radio(
                ["Yes", "No"], label="Irregular Periods", value="No"
            )

            facial_hair = gr.Radio(
                ["Yes", "No"], label="Facial Hair", value="No"
            )

            acne = gr.Radio(
                ["Yes", "No"], label="Acne", value="No"
            )

            hair_loss = gr.Radio(
                ["Yes", "No"], label="Hair Loss", value="No"
            )

            mood_swings = gr.Radio(
                ["Yes", "No"], label="Mood Swings", value="No"
            )

            stress_levels = gr.Radio(
                ["Low", "Medium", "High"],
                label="Stress Levels",
                value="Medium"
            )

            physical_activity = gr.Radio(
                ["Low", "Moderate", "High"],
                label="Physical Activity",
                value="Moderate"
            )

            sugar_cravings = gr.Radio(
                ["Yes", "No"], label="Sugar Cravings", value="No"
            )

            sleep_quality = gr.Radio(
                ["Good", "Moderate", "Poor"],
                label="Sleep Quality",
                value="Good"
            )

            family_history_pcod = gr.Radio(
                ["Yes", "No"],
                label="Family History of PCOD",
                value="No"
            )

            married = gr.Radio(
                ["Yes", "No"], label="Married", value="No"
            )

            children = gr.Number(
                label="Children", value=0
            )

        with gr.Column():

            output = gr.Textbox(
                label="Prediction Result",
                lines=5
            )

    submit_btn = gr.Button("Predict PCOD/PCOS Risk")

    submit_btn.click(
        fn=predict_pcod,
        inputs=[
            age, weight, height, cycle_length,
            irregular_periods, facial_hair, acne,
            hair_loss, mood_swings, stress_levels,
            physical_activity, sugar_cravings,
            sleep_quality, family_history_pcod,
            married, children
        ],
        outputs=output
    )


# ==========================================
# LAUNCH APPLICATION
# ==========================================

if __name__ == "__main__":
    demo.launch()
