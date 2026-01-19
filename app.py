import gradio as gr
import pandas as pd
import pickle

# =====================
# Load trained model
# =====================
with open("Mobile_Price_Classification.pkl", "rb") as file:
    model = pickle.load(file)

# =====================
# Prediction function
# =====================
def predict_mobile_price(
    battery_power, bluetooth, clock_speed, dual_sim, front_camera,
    four_g, internal_memory, mobile_depth, mobile_weight, cores,
    primary_camera, px_height, px_width, ram,
    screen_height, screen_width, talk_time,
    three_g, touch_screen, wifi
):

    # Convert Yes/No to 1/0
    bluetooth = 1 if bluetooth == "Yes" else 0
    dual_sim = 1 if dual_sim == "Yes" else 0
    four_g = 1 if four_g == "Yes" else 0
    three_g = 1 if three_g == "Yes" else 0
    touch_screen = 1 if touch_screen == "Yes" else 0
    wifi = 1 if wifi == "Yes" else 0

    # Feature used in training
    total_resolution = px_height * px_width

    data = pd.DataFrame([[
        battery_power, bluetooth, clock_speed, dual_sim, front_camera,
        four_g, internal_memory, mobile_depth, mobile_weight, cores,
        primary_camera, ram, screen_height, screen_width, talk_time,
        three_g, touch_screen, wifi, total_resolution
    ]], columns=[
        "battery_power", "blue", "clock_speed", "dual_sim", "fc",
        "four_g", "int_memory", "m_dep", "mobile_wt", "n_cores",
        "pc", "ram", "sc_h", "sc_w", "talk_time",
        "three_g", "touch_screen", "wifi", "total_resolution"
    ])

    result = model.predict(data)[0]

    labels = {
        0: "Low Price",
        1: "Medium Price",
        2: "High Price",
        3: "Very High Price"
    }

    return labels[result]

# =====================
# Interface
# =====================
with gr.Blocks() as app:

    gr.Markdown("## Mobile Price Prediction System")
    gr.Markdown(
        "This application predicts the price category of a mobile phone "
        "based on its hardware specifications and connectivity features."
    )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Basic Specifications")

            battery_power = gr.Slider(500, 2000, step=10, label="Battery Power (mAh)")
            clock_speed = gr.Slider(0.5, 3.0, step=0.1, label="Clock Speed (GHz)")
            ram = gr.Slider(256, 4096, step=10, label="RAM (MB)")
            internal_memory = gr.Slider(2, 64, step=2, label="Internal Memory (GB)")
            cores = gr.Slider(1, 8, step=1, label="Number of Cores")
            mobile_weight = gr.Slider(80, 200, step=1, label="Mobile Weight (g)")
            mobile_depth = gr.Slider(0.1, 1.0, step=0.1, label="Mobile Depth (cm)")

        with gr.Column():
            gr.Markdown("### Camera and Display")

            front_camera = gr.Slider(0, 20, step=1, label="Front Camera (MP)")
            primary_camera = gr.Slider(0, 20, step=1, label="Primary Camera (MP)")
            px_height = gr.Slider(0, 1990, step=10, label="Pixel Height")
            px_width = gr.Slider(0, 1990, step=10, label="Pixel Width")
            screen_height = gr.Slider(5, 20, step=1, label="Screen Height (cm)")
            screen_width = gr.Slider(0, 20, step=1, label="Screen Width (cm)")

    gr.Markdown("### Network and Features")

    with gr.Row():
        bluetooth = gr.Radio(["Yes", "No"], label="Bluetooth", value="No")
        dual_sim = gr.Radio(["Yes", "No"], label="Dual SIM", value="Yes")
        four_g = gr.Radio(["Yes", "No"], label="4G", value="Yes")
        three_g = gr.Radio(["Yes", "No"], label="3G", value="Yes")
        wifi = gr.Radio(["Yes", "No"], label="WiFi", value="Yes")
        touch_screen = gr.Radio(["Yes", "No"], label="Touch Screen", value="Yes")

    talk_time = gr.Slider(2, 20, step=1, label="Talk Time (hours)")

    gr.Markdown("---")

    predict_button = gr.Button("Predict Price")
    output = gr.Textbox(label="Predicted Price Category")

    predict_button.click(
        predict_mobile_price,
        inputs=[
            battery_power, bluetooth, clock_speed, dual_sim, front_camera,
            four_g, internal_memory, mobile_depth, mobile_weight, cores,
            primary_camera, px_height, px_width, ram,
            screen_height, screen_width, talk_time,
            three_g, touch_screen, wifi
        ],
        outputs=output
    )

app.launch(share=True)
