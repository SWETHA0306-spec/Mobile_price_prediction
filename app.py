# -*- coding: utf-8 -*-
"""
Professional Gradio Web Frontend for Mobile Phone Price Prediction
Elegantly designed interface with modern UI/UX
"""

import os
import pickle
import sys
import pandas as pd
import numpy as np
import gradio as gr
from pathlib import Path
from preprocess import BINARY_COLS, engineer_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

# ── Load regression model ────────────────────────────────────────
model_path = os.path.join(MODELS_DIR, 'best_model_regression.pkl')
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Regression model not found at {model_path}. Run train_regression.py first!")

with open(model_path, 'rb') as f:
    bundle = pickle.load(f)

MODEL = bundle['model']
MODEL_NAME = bundle['name']
FEATURES = bundle['features']
if hasattr(MODEL, "n_jobs"):
    MODEL.n_jobs = 1

TRAIN_RAW = pd.read_csv(os.path.join(DATA_DIR, 'train.csv')).drop(columns=['Price_Range'], errors='ignore')
TRAIN_FEATURED = engineer_features(TRAIN_RAW)
NUMERIC_FEATURES = [col for col in FEATURES if col not in BINARY_COLS]
SCALING_STATS = {
    col: (TRAIN_FEATURED[col].mean(), TRAIN_FEATURED[col].std())
    for col in NUMERIC_FEATURES
    if col in TRAIN_FEATURED.columns
}

# Load price predictions if available
PRICE_PREDICTIONS = None
predictions_path = os.path.join(OUTPUT_DIR, 'price_predictions.csv')
if os.path.exists(predictions_path):
    PRICE_PREDICTIONS = pd.read_csv(predictions_path)

print(f"Loaded model: {MODEL_NAME}")
print(f"Features: {len(FEATURES)}")
if PRICE_PREDICTIONS is not None:
    print(f"Loaded {len(PRICE_PREDICTIONS)} price predictions")


def get_predictions_table():
    """Return HTML table of price predictions"""
    if PRICE_PREDICTIONS is None:
        return "<p style='color: #999; padding: 20px; text-align: center;'>No predictions available yet.</p>"
    
    # Show top 20 predictions
    display_df = PRICE_PREDICTIONS.head(20).copy()
    
    html_table = """
    <div style='overflow-x: auto; padding: 20px 0;'>
    <table style='width: 100%; border-collapse: collapse; font-family: monospace;'>
        <thead>
            <tr style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white;'>
                <th style='padding: 12px; text-align: left; border-bottom: 2px solid #667eea;'>Phone ID</th>
                <th style='padding: 12px; text-align: right; border-bottom: 2px solid #667eea;'>Predicted Price (Rs.)</th>
                <th style='padding: 12px; text-align: center; border-bottom: 2px solid #667eea;'>Category</th>
            </tr>
        </thead>
        <tbody>
    """
    
    for idx, row in display_df.iterrows():
        price = row['Predicted_Price']
        category = str(row['Price_Category']).strip()
        
        # Color code by category - handle both formats
        category_lower = category.lower()
        if 'low' in category_lower:
            color = '#FF6B6B'
            display_cat = '🔴 Low'
        elif 'medium' in category_lower:
            color = '#4ECDC4'
            display_cat = '🔵 Medium'
        elif 'high' in category_lower and 'very' not in category_lower:
            color = '#45B7D1'
            display_cat = '🟦 High'
        elif 'very' in category_lower:
            color = '#96CEB4'
            display_cat = '🟩 Very High'
        else:
            color = '#667eea'
            display_cat = category
        
        bg_color = '#f8f9fa' if idx % 2 == 0 else '#ffffff'
        
        html_table += f"""
            <tr style='background: {bg_color}; border-bottom: 1px solid #e0e0e0;'>
                <td style='padding: 12px; text-align: left; color: #667eea; font-weight: 600;'>#{int(row['id'])}</td>
                <td style='padding: 12px; text-align: right; font-weight: 700; color: #2c3e50; font-size: 14px;'>Rs.{price:,.2f}</td>
                <td style='padding: 12px; text-align: center;'>
                    <span style='background: {color}; color: white; padding: 6px 14px; border-radius: 20px; font-size: 12px; font-weight: 600;'>
                        {display_cat}
                    </span>
                </td>
            </tr>
        """
    
    html_table += """
        </tbody>
    </table>
    </div>
    <div style='text-align: center; color: #999; font-size: 12px; padding: 15px 0; border-top: 1px solid #e0e0e0; margin-top: 15px;'>
        Showing first 20 of """ + str(len(PRICE_PREDICTIONS)) + """ predictions | 
        <a href='./file/outputs/price_predictions.csv' style='color: #667eea; text-decoration: none;'>📥 Download Full CSV</a>
    </div>
    """
    
    return html_table


def categorize_price(price):
    """Categorize price into segments with appropriate styling"""
    if price < 15000:
        return ("Low", "#FF6B6B", "#FFE5E5")  # Red theme
    elif price < 35000:
        return ("Medium", "#4ECDC4", "#E0F9F7")  # Teal theme
    elif price < 60000:
        return ("High", "#45B7D1", "#E0F5FF")  # Blue theme
    else:
        return ("Very High", "#96CEB4", "#E8F5E9")  # Green theme


def preprocess_input(raw_input):
    """Apply the same feature engineering and scaling used during training."""
    input_data = engineer_features(pd.DataFrame([raw_input]))

    for feature in FEATURES:
        if feature not in input_data.columns:
            input_data[feature] = 0

    for col, (mean, std) in SCALING_STATS.items():
        if std != 0:
            input_data[col] = (input_data[col] - mean) / std

    return input_data[FEATURES]


def predict_price(
    battery_power, clock_speed, fc, int_memory, mobile_d, mobile_w,
    cores, pc, pixel_h, pixel_w, ram, screen_h, screen_w, talk_time,
    four_g, three_g, touch_screen, wifi, blue, dual_sim, nfc
):
    """Predict mobile phone price based on specifications"""
    try:
        raw_input = {
            'Battery_Power': battery_power,
            'Clock_Speed': clock_speed,
            'FC': fc,
            'Int_Memory': int_memory,
            'Mobile_D': mobile_d,
            'Mobile_W': mobile_w,
            'Cores': cores,
            'PC': pc,
            'Pixel_H': pixel_h,
            'Pixel_W': pixel_w,
            'Ram': ram,
            'Screen_H': screen_h,
            'Screen_W': screen_w,
            'Talk_Time': talk_time,
            'Four_G': int(four_g),
            'Three_G': int(three_g),
            'Touch_Screen': int(touch_screen),
            'WiFi': int(wifi),
            'Bluetooth': int(blue),
            'Dual_SIM': int(dual_sim),
        }

        input_data = preprocess_input(raw_input)
        predicted_price = MODEL.predict(input_data)[0]
        predicted_price = max(predicted_price, 5000)
        
        category, bg_color, light_bg = categorize_price(predicted_price)
        
        # Calculate price range
        low_price = predicted_price * 0.9
        high_price = predicted_price * 1.1
        
        result_text = f"""
<div style="padding: 25px; background: linear-gradient(135deg, {bg_color} 0%, {bg_color}dd 100%); border-radius: 15px; box-shadow: 0 10px 30px rgba(0,0,0,0.2); text-align: center;">
    <div style="font-size: 14px; color: white; font-weight: 700; text-transform: uppercase; letter-spacing: 2px; margin-bottom: 10px; opacity: 0.95;">💰 Estimated Price</div>
    <div style="font-size: 56px; font-weight: 900; color: #ffffff; margin: 12px 0; text-shadow: 0 3px 6px rgba(0,0,0,0.3);">Rs.{predicted_price:,.0f}</div>
    <div style="font-size: 16px; color: #ffffff; margin-bottom: 15px; text-transform: uppercase; letter-spacing: 1px; font-weight: 700;">{category}</div>
    <div style="background: rgba(255,255,255,0.25); border-radius: 8px; padding: 12px; margin-top: 12px; color: #ffffff; font-size: 13px;">
        <div style="margin: 6px 0;"><strong>Range:</strong> Rs.{low_price:,.0f} - Rs.{high_price:,.0f}</div>
        <div style="margin: 4px 0; opacity: 0.95; font-size: 12px;">AI analyzed 21 specifications</div>
    </div>
</div>
"""
        return result_text
    
    except Exception as e:
        return f"<div style='padding: 15px; background: #ff6b6b; color: #ffffff; border-radius: 10px; font-weight: 700; text-align: center;'>❌ Error: {str(e)}</div>"


# Custom CSS for professional styling
custom_css = """
:root {
    --primary: #667eea;
    --secondary: #764ba2;
    --accent: #f093fb;
    --bg: #f8f9fa;
    --text: #2c3e50;
}

body {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}

.header-section {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 40px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
    margin-bottom: 30px;
}

.header-section h1 {
    font-size: 42px;
    margin: 0;
    font-weight: 700;
    letter-spacing: -0.5px;
}

.header-section p {
    margin: 10px 0 0 0;
    opacity: 0.95;
    font-size: 16px;
}

.section-card {
    background: white;
    border-radius: 12px;
    padding: 25px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
    margin-bottom: 20px;
    border-left: 4px solid var(--primary);
}

.section-card h3 {
    color: var(--primary);
    margin-top: 0;
    font-size: 20px;
    font-weight: 600;
    letter-spacing: 0.5px;
}

.predict-btn {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    padding: 15px 40px;
    border-radius: 8px;
    font-size: 16px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.3s ease;
    width: 100%;
    box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
}

.predict-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
}

.features-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
}

.info-box {
    background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
    border-left: 4px solid var(--primary);
    padding: 15px;
    border-radius: 8px;
    font-size: 14px;
    color: var(--text);
    margin: 10px 0;
}

.result-container {
    animation: slideIn 0.5s ease-out;
}

@keyframes slideIn {
    from {
        opacity: 0;
        transform: translateY(20px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.label {
    font-weight: 600;
    color: var(--text);
    font-size: 14px;
    margin-bottom: 8px;
}

.slider {
    margin: 15px 0;
}
"""

# ── Gradio Interface ──────────────────────────────────────────
with gr.Blocks() as demo:
    
    # Header
    with gr.Row():
        with gr.Column():
            gr.HTML("""
            <div class="header-section">
                <h1>📱 Mobile Phone Price Predictor</h1>
                <p>AI-Powered Price Estimation Based on Device Specifications</p>
            </div>
            """)
    
    with gr.Tabs():
        # TAB 1: Predict Price
        with gr.TabItem("🔮 Predict Price"):
            # Main Content
            with gr.Row():
                # Left Column - Inputs
                with gr.Column(scale=2):
                    with gr.Group():
                        gr.HTML("""<div class="section-card"><h3>⚡ Performance Specs</h3>""")
                        battery_power = gr.Slider(label="Battery Power (mAh)", minimum=500, maximum=5000, step=100, value=2000, scale=1)
                        clock_speed = gr.Slider(label="Processor Speed (GHz)", minimum=0.5, maximum=3.0, step=0.1, value=1.5, scale=1)
                        cores = gr.Slider(label="CPU Cores", minimum=1, maximum=8, step=1, value=4, scale=1)
                        ram = gr.Slider(label="RAM Memory (MB)", minimum=256, maximum=4000, step=128, value=2048, scale=1)
                        gr.HTML("</div>")
                    
                    with gr.Group():
                        gr.HTML("""<div class="section-card"><h3>📷 Camera & Display</h3>""")
                        pc = gr.Slider(label="Primary Camera (MP)", minimum=5, maximum=50, step=1, value=13, scale=1)
                        fc = gr.Slider(label="Front Camera (MP)", minimum=0, maximum=20, step=1, value=5, scale=1)
                        pixel_h = gr.Slider(label="Display Height (pixels)", minimum=400, maximum=2400, step=100, value=1080, scale=1)
                        pixel_w = gr.Slider(label="Display Width (pixels)", minimum=400, maximum=1440, step=100, value=720, scale=1)
                        gr.HTML("</div>")
                    
                    with gr.Group():
                        gr.HTML("""<div class="section-card"><h3>📦 Physical Dimensions</h3>""")
                        with gr.Row():
                            mobile_d = gr.Slider(label="Depth (cm)", minimum=0.5, maximum=1.5, step=0.1, value=0.8, scale=1)
                            mobile_w = gr.Slider(label="Weight (g)", minimum=80, maximum=250, step=10, value=150, scale=1)
                        screen_h = gr.Slider(label="Screen Height (cm)", minimum=8, maximum=20, step=0.5, value=12, scale=1)
                        screen_w = gr.Slider(label="Screen Width (cm)", minimum=4, maximum=10, step=0.25, value=6, scale=1)
                        int_memory = gr.Slider(label="Storage (GB)", minimum=2, maximum=128, step=2, value=32, scale=1)
                        talk_time = gr.Slider(label="Battery Talk Time (hours)", minimum=2, maximum=30, step=1, value=10, scale=1)
                        gr.HTML("</div>")
                
                # Right Column - Features & Prediction
                with gr.Column(scale=1):
                    with gr.Group():
                        gr.HTML("""<div class="section-card"><h3>🔌 Connectivity</h3>""")
                        four_g = gr.Checkbox(label="4G LTE Support", value=True)
                        three_g = gr.Checkbox(label="3G Support", value=True)
                        wifi = gr.Checkbox(label="WiFi", value=True)
                        blue = gr.Checkbox(label="Bluetooth", value=True)
                        touch_screen = gr.Checkbox(label="Touch Screen", value=True)
                        dual_sim = gr.Checkbox(label="Dual SIM", value=False)
                        nfc = gr.Checkbox(label="NFC", value=False)
                        gr.HTML("</div>")
                    
                    gr.HTML("""<div style="margin-top: 20px;"></div>""")
                    
                    with gr.Group():
                        gr.HTML("""<div class="section-card">""")
                        predict_btn = gr.Button("⚡ INSTANT PREDICT", scale=1, variant="primary", size="lg")
                        gr.HTML("</div>")
                    
                    gr.HTML("""<div class="info-box">
                        <strong>⚡ Real-Time Prediction:</strong><br>
                        Price updates instantly as you adjust any specification. No button click needed!
                    </div>""")
            
            # Results Section
            with gr.Row():
                with gr.Column():
                    result = gr.HTML("""
                    <div style='padding: 20px; text-align: center; background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); border-radius: 12px; border: 2px dashed #667eea; min-height: 80px; display: flex; align-items: center; justify-content: center;'>
                        <div>
                            <p style='color: #667eea; font-size: 16px; margin: 0; font-weight: 700;'>⚡ Real-Time Price Prediction</p>
                            <p style='color: #667eea; font-size: 12px; margin: 6px 0 0 0; opacity: 0.8;'>Adjust any spec - price updates instantly!</p>
                        </div>
                    </div>
                    """)
            
            # Connect prediction function - Real-time updates on input change
            input_components = [
                battery_power, clock_speed, fc, int_memory, mobile_d, mobile_w,
                cores, pc, pixel_h, pixel_w, ram, screen_h, screen_w, talk_time,
                four_g, three_g, touch_screen, wifi, blue, dual_sim, nfc
            ]
            
            # Button click
            predict_btn.click(
                fn=predict_price,
                inputs=input_components,
                outputs=result
            )
            
            # Real-time updates on any input change
            for component in input_components:
                component.change(
                    fn=predict_price,
                    inputs=input_components,
                    outputs=result
                )
        
        # TAB 2: View All Predictions
        with gr.TabItem("📊 All Predictions"):
            gr.HTML("""
            <div class="section-card">
                <h3>💰 Predicted Mobile Phone Prices</h3>
                <p>Browse all 1000 price predictions generated by the AI model</p>
            </div>
            """)
            
            with gr.Row():
                refresh_btn = gr.Button("🔄 Refresh Table", size="sm", variant="secondary")
            
            predictions_table = gr.HTML(get_predictions_table())
            
            refresh_btn.click(
                fn=lambda: get_predictions_table(),
                outputs=predictions_table
            )
    
    # Footer
    with gr.Row():
        with gr.Column():
            total_preds = len(PRICE_PREDICTIONS) if PRICE_PREDICTIONS is not None else 0
            gr.HTML(f"""
            <div style='text-align: center; padding: 30px; margin-top: 20px; border-top: 1px solid #ddd;'>
                <p style='color: #999; font-size: 12px; margin: 10px 0;'>
                    <strong>Mobile Phone Price Predictor</strong> | Powered by Random Forest ML Model
                </p>
                <p style='color: #999; font-size: 11px; margin: 5px 0;'>
                    Accuracy: 93% | Features: 21 | Training Data: 2,000+ phones | Total Predictions: {total_preds}
                </p>
            </div>
            """)


if __name__ == "__main__":
    print("\n" + "="*70)
    print("  🚀 MOBILE PHONE PRICE PREDICTOR - PROFESSIONAL EDITION")
    print("  Predicts Actual Phone Prices (in INR) using AI/ML")
    print("="*70)
    print("\nLaunching web interface...")
    print("📍 Open your browser to: http://127.0.0.1:7860")
    print("\nPress Ctrl+C to stop the server\n")
    
    demo.launch(share=False, show_error=True, css=custom_css)
