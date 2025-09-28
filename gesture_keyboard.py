import os
import cv2
import csv
from datetime import datetime
import joblib
import keyboard
import mediapipe as mp
import pandas as pd
import warnings
import time
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
from fpdf import FPDF
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from collections import deque
import statistics

# ======== SUPPRESS WARNINGS ========
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf.symbol_database")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.validation")

# ======== SETTINGS ========
DATASET_DIR = "asl_alphabet_train"
CSV_FILE = "gesture_data.csv"
MODEL_FILE = "gesture_model.pkl"
CONFUSION_PNG = "confusion_matrix.png"
CONFUSION_CSV = "confusion_matrix.csv"
REPORT_FILE = "gesture_recognition_report.pdf"
SMOOTHING_FRAMES = 5  # Higher = more stable, but slower to switch predictions

# ======== STAGE 1: Extract Landmarks ========
def extract_landmarks():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.7)

    header = ["label"] + [f"{axis}{i}" for i in range(21) for axis in ('x', 'y', 'z')]
    all_rows = []
    sample_count = 0

    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset directory not found: {DATASET_DIR}")
        return

    for gesture_name in os.listdir(DATASET_DIR):
        gesture_path = os.path.join(DATASET_DIR, gesture_name)
        if not os.path.isdir(gesture_path):
            continue

        print(f"[INFO] Processing gesture: {gesture_name}")
        for img_name in os.listdir(gesture_path):
            img_path = os.path.join(gesture_path, img_name)
            image = cv2.imread(img_path)
            if image is None:
                continue

            image = cv2.resize(image, (320, 320))
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                row = [gesture_name]
                for lm in hand_landmarks.landmark:
                    row.extend([lm.x, lm.y, lm.z])
                all_rows.append(row)
                sample_count += 1

    if all_rows:
        with open(CSV_FILE, mode='w', newline='') as f:
            csv.writer(f).writerow(header)
            csv.writer(f).writerows(all_rows)

    print(f"[INFO] Landmark extraction complete → {CSV_FILE} ({sample_count} samples)")

# ======== STAGE 2: Train Model + Save Report ========
def train_model():
    if not os.path.exists(CSV_FILE):
        raise FileNotFoundError("CSV file not found. Run extraction first.")

    df = pd.read_csv(CSV_FILE)
    if df.empty:
        raise ValueError("CSV file is empty! No training data available.")

    X = df.drop("label", axis=1)
    y = df["label"]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\n[INFO] Model evaluation:\n")
    print(classification_report(y_test, y_pred))

    # Save model
    joblib.dump((model, feature_names), MODEL_FILE)
    print(f"[INFO] Model saved → {MODEL_FILE}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    cm_df = pd.DataFrame(cm, index=model.classes_, columns=model.classes_)
    cm_df.to_csv(CONFUSION_CSV)

    plt.figure(figsize=(12, 8))
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues')
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.savefig(CONFUSION_PNG)
    plt.close()

    # Generate APA-style report
    # generate_report(accuracy, precision, recall, f1, model.classes_)

'''# ======== APA-Style Report Generator ========
def generate_report(accuracy, precision, recall, f1, classes):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.add_page()
    pdf.set_font("Helvetica", 'B', 20)
    pdf.cell(0, 10, "Gesture Recognition Keyboard Report", ln=True, align='C')
    pdf.ln(20)
    pdf.set_font("Helvetica", '', 14)
    pdf.multi_cell(0, 10, "This report presents the results of training and evaluation "
                          "for the gesture recognition keyboard system using MediaPipe "
                          "and a Random Forest Classifier.")
    pdf.ln(10)

    pdf.set_font("Helvetica", 'B', 16)
    pdf.cell(0, 10, "Performance Metrics", ln=True)
    pdf.set_font("Helvetica", '', 12)
    pdf.multi_cell(0, 10, f"Accuracy: {accuracy:.4f}\n"
                          f"Precision: {precision:.4f}\n"
                          f"Recall: {recall:.4f}\n"
                          f"F1 Score: {f1:.4f}")
    pdf.ln(5)

    pdf.set_font("Helvetica", 'B', 16)
    pdf.cell(0, 10, "Confusion Matrix", ln=True)
    pdf.image(CONFUSION_PNG, w=170)
    pdf.ln(5)

    pdf.set_font("Helvetica", 'B', 16)
    pdf.cell(0, 10, "References", ln=True)
    pdf.set_font("Helvetica", '', 12)
    pdf.multi_cell(0, 10,
                   "Lugaresi, C., et al. (2019). MediaPipe: A Framework for Building Perception Pipelines. Google AI Blog.\n"
                   "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.\n"
                   "OpenCV. (n.d.). OpenCV library. https://opencv.org/\n"
                   "Python Software Foundation. (n.d.). Python Language Reference. https://www.python.org/")

    pdf.output(REPORT_FILE)
    print(f"[INFO] APA-style report saved → {REPORT_FILE}")
'''


# ======== STAGE 3: Live Prediction with Smoothing ========
def run_live_prediction_terminal():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError("Model file not found. Train the model first.")

    model, feature_names = joblib.load(MODEL_FILE)
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                           min_detection_confidence=0.7, min_tracking_confidence=0.7)

    gesture_map = {"SPACE": "space", "DEL": "backspace", "ENTER": "enter"}
    prediction_history = deque(maxlen=SMOOTHING_FRAMES)

     # ===== New lists to store history =====
    raw_predictions = []
    smoothed_predictions = []
    time_steps = []
    frame_idx = 0

    cap = cv2.VideoCapture(0)
    print("[INFO] Live gesture recognition started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                row = [coord for lm in hand_landmarks.landmark for coord in (lm.x, lm.y, lm.z)]
                prediction = model.predict([row])[0]

                # Store raw
                frame_idx += 1
                raw_predictions.append(prediction)
                time_steps.append(frame_idx)

                # Update smoothing
                prediction_history.append(prediction)
                smoothed_prediction = max(set(prediction_history), key=prediction_history.count)
                smoothed_predictions.append(smoothed_prediction)

                # Show on frame
                cv2.putText(frame, f"{smoothed_prediction}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # Keyboard action
                if smoothed_prediction in gesture_map:
                    keyboard.press_and_release(gesture_map[smoothed_prediction])
                elif len(smoothed_prediction) == 1:
                    keyboard.write(smoothed_prediction.lower())

        cv2.imshow("Gesture Keyboard", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # ===== After quitting → Show stability graphs =====
    def count_switches(pred_list):
        return sum(1 for i in range(1, len(pred_list)) if pred_list[i] != pred_list[i-1])

    # Line chart: Raw vs Smoothed
    plt.figure(figsize=(12,6))
    plt.plot(time_steps, raw_predictions, label="Raw Predictions", alpha=0.6, linestyle="--")
    plt.plot(time_steps, smoothed_predictions, label=f"Smoothed (window={SMOOTHING_FRAMES})", linewidth=2)
    plt.xlabel("Frame")
    plt.ylabel("Predicted Gesture")
    plt.title("Prediction Stability Over Time")
    plt.legend()
    plt.show()

    # Bar chart: Switch counts
    switch_counts = {
        "Raw": count_switches(raw_predictions),
        f"Smoothed (win={SMOOTHING_FRAMES})": count_switches(smoothed_predictions)
    }
    plt.figure(figsize=(6,5))
    plt.bar(switch_counts.keys(), switch_counts.values(), color=["red","green"])
    plt.title("Prediction Stability (Lower = More Stable)")
    plt.ylabel("Number of Switches")
    plt.show()

# ======== GUI Mode ========
def run_live_prediction_gui(preview_label):
    if not os.path.exists(MODEL_FILE):
        messagebox.showerror("Error", "Model file not found. Train the model first.")
        return

    model, feature_names = joblib.load(MODEL_FILE)
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                           min_detection_confidence=0.7, min_tracking_confidence=0.7)

    gesture_map = {"SPACE": "space", "DEL": "backspace", "NOTHING": "nothing"}
    prediction_history = []

    cap = cv2.VideoCapture(0)

    def update_frame():
        ret, frame = cap.read()
        if not ret:
            return

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                row = [coord for lm in hand_landmarks.landmark for coord in (lm.x, lm.y, lm.z)]
                prediction = model.predict([row])[0]

                prediction_history.append(prediction)
                if len(prediction_history) > SMOOTHING_FRAMES:
                    prediction_history.pop(0)

                smoothed_prediction = max(set(prediction_history), key=prediction_history.count)

                cv2.putText(frame, f"{smoothed_prediction}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                if smoothed_prediction in gesture_map:
                    keyboard.press_and_release(gesture_map[smoothed_prediction])
                elif len(smoothed_prediction) == 1:
                    keyboard.write(smoothed_prediction.lower())

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=img)
        preview_label.imgtk = imgtk
        preview_label.configure(image=imgtk)
        preview_label.after(10, update_frame)

    update_frame()

def start_gui_mode():
    root = tk.Tk()
    root.title("Gesture Recognition Keyboard")
    root.geometry("900x700")

    preview_label = tk.Label(root)
    preview_label.pack()

    ttk.Button(root, text="Extract Landmarks", command=extract_landmarks).pack(pady=5)
    ttk.Button(root, text="Train Model", command=train_model).pack(pady=5)
    ttk.Button(root, text="Start Live Test", command=lambda: run_live_prediction_gui(preview_label)).pack(pady=5)
    ttk.Button(root, text="Exit", command=root.destroy).pack(pady=5)

    root.mainloop()

# ======== Terminal Menu ========
def start_terminal_mode():
    while True:
        print("\n===== Gesture Recognition Keyboard =====")
        print("1. Extract + Train + Live test")
        print("2. Live test only")
        print("3. Retrain model")
        print("4. Exit")
        choice = input("Select an option: ").strip()

        if choice == "1":
            extract_landmarks()
            train_model()
            run_live_prediction_terminal()
        elif choice == "2":
            run_live_prediction_terminal()
        elif choice == "3":
            train_model()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Try again.")

# ======== MAIN ========
if __name__ == "__main__":
    print("===== Gesture Recognition Keyboard =====")
    print("1. Terminal Menu Mode")
    print("2. GUI Mode")
    mode_choice = input("Select an option: ").strip()

    if mode_choice == "1":
        start_terminal_mode()
    elif mode_choice == "2":
        start_gui_mode()
    else:
        print("Invalid choice. Exiting...")


# pip install opencv-python mediapipe scikit-learn joblib pandas seaborn matplotlib fpdf pillow keyboard
