from __future__ import division, print_function
import sys
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from keras.models import load_model
from tensorflow.keras.optimizers import Adam

app = Flask(__name__)

# Function to load the model with a custom optimizer
def load_model_safely():
    try:
        custom_objects = {"Adam": Adam}
        model = load_model('facialemotionmodel.h5', custom_objects=custom_objects)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None
    return model

@app.route("/")
def home():
    return render_template("index1.html")

@app.route('/camera', methods=['GET', 'POST'])
def camera():
    model = load_model_safely()
    if model is None:
        return "Error: Unable to load the model. Please check the server logs.", 500

    i = 0
    GR_dict = {0: (0, 255, 0), 1: (0, 0, 255)}
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    output = []
    cap = cv2.VideoCapture(0)

    while i <= 30:
        ret, img = cap.read()
        faces = face_cascade.detectMultiScale(img, 1.05, 5)

        for x, y, w, h in faces:
            face_img = img[y:y+h, x:x+w]
            try:
                gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
                resized = cv2.resize(gray, (48, 48))
                reshaped = resized.reshape(1, 48, 48, 1) / 255.0
            except:
                resized = cv2.resize(face_img, (48, 48))
                reshaped = resized.reshape(1, 48, 48, 3) / 255.0

            predictions = model.predict(reshaped)
            max_index = np.argmax(predictions[0])
            emotions = ('angry', 'disgust', 'fear', 'happy', 'sad', 'neutral', 'surprise')
            predicted_emotion = emotions[max_index]
            output.append(predicted_emotion)

            cv2.rectangle(img, (x, y), (x+w, y+h), GR_dict[1], 2)
            cv2.rectangle(img, (x, y-40), (x+w, y), GR_dict[1], -1)
            cv2.putText(img, predicted_emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        i += 1
        cv2.imshow('LIVE', img)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    # Use the last detected emotion as the final output
    final_output1 = output[-1] if output else "No emotions detected."
    return render_template("manual_input.html", camera_emotion=final_output1)

@app.route('/process_input', methods=['POST'])
def process_input():
    camera_emotion = request.form.get("camera_emotion")
    manual_emotion = request.form.get("manual_emotion")

    emotions = ('angry', 'disgust', 'fear', 'happy', 'sad', 'neutral', 'surprise')

    if manual_emotion in emotions:
        combined_emotion = manual_emotion if camera_emotion == "No emotions detected." else manual_emotion
    else:
        combined_emotion = camera_emotion

    if manual_emotion in emotions and camera_emotion in emotions:
        # Combine emotions with weights
        manual_index = emotions.index(manual_emotion)
        camera_index = emotions.index(camera_emotion)
        combined_index = int((manual_index * 0.6) + (camera_index * 0.4))
        combined_emotion = emotions[combined_index]

    return render_template("buttons.html", final_output=combined_emotion)

@app.route('/templates/buttons', methods=['GET', 'POST'])
def buttons():
    return render_template("buttons.html")
    
@app.route('/movies/surprise', methods=['GET', 'POST'])
def moviesSurprise():
    return render_template("moviesSurprise.html")

@app.route('/movies/angry', methods=['GET', 'POST'])
def moviesAngry():
    return render_template("moviesAngry.html")

@app.route('/movies/sad', methods=['GET', 'POST'])
def moviesSad():
    return render_template("moviesSad.html")

@app.route('/movies/disgust', methods=['GET', 'POST'])
def moviesDisgust():
    return render_template("moviesDisgust.html")

@app.route('/movies/happy', methods=['GET', 'POST'])
def moviesHappy():
    return render_template("moviesHappy.html")

@app.route('/movies/fear', methods=['GET', 'POST'])
def moviesFear():
    return render_template("moviesFear.html")

@app.route('/movies/neutral', methods=['GET', 'POST'])
def moviesNeutral():
    return render_template("moviesNeutral.html")

@app.route('/songs/surprise', methods=['GET', 'POST'])
def songsSurprise():
    return render_template("songsSurprise.html")

@app.route('/songs/angry', methods=['GET', 'POST'])
def songsAngry():
    return render_template("songsAngry.html")

@app.route('/songs/sad', methods=['GET', 'POST'])
def songsSad():
    return render_template("songsSad.html")

@app.route('/songs/disgust', methods=['GET', 'POST'])
def songsDisgust():
    return render_template("songsDisgust.html")

@app.route('/songs/happy', methods=['GET', 'POST'])
def songsHappy():
    return render_template("songsHappy.html")

@app.route('/songs/fear', methods=['GET', 'POST'])
def songsFear():
    return render_template("songsFear.html")

@app.route('/songs/neutral', methods=['GET', 'POST'])
def songsNeutral():
    return render_template("songsNeutral.html")

@app.route('/templates/join_page', methods=['GET', 'POST'])
def join():
    return render_template("join_page.html")

if __name__ == "__main__":
    app.run(debug=True)
