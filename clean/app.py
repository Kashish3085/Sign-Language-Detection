# app.py
from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import tensorflow as tf
import pickle
import os
import codecs

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs('uploads', exist_ok=True)

model = None
label_encoder = None
IMG_SIZE = 64

# Prediction smoothing
prediction_history = []
HISTORY_SIZE = 5

def load_model():
    global model, label_encoder
    
    print("Loading model...")
    
    if os.path.exists('models/asl_model.h5'):
        model = tf.keras.models.load_model('models/asl_model.h5', compile=False)
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        model.predict(dummy, verbose=0)
        print("[OK] Model loaded")
    else:
        print("[ERROR] Model not found!")
        return False
    
    if os.path.exists('models/labels.pkl'):
        with open('models/labels.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        print(f"[OK] Classes: {list(label_encoder.classes_)}")
    else:
        print("[ERROR] Labels not found!")
        return False
    
    return True

def is_allowed_file(filename):
    allowed_extensions = ['.png', '.jpg', '.jpeg', '.gif', '.bmp']
    return any(filename.lower().endswith(ext) for ext in allowed_extensions)

def clean_filename(filename):
    filename = os.path.basename(filename)
    return ''.join(c if c.isalnum() or c in '._-' else '_' for c in filename)

def extract_hand_region(image):
    """Extract hand using skin color detection and find largest contour"""
    # Convert to YCrCb color space (better for skin detection)
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    
    # Skin color range in YCrCb
    lower_skin = np.array([0, 133, 77], dtype=np.uint8)
    upper_skin = np.array([255, 173, 127], dtype=np.uint8)
    
    # Create mask
    mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
    
    # Clean up mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, kernel, iterations=2)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Get largest contour (likely the hand)
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        
        # Only if significant area
        if area > 5000:
            x, y, w, h = cv2.boundingRect(largest)
            # Add padding
            pad = 20
            x = max(0, x - pad)
            y = max(0, y - pad)
            w = min(image.shape[1] - x, w + 2*pad)
            h = min(image.shape[0] - y, h + 2*pad)
            
            # Make it square
            size = max(w, h)
            cx, cy = x + w//2, y + h//2
            x = max(0, cx - size//2)
            y = max(0, cy - size//2)
            x2 = min(image.shape[1], x + size)
            y2 = min(image.shape[0], y + size)
            
            return image[y:y2, x:x2]
    
    return None

def preprocess_image(image):
    """Preprocess image exactly like training"""
    img = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def crop_center_square(image):
    h, w = image.shape[:2]
    min_dim = min(h, w)
    start_x = (w - min_dim) // 2
    start_y = (h - min_dim) // 2
    return image[start_y:start_y+min_dim, start_x:start_x+min_dim]

def get_smoothed_prediction(predictions, label_encoder):
    """Smooth predictions over multiple frames"""
    global prediction_history
    
    prediction_history.append(predictions.copy())
    if len(prediction_history) > HISTORY_SIZE:
        prediction_history.pop(0)
    
    # Average predictions
    avg_predictions = np.mean(prediction_history, axis=0)
    
    predicted_idx = np.argmax(avg_predictions)
    confidence = float(avg_predictions[predicted_idx])
    predicted_label = label_encoder.classes_[predicted_idx]
    
    return predicted_label, confidence, avg_predictions

def image_to_data_url(image):
    success, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        return None
    image_bytes = buffer.tobytes()
    encoded = codecs.encode(image_bytes, 'base64').decode('ascii').replace('\n', '')
    return f'data:image/jpeg;base64,{encoded}'

def data_url_to_image(data_url):
    if ',' in data_url:
        encoded_data = data_url.split(',')[1]
    else:
        encoded_data = data_url
    
    try:
        image_bytes = codecs.decode(encoded_data.encode('ascii'), 'base64')
        img_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return image
    except Exception as e:
        print(f"Error decoding image: {e}")
        return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or label_encoder is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not is_allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400
    
    try:
        file_bytes = file.read()
        img_array = np.frombuffer(file_bytes, np.uint8)
        image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Failed to read image'}), 400
        
        # Try to extract hand, fallback to center crop
        hand_region = extract_hand_region(image)
        if hand_region is None or hand_region.size == 0:
            hand_region = crop_center_square(image)
        
        processed_img = preprocess_image(hand_region)
        predictions = model.predict(processed_img, verbose=0)[0]
        
        predicted_idx = np.argmax(predictions)
        confidence = float(predictions[predicted_idx])
        predicted_label = label_encoder.classes_[predicted_idx]
        
        top_3_idx = np.argsort(predictions)[-3:][::-1]
        top_3 = [{'label': label_encoder.classes_[idx], 'confidence': float(predictions[idx] * 100)} for idx in top_3_idx]
        
        img_data_url = image_to_data_url(image)
        
        return jsonify({
            'success': True,
            'prediction': predicted_label,
            'confidence': confidence * 100,
            'top_3': top_3,
            'image': img_data_url
        })
    
    except Exception as e:
        print(f"Error in predict: {str(e)}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/webcam-predict', methods=['POST'])
def webcam_predict():
    if model is None or label_encoder is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        img_data_url = data.get('image')
        
        if not img_data_url:
            return jsonify({'error': 'No image data received'}), 400
        
        image = data_url_to_image(img_data_url)
        
        if image is None or image.size == 0:
            return jsonify({'error': 'Failed to decode image'}), 400
        
        # Try hand extraction first
        hand_region = extract_hand_region(image)
        if hand_region is None or hand_region.size == 0:
            # Fallback: use center crop
            hand_region = crop_center_square(image)
        
        processed_img = preprocess_image(hand_region)
        predictions = model.predict(processed_img, verbose=0)[0]
        
        # Smooth predictions
        predicted_label, confidence, avg_predictions = get_smoothed_prediction(predictions, label_encoder)
        
        top_3_idx = np.argsort(avg_predictions)[-3:][::-1]
        top_3 = [{'label': label_encoder.classes_[idx], 'confidence': float(avg_predictions[idx] * 100)} for idx in top_3_idx]
        
        return jsonify({
            'success': True,
            'prediction': predicted_label,
            'confidence': confidence * 100,
            'top_3': top_3
        })
    
    except Exception as e:
        print(f"Error in webcam_predict: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/reset-history', methods=['POST'])
def reset_history():
    global prediction_history
    prediction_history = []
    return jsonify({'success': True})

if __name__ == '__main__':
    if load_model():
        print("\n" + "=" * 60)
        print("Flask Server Running at http://127.0.0.1:5000")
        print("=" * 60)
        print("\nTips for better detection:")
        print("  - Good lighting (avoid shadows on hand)")
        print("  - Plain background (white/light wall)")
        print("  - Hand fills most of the frame")
        print("  - Hold sign steady for 1-2 seconds\n")
        app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
    else:
        print("\nRun 'python train_model.py' first.")
