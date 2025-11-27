# train_model.py

import os
import cv2
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
IMG_SIZE = 64  # Smaller = faster
BATCH_SIZE = 64  # Larger = faster
EPOCHS = 25  # Fewer epochs with early stopping
DATASET_PATH = r"C:\Users\96597\sign-language-detection\dataset\asl_dataset"

print("=" * 60)
print("ASL SIGN LANGUAGE DETECTION - MODEL TRAINING")
print("=" * 60)

# Step 1: Load and preprocess data
print("\n[1/6] Loading dataset...")
images = []
labels = []

for folder in sorted(os.listdir(DATASET_PATH)):
    folder_path = os.path.join(DATASET_PATH, folder)
    if not os.path.isdir(folder_path):
        continue
    
    # Skip nested asl_dataset folder if exists
    if folder == 'asl_dataset':
        continue
    
    print(f"  Loading class: {folder}")
    count = 0
    
    for img_name in os.listdir(folder_path):
        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
            
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img / 255.0
        
        images.append(img)
        labels.append(folder)
        count += 1
    
    if count > 0:
        print(f"    Loaded {count} images")

images = np.array(images, dtype=np.float32)
labels = np.array(labels)

print(f"\n[OK] Total images loaded: {len(images)}")
print(f"[OK] Image shape: {images[0].shape}")
print(f"[OK] Number of classes: {len(set(labels))}")

# Step 2: Encode labels
print("\n[2/6] Encoding labels...")
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)
num_classes = len(label_encoder.classes_)
labels_onehot = tf.keras.utils.to_categorical(labels_encoded, num_classes)

print(f"[OK] Classes: {list(label_encoder.classes_)}")

# Step 3: Split dataset
print("\n[3/6] Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    images, labels_onehot, test_size=0.2, random_state=42, stratify=labels_encoded
)

print(f"[OK] Training samples: {len(X_train)}")
print(f"[OK] Testing samples: {len(X_test)}")

# Data augmentation using ImageDataGenerator (applied only during training)
datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Step 4: Define models (NO augmentation layers inside model)
print("\n[4/6] Building models...")

def build_simple_cnn():
    """Simple CNN - baseline model"""
    return tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ], name='Simple_CNN')

def build_deep_cnn():
    """Optimized CNN for small dataset and 64x64 images"""
    return tf.keras.Sequential([
        # Block 1 - 64x64 -> 32x32
        tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.2),
        
        # Block 2 - 32x32 -> 16x16
        tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.2),
        
        # Block 3 - 16x16 -> 8x8
        tf.keras.layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.3),
        
        # Flatten and Dense
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ], name='Deep_CNN')

# Models to train
models_config = {
    'Simple_CNN': build_simple_cnn,
    'Deep_CNN': build_deep_cnn
}

# Step 5: Train all models
print("\n[5/6] Training models...")

all_histories = {}
all_metrics = {}

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

best_model = None
best_accuracy = 0
best_model_name = ""

for model_name, build_fn in models_config.items():
    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print('='*60)
    
    model = build_fn()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"Parameters: {model.count_params():,}")
    
    # Train with data augmentation
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        verbose=1
    )
    
    all_histories[model_name] = history.history
    
    # Evaluate
    y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    precision = precision_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    recall = recall_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    f1 = f1_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    
    all_metrics[model_name] = {
        'accuracy': test_accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'loss': test_loss
    }
    
    print(f"\n{model_name} Results:")
    print(f"  Accuracy:  {test_accuracy*100:.2f}%")
    print(f"  Precision: {precision*100:.2f}%")
    print(f"  Recall:    {recall*100:.2f}%")
    print(f"  F1-Score:  {f1*100:.2f}%")
    
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        best_model = model
        best_model_name = model_name

print(f"\n{'='*60}")
print(f"BEST MODEL: {best_model_name} with {best_accuracy*100:.2f}% accuracy")
print('='*60)

# Save best model
os.makedirs('models', exist_ok=True)
best_model.save('models/asl_model.h5')
print(f"[OK] Best model saved to: models/asl_model.h5")

with open('models/labels.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)
print("[OK] Labels saved to: models/labels.pkl")

# Step 6: Generate plots
print("\n[6/6] Generating training history plots...")

fig = plt.figure(figsize=(20, 16))
colors = {'Simple_CNN': '#e74c3c', 'Deep_CNN': '#3498db'}

# Plot 1: Accuracy
ax1 = fig.add_subplot(2, 3, 1)
for model_name, history in all_histories.items():
    epochs = range(1, len(history['accuracy']) + 1)
    ax1.plot(epochs, history['accuracy'], '-', color=colors[model_name], label=f'{model_name} Train', linewidth=2)
    ax1.plot(epochs, history['val_accuracy'], '--', color=colors[model_name], label=f'{model_name} Val', linewidth=2)
ax1.set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend(loc='lower right', fontsize=8)
ax1.grid(True, alpha=0.3)

# Plot 2: Loss
ax2 = fig.add_subplot(2, 3, 2)
for model_name, history in all_histories.items():
    epochs = range(1, len(history['loss']) + 1)
    ax2.plot(epochs, history['loss'], '-', color=colors[model_name], label=f'{model_name} Train', linewidth=2)
    ax2.plot(epochs, history['val_loss'], '--', color=colors[model_name], label=f'{model_name} Val', linewidth=2)
ax2.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend(loc='upper right', fontsize=8)
ax2.grid(True, alpha=0.3)

# Plot 3: Metrics Bar Chart
ax3 = fig.add_subplot(2, 3, 3)
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics_names))
width = 0.25

for i, (model_name, metrics) in enumerate(all_metrics.items()):
    values = [metrics['accuracy'], metrics['precision'], metrics['recall'], metrics['f1_score']]
    bars = ax3.bar(x + i*width, [v*100 for v in values], width, label=model_name, color=colors[model_name])

ax3.set_title('Model Comparison - All Metrics', fontsize=14, fontweight='bold')
ax3.set_xlabel('Metric')
ax3.set_ylabel('Score (%)')
ax3.set_xticks(x + width)
ax3.set_xticklabels(metrics_names)
ax3.legend()
ax3.set_ylim(0, 110)
ax3.grid(True, alpha=0.3, axis='y')

# Plot 4: Confusion Matrix
ax4 = fig.add_subplot(2, 3, 4)
y_pred_best = best_model.predict(X_test, verbose=0)
y_pred_classes = np.argmax(y_pred_best, axis=1)
y_true_classes = np.argmax(y_test, axis=1)
cm = confusion_matrix(y_true_classes, y_pred_classes)
sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', ax=ax4,
            xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
ax4.set_title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
ax4.set_xlabel('Predicted')
ax4.set_ylabel('True')
plt.setp(ax4.get_xticklabels(), rotation=45, ha='right', fontsize=6)
plt.setp(ax4.get_yticklabels(), rotation=0, fontsize=6)

# Plot 5: Per-Class Accuracy
ax5 = fig.add_subplot(2, 3, 5)
class_accuracy = cm.diagonal() / (cm.sum(axis=1) + 1e-10)
class_acc_sorted = sorted(zip(label_encoder.classes_, class_accuracy), key=lambda x: x[1])
bottom_5 = class_acc_sorted[:5]
top_5 = class_acc_sorted[-5:]
combined = bottom_5 + top_5
classes, accs = zip(*combined)
bar_colors = ['#e74c3c']*5 + ['#2ecc71']*5
ax5.barh(range(len(classes)), [a*100 for a in accs], color=bar_colors)
ax5.set_yticks(range(len(classes)))
ax5.set_yticklabels(classes)
ax5.set_xlabel('Accuracy (%)')
ax5.set_title('Per-Class Accuracy (Bottom 5 & Top 5)', fontsize=14, fontweight='bold')
ax5.grid(True, alpha=0.3, axis='x')

# Plot 6: Summary Table
ax6 = fig.add_subplot(2, 3, 6)
ax6.axis('off')
table_data = []
for model_name, metrics in all_metrics.items():
    table_data.append([
        model_name,
        f"{metrics['accuracy']*100:.2f}%",
        f"{metrics['precision']*100:.2f}%",
        f"{metrics['recall']*100:.2f}%",
        f"{metrics['f1_score']*100:.2f}%",
        f"{metrics['loss']:.4f}"
    ])

table = ax6.table(
    cellText=table_data,
    colLabels=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'Loss'],
    cellLoc='center',
    loc='center',
    colColours=['#3498db']*6
)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 2)
for i in range(6):
    table[(0, i)].set_text_props(color='white', fontweight='bold')
ax6.set_title('Model Performance Summary', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
print("[OK] Training history saved to: training_history.png")

# Classification report
print(f"\n{'='*60}")
print(f"Classification Report - {best_model_name}")
print('='*60)
print(classification_report(y_true_classes, y_pred_classes, target_names=label_encoder.classes_))

print("\n" + "=" * 60)
print("ALL DONE! Run: python app.py")
print("=" * 60)
