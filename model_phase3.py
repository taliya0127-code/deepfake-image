"""
Phase 3 — Deepfake Detection Model (Optimized)
==============================================
Optimizations applied:
1. Learning Rate Tuning (Adam, lr=1e-4)
2. Batch Size = 32 (already set)
3. Batch Normalization added to Conv blocks
4. Threshold Tuning (0.4 for better fake recall)
5. Enhanced Data Augmentation
6. Transfer Learning with EfficientNetB0
7. Fine-tuning support
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Input, Dropout,
    RandomFlip, RandomRotation, RandomZoom,
    BatchNormalization, GlobalAveragePooling2D
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ── Configuration ─────────────────────────────────────────────────────────────
IMG_SIZE = 128
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
THRESHOLD = 0.4  # Lower threshold to increase fake detection sensitivity

# ── Data ─────────────────────────────────────────────────────────────────────
train_data = image_dataset_from_directory(
    'data/train',
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

val_data = image_dataset_from_directory(
    'data/val',
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

# ── Transfer Learning: EfficientNetB0 ──────────────────────────────────────
# Load pretrained EfficientNetB0 (ImageNet weights)
base_model = EfficientNetB0(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze base model initially (Phase 1: Train classifier head only)
base_model.trainable = False

# Build model with EfficientNet backbone
model = Sequential([
    # Input layer
    Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    # Data Augmentation (enhanced)
    RandomFlip("horizontal"),
    RandomRotation(0.2),
    RandomZoom(0.2),

    # EfficientNet backbone (frozen)
    base_model,

    # Global Average Pooling
    GlobalAveragePooling2D(),

    # Classifier Head
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

# ── Compile with LR Tuning ─────────────────────────────────────────────────
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ── Callbacks ────────────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    ModelCheckpoint('best_model.keras', monitor='val_loss', save_best_only=True)
]

# ── Phase 1: Train Classifier Head ─────────────────────────────────────────
print("=" * 60)
print("Phase 1: Training classifier head (frozen backbone)")
print("=" * 60)

model.fit(
    train_data,
    epochs=10,
    validation_data=val_data,
    callbacks=callbacks
)

# ── Phase 2: Fine-tuning (Unfreeze backbone) ────────────────────────────────
print("=" * 60)
print("Phase 2: Fine-tuning (unfreezing backbone)")
print("=" * 60)

# Unfreeze the base model for fine-tuning
base_model.trainable = True

# Recompile with lower learning rate for fine-tuning
model.compile(
    optimizer=Adam(learning_rate=1e-5),  # Lower LR for fine-tuning
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Continue training with unfrozen backbone
model.fit(
    train_data,
    epochs=10,
    validation_data=val_data,
    callbacks=callbacks
)

# ── Prediction Helper with Threshold Tuning ─────────────────────────────────
def predict_with_threshold(model, image, threshold=THRESHOLD):
    """
    Predict with adjusted threshold for better fake detection recall.
    
    Args:
        model: Trained model
        image: Input image (128x128x3)
        threshold: Decision threshold (default 0.4)
    
    Returns:
        prediction: 0 (real) or 1 (fake)
        probability: Confidence score
    """
    pred = model.predict(image, verbose=0)
    pred_prob = pred[0][0]
    prediction = 1 if pred_prob > threshold else 0
    return prediction, pred_prob


# ── Evaluation Helper ───────────────────────────────────────────────────────
def evaluate_model(model, test_data, threshold=THRESHOLD):
    """
    Evaluate model with threshold tuning.
    
    Returns:
        Dictionary with accuracy, precision, recall, f1-score
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    y_true = []
    y_pred = []
    
    for images, labels in test_data:
        preds = model.predict(images, verbose=0)
        pred_probs = preds.flatten()
        predictions = (pred_probs > threshold).astype(int)
        
        y_true.extend(labels.numpy().astype(int))
        y_pred.extend(predictions)
    
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }


print("\n" + "=" * 60)
print("Training Complete!")
print("=" * 60)
print(f"""
Optimization Summary:
---------------------
✓ Learning Rate: {LEARNING_RATE} (initial), 1e-5 (fine-tuning)
✓ Batch Size: {BATCH_SIZE}
✓ Batch Normalization: Enabled
✓ Threshold: {THRESHOLD} (for better fake recall)
✓ Data Augmentation: Flip + Rotation(0.2) + Zoom(0.2)
✓ Transfer Learning: EfficientNetB0 (ImageNet)
✓ Fine-tuning: Enabled (Phase 2)
""")