import zipfile
import shutil
import os
import json
import tensorflow as tf

MODELS_DIR = "models"

print(f"TensorFlow version: {tf.__version__}")

# Step 1: Extract weights from .keras file
keras_file = os.path.join(MODELS_DIR, "best_model.keras")
extract_dir = os.path.join(MODELS_DIR, "extracted")

if os.path.exists(extract_dir):
    shutil.rmtree(extract_dir)
os.makedirs(extract_dir)

print(f"📦 Extracting {keras_file}...")
with zipfile.ZipFile(keras_file, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)

print(f"📂 Extracted files: {os.listdir(extract_dir)}")

# Check the config to understand the architecture
config_path = os.path.join(extract_dir, "config.json")
with open(config_path) as f:
    config = json.load(f)
print(f"📋 Model config loaded")

# Step 2: Load class mapping to get number of classes
class_mapping_path = os.path.join(MODELS_DIR, "class_mapping.json")
if os.path.exists(class_mapping_path):
    with open(class_mapping_path) as f:
        data = json.load(f)
        if 'idx_to_class' in data:
            num_classes = len(data['idx_to_class'])
        else:
            num_classes = len(data)
    print(f"✅ Found {num_classes} classes")
else:
    num_classes = 15
    print(f"⚠️ Using default {num_classes} classes")

# Step 3: Rebuild the CORRECT model architecture
# Based on error: Dense layer expects (1280, 256) - so there's an intermediate Dense(256) layer
print("🔨 Rebuilding model architecture (with Dense 256 layer)...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# This matches your original training architecture
model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(256, activation='relu'),  # Hidden layer that was in original
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

# Build the model
model.build((None, 224, 224, 3))
print(f"✅ Model architecture rebuilt")
print(f"   Input shape: {model.input_shape}")
print(f"   Output shape: {model.output_shape}")
model.summary()

# Step 4: Load the extracted weights
weights_path = os.path.join(extract_dir, "model.weights.h5")
print(f"\n🔄 Loading weights from {weights_path}...")

try:
    model.load_weights(weights_path)
    print("✅ Weights loaded successfully!")
except Exception as e:
    print(f"❌ Failed to load weights: {e}")
    print("\n🔍 Trying alternative architecture...")
    
    # Try different architecture variations
    architectures = [
        # Version 1: Dense(256) + Dropout(0.5)
        [
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(num_classes, activation='softmax')
        ],
        # Version 2: Dense(256) + BatchNorm + Dropout
        [
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(num_classes, activation='softmax')
        ],
        # Version 3: Just Dense(256) then output
        [
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dense(num_classes, activation='softmax')
        ],
    ]
    
    for i, layers_config in enumerate(architectures):
        print(f"\n   Trying architecture variant {i+1}...")
        try:
            base_model = tf.keras.applications.MobileNetV2(
                input_shape=(224, 224, 3),
                include_top=False,
                weights='imagenet'
            )
            base_model.trainable = False
            
            model = tf.keras.Sequential([base_model] + layers_config)
            model.build((None, 224, 224, 3))
            model.load_weights(weights_path)
            print(f"   ✅ Architecture variant {i+1} worked!")
            break
        except Exception as e2:
            print(f"   ❌ Variant {i+1} failed: {str(e2)[:100]}")
            continue
    else:
        print("\n❌ Could not find matching architecture. Check your original training code.")
        exit(1)

# Step 5: Save in new format
new_model_path = os.path.join(MODELS_DIR, "fixed_model.keras")
model.save(new_model_path)
print(f"\n✅ New model saved to: {new_model_path}")

h5_model_path = os.path.join(MODELS_DIR, "fixed_model.h5")
model.save(h5_model_path)
print(f"✅ H5 model saved to: {h5_model_path}")

# Step 6: Test loading the new model
print("\n🧪 Testing new model...")
test_model = tf.keras.models.load_model(new_model_path, compile=False)
print(f"✅ New model loads correctly!")

# Step 7: Test prediction
import numpy as np
test_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
prediction = test_model.predict(test_input, verbose=0)
print(f"✅ Test prediction shape: {prediction.shape}")
print(f"✅ Sum of probabilities: {prediction.sum():.4f} (should be ~1.0)")
print(f"✅ Predicted class: {np.argmax(prediction)}")

# Cleanup
shutil.rmtree(extract_dir)
print("\n" + "="*50)
print("✅ SUCCESS! Your fixed model is ready:")
print(f"   {new_model_path}")
print(f"   {h5_model_path}")
print("="*50)