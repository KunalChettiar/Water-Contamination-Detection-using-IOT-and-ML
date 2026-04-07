# train_model.py - UPDATED for 4 classes
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import json
import seaborn as sns
import matplotlib.pyplot as plt

def train_model():
    """Train Random Forest with 4 classes"""
    
    print("="*50)
    print("🌲 RANDOM FOREST MODEL TRAINING")
    print("="*50)
    
    # Load prepared data
    try:
        data = np.load('prepared_data.npz')
        X_train = data['X_train']
        X_test = data['X_test']
        y_train = data['y_train']
        y_test = data['y_test']
    except:
        print("❌ Error: prepared_data.npz not found")
        print("   Run prepare_data.py first")
        return
    
    # Load label encoder
    with open('label_mapping.json', 'r') as f:
        label_mapping = json.load(f)
    
    classes = list(label_mapping.keys())
    
    print(f"\n📋 Training with {len(classes)} classes:")
    for cls in classes:
        print(f"   - {cls}")
    
    # Initialize Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    # Train model
    print("\n🚀 Training model...")
    rf_model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = rf_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n✅ Model trained successfully!")
    print(f"📈 Accuracy: {accuracy:.2%}")
    
    # Detailed classification report
    print(f"\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=classes))
    
    # Feature importance
    feature_names = ['temperature', 'tds', 'turbidity']
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n🔍 Feature Importance:")
    print(feature_importance)
    
    # Save model
    with open('water_classifier_model.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    
    # Save metadata
    metadata = {
        'accuracy': float(accuracy),
        'n_estimators': rf_model.n_estimators,
        'max_depth': rf_model.max_depth,
        'features': feature_names,
        'classes': classes,
        'class_mapping': label_mapping,
        'feature_importance': feature_importance.to_dict('records'),
        'model_type': 'RandomForest',
        'num_classes': len(classes)
    }
    
    with open('model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n💾 Model saved to 'water_classifier_model.pkl'")
    print(f"💾 Metadata saved to 'model_metadata.json'")
    
    # Test predictions for each class
    print(f"\n🧪 Sample Predictions for Each Class:")
    
    test_samples = {
        'dry_sensor': [25.0, 30.0, 0.1],    # Temp, TDS, Turbidity
        'filtered': [25.0, 100.0, 0.5],
        'tap': [25.0, 200.0, 2.0],
        'salt_water': [25.0, 1500.0, 3.0]
    }
    
    # Load scaler
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    for condition, features in test_samples.items():
        features_scaled = scaler.transform([features])
        pred = rf_model.predict(features_scaled)[0]
        proba = rf_model.predict_proba(features_scaled)[0][pred]
        predicted_class = classes[pred]
        
        print(f"\n   {condition.upper()}:")
        print(f"     Input: TDS={features[1]}ppm")
        print(f"     Predicted: {predicted_class} ({proba:.1%} confidence)")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, classes)
    
    return rf_model

def plot_confusion_matrix(y_test, y_pred, classes):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix - Water Quality Classification')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    print(f"\n📈 Confusion matrix saved to 'confusion_matrix.png'")

if __name__ == "__main__":
    model = train_model()