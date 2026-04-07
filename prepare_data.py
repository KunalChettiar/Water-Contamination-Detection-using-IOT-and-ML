# prepare_data.py - UPDATED for 4 classes
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import json
import os

def prepare_dataset():
    """Prepare dataset with 4 classes for training"""
    
    # Check if data file exists
    if not os.path.exists('water_quality_data.csv'):
        print("❌ Error: water_quality_data.csv not found!")
        print("   Run collect_data.py first for all conditions")
        return None
    
    # Load data
    df = pd.read_csv('water_quality_data.csv')
    
    print("="*50)
    print("📊 DATASET PREPARATION")
    print("="*50)
    print(f"Total samples: {len(df)}")
    print(f"\nClass distribution:")
    print(df['actual_water_type'].value_counts())
    
    # Check if we have all 4 classes
    required_classes = ['filtered', 'tap', 'dry_sensor', 'salt_water']
    existing_classes = df['actual_water_type'].unique()
    
    print(f"\nClasses found: {list(existing_classes)}")
    
    missing_classes = [c for c in required_classes if c not in existing_classes]
    if missing_classes:
        print(f"⚠️ Warning: Missing classes: {missing_classes}")
        print("   Continue anyway with available classes?")
        response = input("   Press Enter to continue or Ctrl+C to cancel: ")
    
    # Prepare features
    features = ['temperature', 'tds', 'turbidity']
    X = df[features].values
    y = df['actual_water_type'].values
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Save label mapping
    label_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
    # Convert numpy types to regular Python types for JSON
    label_mapping = {k: int(v) for k, v in label_mapping.items()}
    with open('label_mapping.json', 'w') as f:
        json.dump(label_mapping, f, indent=2)
    
    print(f"\n📋 Label Mapping:")
    for label, code in label_mapping.items():
        print(f"   {label} → {code}")
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Save scaler
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"\n✅ Data prepared successfully!")
    print(f"   Training samples: {X_train.shape[0]}")
    print(f"   Test samples: {X_test.shape[0]}")
    print(f"   Features: {features}")
    print(f"   Classes: {len(label_encoder.classes_)}")
    
    # Save prepared data
    np.savez('prepared_data.npz', 
             X_train=X_train, X_test=X_test, 
             y_train=y_train, y_test=y_test)
    
    return X_train, X_test, y_train, y_test, label_encoder, scaler

if __name__ == "__main__":
    result = prepare_dataset()
    
    if result:
        X_train, X_test, y_train, y_test, encoder, scaler = result
        
        # Show statistics
        print(f"\n📊 Feature Statistics:")
        df = pd.read_csv('water_quality_data.csv')
        print(df[['temperature', 'tds', 'turbidity']].describe().round(2))
        
        print(f"\n🌊 Average values by water type:")
        for water_type in df['actual_water_type'].unique():
            subset = df[df['actual_water_type'] == water_type]
            print(f"\n   {water_type}:")
            print(f"     Temperature: {subset['temperature'].mean():.1f}°C")
            print(f"     TDS: {subset['tds'].mean():.1f}ppm")
            print(f"     Turbidity: {subset['turbidity'].mean():.2f}NTU")