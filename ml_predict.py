# ml_predict.py - Fixed version for 4 classes
import pickle
import json
import sys
import numpy as np
import traceback

def main():
    try:
        # Load model and scaler
        with open('water_classifier_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        with open('model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        classes = metadata.get('classes', ['dry_sensor', 'filtered', 'salt_water', 'tap'])
        
        # Send ready signal
        print(json.dumps({'status': 'ready', 'classes': classes}), flush=True)
        
        # Main prediction loop
        while True:
            try:
                line = sys.stdin.readline()
                if not line:
                    break
                
                data = json.loads(line.strip())
                
                if data.get('command') == 'predict':
                    temp = float(data['temp'])
                    tds = float(data['tds'])
                    
                    # Prepare features (temperature, tds, turbidity)
                    # Calculate turbidity from TDS
                    if tds < 80:
                        turbidity = 0.2
                    elif tds < 150:
                        turbidity = 0.5
                    elif tds < 300:
                        turbidity = 2.0
                    elif tds > 1000:
                        turbidity = min(10, tds / 200)
                    else:
                        turbidity = 1.0
                    
                    features = np.array([[temp, tds, turbidity]])
                    
                    # Scale features
                    features_scaled = scaler.transform(features)
                    
                    # Make prediction
                    prediction = model.predict(features_scaled)[0]
                    probabilities = model.predict_proba(features_scaled)[0]
                    confidence = float(probabilities[prediction])
                    predicted_class = classes[prediction]
                    
                    # Send prediction back
                    result = {
                        'prediction': predicted_class,
                        'confidence': confidence,
                        'temp': temp,
                        'tds': tds,
                        'turbidity': turbidity
                    }
                    print(json.dumps(result), flush=True)
                    
            except json.JSONDecodeError:
                continue
            except Exception as e:
                error_msg = {'error': str(e), 'traceback': traceback.format_exc()}
                print(json.dumps(error_msg), flush=True)
                
    except Exception as e:
        print(json.dumps({'error': str(e), 'traceback': traceback.format_exc()}), flush=True)

if __name__ == "__main__":
    main()