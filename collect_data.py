# collect_data.py - UPDATED for all 4 classes
import csv
import serial
import time
from datetime import datetime
import re
import argparse

def clean_value(value_str):
    """Remove units and extra spaces from sensor readings"""
    cleaned = re.sub(r'[^\d\.\-]', '', value_str.strip())
    return float(cleaned) if cleaned else 0.0

def collect_water_data(water_type, num_samples=50, port='COM7', baud_rate=115200):
    """Collect data for specific water type/condition"""
    
    # Define expected TDS ranges for reference
    tds_ranges = {
        'dry_sensor': 'Expected TDS < 80 ppm (sensor in air or dry)',
        'salt_water': 'Expected TDS > 1000 ppm',
        'filtered': 'Expected TDS 50-150 ppm',
        'tap': 'Expected TDS 150-300 ppm'
    }
    
    print(f"\n{'='*50}")
    print(f"📊 Collecting {num_samples} samples for: {water_type.upper()}")
    print(f"   {tds_ranges.get(water_type, 'Unknown range')}")
    print(f"{'='*50}")
    
    try:
        ser = serial.Serial(port, baud_rate, timeout=2)
        print(f"✅ Connected to {port}")
    except Exception as e:
        print(f"❌ Failed to connect: {e}")
        return
    
    # Open CSV file
    filename = 'water_quality_data.csv'
    file_exists = False
    
    try:
        with open(filename, 'r') as f:
            file_exists = True
    except:
        pass
    
    with open(filename, 'a', newline='') as csvfile:
        fieldnames = ['timestamp', 'temperature', 'tds', 'turbidity', 'ph', 'actual_water_type']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader()
            print("📁 Created new CSV file with headers")
        
        samples_collected = 0
        print(f"\n⏳ Place sensor in {water_type.replace('_', ' ').upper()} condition")
        print("   Press Ctrl+C to stop early\n")
        
        while samples_collected < num_samples:
            try:
                line_bytes = ser.readline()
                if not line_bytes:
                    continue
                    
                line = line_bytes.decode('utf-8', errors='ignore').strip()
                
                if line.startswith("Temp:"):
                    # Parse temperature and TDS
                    temp_match = re.search(r'Temp:\s*([\d.]+)', line)
                    tds_match = re.search(r'TDS:\s*([\d.]+)', line)
                    
                    if temp_match and tds_match:
                        temperature = float(temp_match.group(1))
                        tds = float(tds_match.group(1))
                        
                        # Calculate turbidity based on TDS
                        turbidity = calculate_turbidity_from_tds(tds, water_type)
                        
                        # pH placeholder
                        ph = 7.0
                        
                        # Save to CSV
                        writer.writerow({
                            'timestamp': datetime.now().isoformat(),
                            'temperature': temperature,
                            'tds': tds,
                            'turbidity': turbidity,
                            'ph': ph,
                            'actual_water_type': water_type
                        })
                        
                        samples_collected += 1
                        print(f"✅ [{samples_collected}/{num_samples}] T={temperature}°C, TDS={tds}ppm, Turbidity={turbidity}NTU")
                        
                        time.sleep(0.5)  # Wait between samples
                        
            except KeyboardInterrupt:
                print("\n⚠️ Collection interrupted by user")
                break
            except Exception as e:
                print(f"⚠️ Error: {e}")
                continue
    
    ser.close()
    print(f"\n✅ Collection complete! Saved {samples_collected} samples for {water_type}")
    print(f"📁 Data saved to: {filename}\n")

def calculate_turbidity_from_tds(tds, water_type):
    """Calculate turbidity based on TDS and water type"""
    if water_type == 'dry_sensor':
        return max(0.01, tds / 500)  # Very low turbidity
    elif water_type == 'salt_water':
        return max(0.5, tds / 500)   # Salt water turbidity
    elif water_type == 'filtered':
        return max(0.1, tds / 200)
    elif water_type == 'tap':
        return max(0.5, tds / 150)
    else:
        return max(0.1, tds / 200)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Collect water quality data')
    parser.add_argument('--water-type', required=True, 
                       choices=['filtered', 'tap', 'dry_sensor', 'salt_water'],
                       help='Type of water/condition being tested')
    parser.add_argument('--samples', type=int, default=50,
                       help='Number of samples to collect (default: 50)')
    parser.add_argument('--port', default='COM7',
                       help='Serial port (default: COM7)')
    
    args = parser.parse_args()
    
    collect_water_data(
        water_type=args.water_type,
        num_samples=args.samples,
        port=args.port
    )