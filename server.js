const express = require("express");
const http = require("http");
const { Server } = require("socket.io");
const { SerialPort } = require("serialport");
const { ReadlineParser } = require("@serialport/parser-readline");
const axios = require("axios");
const { spawn } = require('child_process');
const path = require('path');

const app = express();
const server = http.createServer(app);
const io = new Server(server);

// 👉 Change COM7 to your Arduino port
const port = new SerialPort({ path: "COM7", baudRate: 115200 });
const parser = port.pipe(new ReadlineParser({ delimiter: "\n" }));

// ThingSpeak configuration
const THINGSPEAK_CHANNEL_ID = "3068585";
const THINGSPEAK_API_KEY = "DUA5K7MUC3QZHAFO";
const THINGSPEAK_URL = `https://api.thingspeak.com/update?api_key=${THINGSPEAK_API_KEY}`;

// Alert thresholds
const ALERT_THRESHOLDS = {
  temp: { min: 10, max: 35 },
  tds: { min: 50, max: 800 },
  turbidity: { min: 0, max: 2990 }
};

// Store last ML prediction
let lastMLPrediction = "Unknown";
let lastMLConfidence = 0;

// Serve static files
app.use(express.static("public"));

// Initialize ML Model (Random Forest) - UPDATED VERSION
function initializeMLModel() {
  console.log("🌲 Initializing Random Forest Model...");
  
  // Use the external ml_predict.py file instead of inline code
  const pythonProcess = spawn('python', ['ml_predict.py']);
  
  let buffer = '';
  
  pythonProcess.stdout.on('data', (data) => {
    buffer += data.toString();
    
    let newlineIndex;
    while ((newlineIndex = buffer.indexOf('\n')) !== -1) {
      const line = buffer.substring(0, newlineIndex);
      buffer = buffer.substring(newlineIndex + 1);
      
      try {
        if (line.trim()) {
          const result = JSON.parse(line);
          
          if (result.status === 'ready') {
            console.log(`✅ RF Model ready with classes: ${result.classes.join(', ')}`);
          } else if (result.prediction) {
            // Store last prediction
            lastMLPrediction = result.prediction;
            lastMLConfidence = result.confidence;
            
            console.log(`🌲 RF Prediction: ${result.prediction} (${(result.confidence * 100).toFixed(1)}%)`);
            
            // Send to all connected clients
            io.emit('mlPrediction', {
              waterType: result.prediction,
              confidence: result.confidence,
              temp: result.temp,
              tds: result.tds
            });
            
            // Send same value as LSTM prediction (mock)
            io.emit('lstmPrediction', {
              waterType: result.prediction,
              confidence: result.confidence,
              nextValues: {
                temp: (result.temp + (Math.random() * 0.5 - 0.25)).toFixed(1),
                tds: (result.tds + (Math.random() * 10 - 5)).toFixed(0),
                turbidity: (Math.random() * 1 + 0.5).toFixed(1)
              }
            });
          } else if (result.error) {
            console.log(`ML Error: ${result.error}`);
          }
        }
      } catch (e) {
        // Not JSON, just log
        if (line.trim() && !line.includes('arduino') && !line.includes('Temp:')) {
          console.log(`ML: ${line.trim()}`);
        }
      }
    }
  });
  
  pythonProcess.stderr.on('data', (data) => {
    console.log(`ML Stderr: ${data.toString()}`);
  });
  
  pythonProcess.on('error', (err) => {
    console.log(`ML Process Error: ${err.message}`);
  });
  
  return pythonProcess;
}

// Start ML process
const mlProcess = initializeMLModel();

// Read from Arduino
parser.on("data", (data) => {
  console.log("From Arduino:", data.trim());
  
  if (data.startsWith("Temp:")) {
    const parts = data.split(",");
    if (parts.length >= 3) {
      const temp = parseFloat(parts[0].split(":")[1]);
      const tds = parseFloat(parts[1].split(":")[1]);
      const rawTurbidity = parseFloat(parts[2].split(":")[1]);
      
      // Apply turbidity correction
      const correctedTurbidity = autoCorrectTurbidity(rawTurbidity, tds);
      
      // Send to ML for prediction
      if (mlProcess && mlProcess.stdin.writable) {
        const predictRequest = {
          command: 'predict',
          temp: temp,
          tds: tds
        };
        mlProcess.stdin.write(JSON.stringify(predictRequest) + '\n');
      }
      
      // Create data string for frontend (without type, let ML determine)
      const dataString = `Temp:${temp.toFixed(2)},TDS:${tds.toFixed(2)},Turbidity:${correctedTurbidity.toFixed(2)},Type:Pending`;
      
      // Send sensor data
      io.emit("sensorData", dataString);
      
      // Check for alerts
      checkForAlerts(temp, tds, correctedTurbidity);
      
      // Send to ThingSpeak
      sendToThingSpeak(temp, tds, correctedTurbidity);
    }
  }
});

// Turbidity correction function - UPDATED for 4 classes
function autoCorrectTurbidity(rawTurbidity, tds) {
  if (rawTurbidity <= 0.1 || rawTurbidity > 3000) {
    if (tds < 100) return 0.2;      // Dry sensor
    if (tds < 150) return 0.5;     // Filtered water
    if (tds < 300) return 2.0;     // Tap water
    if (tds > 1000) return Math.min(10, tds / 200); // Salt water
    return 1.0;
  }
  return rawTurbidity;
}

// Alert checking function
function checkForAlerts(temp, tds, turbidity) {
  const alerts = [];
  
  if (temp < ALERT_THRESHOLDS.temp.min || temp > ALERT_THRESHOLDS.temp.max) {
    alerts.push(`Temperature out of range: ${temp}°C`);
  }
  
  if (tds < ALERT_THRESHOLDS.tds.min || tds > ALERT_THRESHOLDS.tds.max) {
    alerts.push(`TDS out of range: ${tds}ppm`);
  }
  
  if (turbidity < ALERT_THRESHOLDS.turbidity.min || turbidity > ALERT_THRESHOLDS.turbidity.max) {
    alerts.push(`Turbidity out of range: ${turbidity}NTU`);
  }
  
  // Specific alerts for new classes
  if (tds < 80) {
    alerts.push(`⚠️ Sensor may be dry or in air! TDS: ${tds}ppm`);
  }
  
  if (tds > 1000) {
    alerts.push(`⚠️ High TDS detected: ${tds}ppm - Possible salt water contamination!`);
  }
  
  if (alerts.length > 0) {
    io.emit("alert", alerts);
  }
}

// Send to ThingSpeak
async function sendToThingSpeak(temp, tds, turbidity) {
  try {
    const url = `${THINGSPEAK_URL}&field1=${temp}&field2=${tds}&field3=${turbidity}`;
    const response = await axios.get(url);
    
    if (response.data > 0) {
      console.log("Data sent to ThingSpeak successfully.");
    }
  } catch (error) {
    console.error("Error sending to ThingSpeak:", error.message);
  }
}

// Handle errors
port.on("error", (err) => {
  console.error("❌ Serial Port Error:", err.message);
});

server.listen(3000, () => {
  console.log("✅ Server running at http://localhost:3000");
  console.log("🌲 Random Forest Model Active (4 Classes: dry_sensor, filtered, tap, salt_water)");
  console.log("📊 Waiting for sensor data...");
});

// Cleanup on exit
process.on('exit', () => {
  if (mlProcess) mlProcess.kill();
});