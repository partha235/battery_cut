#include <WiFi.h>
#include <WebServer.h>
#include <EEPROM.h>
#include <ArduinoJson.h>
#include <DHT.h>

const char* ssid = "bps_wifi";
const char* password = "sagabps@235";

WebServer server(80);

// DHT11 Sensor
#define DHTPIN 4  // GPIO pin connected to DHT11
#define DHTTYPE DHT11
DHT dht(DHTPIN, DHTTYPE);

// Sensor pins
const int voltageSensor = 34;  
const int currentSensor = 35;  
const int gasSensor = 32;     // MQ-2 or MQ-135 Gas sensor
const int buzzer = 33;        // Buzzer pin
const int relayMain = 15;     // Main power relay (High voltage/temp/gas cutoff)
const int relayMotor = 2;    // Motor switch relay

// Battery parameters (12V 1.3Ah Battery)
float voltage = 0.0;
float current = 0.0;
float temperature = 0.0;
float humidity = 0.0;
float gasLevel = 0.0;         // Gas sensor reading
float soh = 100.0;            // State of Health only
bool systemEnabled = true;
bool MotorState = false;


// SVM (Support Vector Machine) Parameters
float svmWeightVector[4] = {0.35, 0.25, 0.20, 0.20};  // Weights for voltage, current, temp, cycles
float svmBias = 0.1;
float svmKernelGamma = 0.5;
float svmPredictedSOH = 100.0;
float svmConfidenceScore = 0.0;
float svmAnomalyScore = 0.0;
int batteryCycles = 0;
float svmHistoricalSOH[24] = {0};  // Last 24 SOH readings
int svmIndex = 0;

// ===== CALIBRATION CONSTANTS =====
const float VREF = 3.3;          // ESP32 ADC reference
const int ADC_RES = 4095;        // 12-bit ADC
const float ZERO_CURRENT = 1.65; // midpoint for 3.3V system (NOT 2.5V)

// Change based on your sensor:
const float SENSITIVITY = 0.185; // 185mV/A → ACS712 5A
// const float SENSITIVITY = 0.100; // 20A version
// const float SENSITIVITY = 0.066; // 30A version

// SVM Model Parameters
const float SVM_DEGRADATION_THRESHOLD = 0.3;
const float SVM_HEALTHY_THRESHOLD = 0.8;
const int SVM_PREDICTION_HORIZON = 10;

// AI Parameters
float learningRate = 0.01;
unsigned long lastChargeCycle = 0;
float historicalData[100][6]; // voltage, current, temp, humidity, gas, soh
int dataIndex = 0;

// ============= THRESHOLDS FOR 12V 1.3Ah BATTERY =============
// Voltage thresholds (12V battery: 10.5V discharged, 14.4V charging max)
const float VOLTAGE_HIGH = 14.4;      // High voltage cutoff (charging max)
const float VOLTAGE_LOW = 10.5;       // Low voltage cutoff (discharged)
const float VOLTAGE_CRITICAL_LOW = 10.0; // Critical low voltage
const float VOLTAGE_NORMAL = 12.6;    // Normal voltage

// Current thresholds - MONITORING ONLY (no cutoff)
const float CURRENT_HIGH = 0.8;       // High current warning threshold
const float CURRENT_CRITICAL = 1.0;   // Critical current warning
const float CURRENT_CHARGE_MAX = 0.65; // Max charge current (0.5C)
const float CURRENT_DISCHARGE_MAX = 1.3; // Max discharge current (1C)

// Temperature thresholds
const float TEMP_HIGH = 45.0;         // High temperature cutoff
const float TEMP_CRITICAL = 50.0;     // Critical temperature cutoff
const float TEMP_WARNING = 40.0;      // Warning temperature

// Humidity thresholds
const float HUMIDITY_HIGH = 85.0;     // High humidity alert
const float HUMIDITY_LOW = 20.0;      // Low humidity alert
const float HUMIDITY_IDEAL_MIN = 30.0;
const float HUMIDITY_IDEAL_MAX = 70.0;

// Gas sensor thresholds (adjust based on your sensor calibration)
const float GAS_NORMAL = 300.0;        // Normal clean air reading
const float GAS_WARNING = 500.0;       // Gas warning threshold
const float GAS_CRITICAL = 800.0;      // Gas critical - relay cutoff
const float GAS_SMOKE_THRESHOLD = 600.0; // Smoke detection
const float GAS_LPG_THRESHOLD = 700.0;   // LPG gas detection

// SOH thresholds
const float SOH_CRITICAL = 70.0;       // Critical SOH threshold
const float SOH_WARNING = 80.0;        // Warning SOH threshold

// Digital Twin Parameters
float predictedVoltage = 0.0;
float predictedCurrent = 0.0;
float predictedSOH = 100.0;

// Chart data arrays
float voltageHistory[20] = {0};
float currentHistory[20] = {0};
float sohHistory[20] = {0};
float tempHistory[20] = {0};
float humidityHistory[20] = {0};
float gasHistory[20] = {0};
float svmPredictionHistory[20] = {0};
int chartIndex = 0;

// Notification system
String notificationMessage = "System started successfully";
String notificationType = "normal"; // normal, warning, alert
unsigned long notificationTime = 0;
const unsigned long NOTIFICATION_DURATION = 10000;

// Function declarations
void handleRoot();
void handleWelcome();
void handleDashboard();
void handleData();
void handleChartData();
void handleAIData();
void handleAlerts();
void handleDownload();
void handleDownloadExcel();
void handleClear();
void handleUpdateSVM();
void handleRelayControl();
void handleMotorControl();
void readSensors();
void runSVMAnalysis();
float predictSVM_SOH(float voltage, float current, float temp, int cycles);
float calculateSVMAnomalyScore();
void updateSVMModel();
void updateDigitalTwin();
void checkAlerts();
void triggerAlert(String type, String message);
void controlMainRelay(bool state);
void controlMotorRelay(bool state);
void addNotification(String message, String type = "normal");
void checkNotificationTimeout();
void updateChartData();
void updateSVMHistory();
void storeHistoricalData();
void saveHistoricalData();
void loadHistoricalData();
float readGasSensor();
String getBatteryStatus();

void setup() {
  Serial.begin(115200);

  // Initialize DHT11
  dht.begin();
  
  // Initialize pins
  pinMode(voltageSensor, INPUT);
  pinMode(currentSensor, INPUT);
  pinMode(gasSensor, INPUT);
  pinMode(buzzer, OUTPUT);
  pinMode(relayMain, OUTPUT);
  pinMode(relayMotor, OUTPUT);

  // Warm up gas sensor
  Serial.println("Warming up gas sensor... (30 seconds)");
  for (int i = 0; i < 30; i++) {
    readGasSensor();   // just to let it stabilize
    delay(1000);
  }
  Serial.println("Gas sensor warm-up complete.");

  // Start with main relay enabled, motor off
  controlMainRelay(true);
  controlMotorRelay(true);
  
  EEPROM.begin(512);
  loadHistoricalData();

  // Connect to WiFi
WiFi.mode(WIFI_STA);
WiFi.begin(ssid, password);

Serial.print("Connecting to WiFi");

unsigned long startAttemptTime = millis();

while (WiFi.status() != WL_CONNECTED || WiFi.localIP() == IPAddress(0,0,0,0)) {
  delay(500);
  Serial.print(".");
  
  // Timeout after 15 sec
  if (millis() - startAttemptTime > 15000) {
    Serial.println("\n❌ Failed to get IP. Restarting...");
    ESP.restart();
  }
}

Serial.println("\n✅ Connected!");
Serial.print("IP Address: ");
Serial.println(WiFi.localIP());

  // Setup server routes
  server.on("/", handleWelcome);
  server.on("/dashboard", handleRoot);
  server.on("/data", handleData);
  server.on("/chartdata", handleChartData);
  server.on("/aidata", handleAIData);
  server.on("/alerts", handleAlerts);
  server.on("/download", handleDownload);
  server.on("/downloadexcel", handleDownloadExcel);
  server.on("/clear", handleClear);
  server.on("/updateSVM", handleUpdateSVM);
  server.on("/relay", handleRelayControl);
  server.on("/Motor", handleMotorControl);

  server.begin();
  Serial.println("HTTP server started");

  addNotification("System initialized - Monitoring 12V 1.3Ah Battery", "normal");
}

void loop() {
  server.handleClient();
  readSensors();
  runSVMAnalysis();
  checkAlerts();
  updateDigitalTwin();
  checkNotificationTimeout();
  updateChartData();
  updateSVMHistory();

  static unsigned long lastStore = 0;
  if (millis() - lastStore > 60000) { // Store every minute
    storeHistoricalData();
    lastStore = millis();
  }
  Serial.println("");
  Serial.println("");
  Serial.println("====================================");
  Serial.println("");
  Serial.println("");

  delay(1000); // Update every second
}

void readSensors() {
  // Read voltage sensor (calibrated for 12V battery)
  int voltRaw = analogRead(voltageSensor);
  voltage = (voltRaw / 4095.0) * 3.3 * 4.84; // Voltage divider ratio
  
  // Read current sensor (ACS712 or similar) - MODIFIED FOR POSITIVE VALUES ONLY
  int raw = analogRead(currentSensor);
  float voltage = (raw * VREF) / ADC_RES;

  // Calculate current
  float rawCurrent = (voltage - ZERO_CURRENT) / SENSITIVITY;

  // Optional: remove noise (dead zone)
  if (abs(rawCurrent) < 0.05) rawCurrent = 0;

  // If you want only magnitude:
  current = abs(rawCurrent);

  
  // For 1.3Ah battery, current should typically be between 0 to 1.3A
  // current is now always positive
  
  // Read DHT11 temperature and humidity
  float tempReading = dht.readTemperature();
  float humReading = dht.readHumidity();
  
  if (!isnan(tempReading)) {
    temperature = tempReading;
  }
  if (!isnan(humReading)) {
    humidity = humReading;
  }
  
  // Read gas sensor
  gasLevel = readGasSensor();

  // Increment cycle counter (every 100 readings = 1 cycle for 1.3Ah battery)
  static int readingCounter = 0;
  readingCounter++;
  if (readingCounter >= 100) {
    batteryCycles++;
    readingCounter = 0;
  }
}

float readGasSensor() {
  int gasRaw = analogRead(gasSensor);
  
  // Better scaling + smoothing
  float gasValue = (gasRaw / 4095.0) * 1000.0;
  
  // Simple low-pass filter to reduce sudden jumps
  static float filteredGas = 300.0;           // start at normal air
  filteredGas = filteredGas * 0.85 + gasValue * 0.15;
  
  return filteredGas;
}



String getBatteryStatus() {
  if (voltage > VOLTAGE_HIGH) return "OVERCHARGING";
  if (voltage > VOLTAGE_NORMAL) return "CHARGING";
  if (voltage > VOLTAGE_LOW) return "NORMAL";
  if (voltage > VOLTAGE_CRITICAL_LOW) return "LOW";
  return "CRITICAL";
}

// ============= SVM ALGORITHM IMPLEMENTATION =============
float predictSVM_SOH(float voltage, float current, float temp, int cycles) {
  // Normalize inputs for 12V battery
  float normVoltage = (voltage - 12.0) / 2.0;
  float normCurrent = current / 1.0; // Normalize for 1.3Ah battery (now always positive)
  float normTemp = (temp - 25.0) / 25.0;
  float normCycles = cycles / 500.0; // Normalize cycles
  
  // Calculate weighted sum
  float weightedSum = 
    svmWeightVector[0] * normVoltage +
    svmWeightVector[1] * normCurrent +
    svmWeightVector[2] * normTemp +
    svmWeightVector[3] * normCycles +
    svmBias;
  
  // Apply sigmoid for probability estimation
  float probability = 1.0 / (1.0 + exp(-weightedSum));
  
  // Calculate SOH with nonlinear degradation
  float baseSOH = 100.0;
  float degradation = 0.0;
  
  if (probability > SVM_HEALTHY_THRESHOLD) {
    degradation = 0.0;
  } else if (probability > SVM_DEGRADATION_THRESHOLD) {
    degradation = (1.0 - probability) * 30.0;
  } else {
    degradation = 30.0 + (SVM_DEGRADATION_THRESHOLD - probability) * 50.0;
  }
  
  // Add cycle-based degradation (0.2% per 100 cycles for 1.3Ah battery)
  float cycleDegradation = cycles * 0.002;
  degradation = constrain(degradation + cycleDegradation, 0, 40);
  
  float predictedSOH = baseSOH - degradation;
  svmConfidenceScore = probability * 100;
  
  return constrain(predictedSOH, 60.0, 100.0);
}

float calculateSVMAnomalyScore() {
  float normVoltage = (voltage - 12.0) / 2.0;
  float normCurrent = current / 1.0; // Now always positive
  float normTemp = (temperature - 25.0) / 25.0;
  float normCycles = batteryCycles / 500.0;
  
  // Check for anomalies in gas and humidity too
  float normGas = gasLevel / 500.0;
  float normHumidity = humidity / 50.0;
  
  float healthyDistance = abs(normVoltage - 0) + abs(normCurrent - 0.5) + // Changed to expect positive current
                          abs(normTemp - 0) + abs(normCycles - 0.5) +
                          abs(normGas - 0.6) + abs(normHumidity - 1.0);
  
  float anomalyScore = constrain(healthyDistance / 6.0, 0, 1);
  return anomalyScore;
}

void updateSVMModel() {
  float predicted = predictSVM_SOH(voltage, current, temperature, batteryCycles);
  float error = soh - predicted;
  
  float normVoltage = (voltage - 12.0) / 2.0;
  float normCurrent = current / 1.0; // Now always positive
  float normTemp = (temperature - 25.0) / 25.0;
  float normCycles = batteryCycles / 500.0;
  
  svmWeightVector[0] += learningRate * error * normVoltage;
  svmWeightVector[1] += learningRate * error * normCurrent;
  svmWeightVector[2] += learningRate * error * normTemp;
  svmWeightVector[3] += learningRate * error * normCycles;
  svmBias += learningRate * error;
  
  // Normalize weights
  float sum = 0;
  for (int i = 0; i < 4; i++) {
    sum += abs(svmWeightVector[i]);
  }
  if (sum > 0) {
    for (int i = 0; i < 4; i++) {
      svmWeightVector[i] /= sum;
    }
  }
}

void runSVMAnalysis() {
  svmPredictedSOH = predictSVM_SOH(voltage, current, temperature, batteryCycles);
  svmAnomalyScore = calculateSVMAnomalyScore();
  
  // Update SOH with SVM prediction
  soh = 0.7 * soh + 0.3 * svmPredictedSOH;
  soh = constrain(soh, 60.0, 100.0);
  
  // Update model periodically
  if (dataIndex % 10 == 0) {
    updateSVMModel();
  }
}

void updateDigitalTwin() {
  Serial.println("DESIGN AND DEVELOPMENT OF A HIGH-VOLTAGE DC POWER FEEDING PROTOTYPE");
  Serial.printf("Voltage: %.2fV (%s), Current: %.3fA, Power: %.2fW\n",
                voltage, getBatteryStatus().c_str(), current, voltage * current);
  Serial.printf("Temp: %.1f°C, Humidity: %.1f%%, Gas: %.0f\n",
                temperature, humidity, gasLevel);
  Serial.printf("SOH: %.1f%%, SVM Confidence: %.1f%%, Cycles: %d\n",
                soh, svmConfidenceScore, batteryCycles);
  
  // Calculate remaining capacity
  float remainingCapacity = (voltage - VOLTAGE_LOW) / (VOLTAGE_NORMAL - VOLTAGE_LOW) * 1.3;
  remainingCapacity = constrain(remainingCapacity, 0, 1.3);
  Serial.printf("Est. Remaining Capacity: %.2f Ah / 1.3 Ah (%.0f%%)\n", 
                remainingCapacity, (remainingCapacity/1.3)*100);
}

void updateChartData() {
  voltageHistory[chartIndex] = voltage;
  currentHistory[chartIndex] = current;
  sohHistory[chartIndex] = soh;
  tempHistory[chartIndex] = temperature;
  humidityHistory[chartIndex] = humidity;
  gasHistory[chartIndex] = gasLevel;
  chartIndex = (chartIndex + 1) % 20;
}

void updateSVMHistory() {
  svmHistoricalSOH[svmIndex] = soh;
  svmIndex = (svmIndex + 1) % 24;
}

void checkAlerts() {
  bool alert = false;
  String alertMessage = "";
  bool cutoffTriggered = false;

  // ===== VOLTAGE CHECKS =====
  // High voltage - cutoff
  if (voltage > VOLTAGE_HIGH) {
    alertMessage = "HIGH VOLTAGE CUTOFF: " + String(voltage) + "V (Max: 14.4V)";
    triggerAlert("HIGH_VOLTAGE_CUTOFF", alertMessage);
    alert = true;
    cutoffTriggered = true;
    addNotification("SAFETY CUTOFF: High voltage detected - System disabled", "alert");
  }
  // Low voltage - cutoff
  else if (voltage < VOLTAGE_LOW) {
    alertMessage = "LOW VOLTAGE CUTOFF: " + String(voltage) + "V (Min: 10.5V)";
    triggerAlert("LOW_VOLTAGE_CUTOFF", alertMessage);
    alert = true;
    cutoffTriggered = true;
    addNotification("SAFETY CUTOFF: Battery discharged - System disabled", "alert");
  }
  // Critical low voltage - immediate cutoff
  else if (voltage < VOLTAGE_CRITICAL_LOW) {
    alertMessage = "CRITICAL LOW VOLTAGE CUTOFF: " + String(voltage) + "V";
    triggerAlert("CRITICAL_LOW_VOLTAGE", alertMessage);
    alert = true;
    cutoffTriggered = true;
    addNotification("EMERGENCY CUTOFF: Critical low voltage - Protect battery", "alert");
  }
  // Low voltage warning (no cutoff)
  else if (voltage < VOLTAGE_NORMAL && voltage > VOLTAGE_LOW) {
    addNotification("WARNING: Voltage low - " + String(voltage) + "V", "warning");
  }

  // ===== CURRENT CHECKS - MONITORING ONLY (NO CUTOFF) =====
  if (current > CURRENT_CRITICAL) {
    alertMessage = "CRITICAL CURRENT: " + String(current) + "A - Monitoring Only";
    triggerAlert("CRITICAL_CURRENT", alertMessage);
    alert = true;
    addNotification("CRITICAL: Very high current detected - " + String(current) + "A", "alert");
  }
  else if (current > CURRENT_HIGH) {
    alertMessage = "HIGH CURRENT: " + String(current) + "A - Monitoring Only";
    triggerAlert("HIGH_CURRENT", alertMessage);
    alert = true;
    addNotification("WARNING: High current - " + String(current) + "A", "warning");
  }
  
  // Check charge/discharge specific currents (now using positive values)
  if (current > CURRENT_CHARGE_MAX && current <= CURRENT_HIGH) {
    addNotification("INFO: Charge current above ideal - " + String(current) + "A", "warning");
  }

  // ===== TEMPERATURE CHECKS =====
  // Critical temperature - cutoff
  if (temperature > TEMP_CRITICAL) {
    alertMessage = "CRITICAL TEMP CUTOFF: " + String(temperature) + "°C";
    triggerAlert("CRITICAL_TEMP", alertMessage);
    alert = true;
    controlMainRelay(false);
    controlMotorRelay(false);
    addNotification("SAFETY CUTOFF: Critical temperature - System disabled", "alert");
  }
  // High temperature - cutoff
  else if (temperature > TEMP_HIGH) {
    alertMessage = "HIGH TEMP CUTOFF: " + String(temperature) + "°C";
    triggerAlert("HIGH_TEMP_CUTOFF", alertMessage);
    alert = true;
    controlMainRelay(false);
    controlMotorRelay(false);
    addNotification("SAFETY CUTOFF: High temperature detected", "alert");
  }
  // Temperature warning
  else if (temperature > TEMP_WARNING) {
    addNotification("WARNING: Temperature high - " + String(temperature) + "°C", "warning");
  }

  // ===== HUMIDITY CHECKS (Alerts only, no cutoff) =====
  if (humidity > HUMIDITY_HIGH) {
    addNotification("ALERT: High humidity - " + String(humidity) + "%", "warning");
  }
  else if (humidity < HUMIDITY_LOW) {
    addNotification("ALERT: Low humidity - " + String(humidity) + "%", "warning");
  }
  else if (humidity < HUMIDITY_IDEAL_MIN || humidity > HUMIDITY_IDEAL_MAX) {
    addNotification("WARNING: Humidity out of ideal range - " + String(humidity) + "%", "warning");
  }

  // ===== GAS SENSOR CHECKS =====
  // Critical gas - cutoff
if (gasLevel > GAS_CRITICAL) {
  alertMessage = "GAS LEAK CUTOFF: Gas level " + String(gasLevel);
  triggerAlert("GAS_CRITICAL", alertMessage);

  controlMainRelay(false);
  controlMotorRelay(false);

  // gasCutoffLatch = true;  // 🔥 latch ON

  addNotification("EMERGENCY CUTOFF: Gas leak detected - System disabled", "alert");
}
  // Gas warning
  else if (gasLevel > GAS_WARNING) {
    alertMessage = "GAS WARNING: Level " + String(gasLevel);
    triggerAlert("GAS_WARNING", alertMessage);
    alert = true;
    addNotification("WARNING: Gas detected - Level " + String(gasLevel), "warning");
  }
  
  // Specific gas detection
  if (gasLevel > GAS_SMOKE_THRESHOLD) {
    addNotification("SMOKE DETECTED: Level " + String(gasLevel), "warning");
  }
  if (gasLevel > GAS_LPG_THRESHOLD) {
    addNotification("LPG GAS DETECTED: Level " + String(gasLevel), "alert");
  }

  // ===== SOH CHECKS =====
  if (soh < SOH_CRITICAL) {
    addNotification("CRITICAL: Battery health " + String(soh) + "% - Replace soon", "alert");
  }
  else if (soh < SOH_WARNING) {
    addNotification("WARNING: Battery health " + String(soh) + "%", "warning");
  }

  // SVM anomaly detection
  if (svmAnomalyScore > 0.7) {
    addNotification("SVM DETECTION: Abnormal pattern detected", "warning");
  }

  // Control relay based on cutoff conditions (voltage, temp, gas only - current removed)
  if (cutoffTriggered && systemEnabled) {
    controlMainRelay(false);
  }

  // Activate buzzer for alerts
  digitalWrite(buzzer, alert ? HIGH : LOW);
}

void triggerAlert(String type, String message) {
  Serial.println("ALERT: " + type + " - " + message);
}

void controlMainRelay(bool state) {
  digitalWrite(relayMain, state ? HIGH : LOW);
  systemEnabled = state;
  Serial.println("Main Relay " + String(state ? "ENABLED" : "DISABLED"));
}


void controlMotorRelay(bool state) {
  digitalWrite(relayMotor, state ? HIGH : LOW);
  MotorState = state;
  Serial.println("Motor Relay " + String(state ? "ON" : "OFF"));
}

void addNotification(String message, String type) {
  notificationMessage = message;
  notificationType = type;
  notificationTime = millis();
  Serial.println("NOTIFICATION: [" + type + "] " + message);
}

void checkNotificationTimeout() {
  if (millis() - notificationTime > NOTIFICATION_DURATION) {
    notificationMessage = "System monitoring 12V 1.3Ah battery";
    notificationType = "normal";
  }
}

void storeHistoricalData() {
  historicalData[dataIndex][0] = voltage;
  historicalData[dataIndex][1] = current;
  historicalData[dataIndex][2] = temperature;
  historicalData[dataIndex][3] = humidity;
  historicalData[dataIndex][4] = gasLevel;
  historicalData[dataIndex][5] = soh;

  dataIndex = (dataIndex + 1) % 100;

  if (dataIndex % 10 == 0) {
    saveHistoricalData();
  }
}

void saveHistoricalData() {
  for (int i = 0; i < 100; i++) {
    EEPROM.put(4 + i * 24, historicalData[i][0]);
    EEPROM.put(8 + i * 24, historicalData[i][1]);
    EEPROM.put(12 + i * 24, historicalData[i][2]);
    EEPROM.put(16 + i * 24, historicalData[i][3]);
    EEPROM.put(20 + i * 24, historicalData[i][4]);
    EEPROM.put(24 + i * 24, historicalData[i][5]);
  }
  EEPROM.commit();
}

void loadHistoricalData() {
  for (int i = 0; i < 100; i++) {
    EEPROM.get(4 + i * 24, historicalData[i][0]);
    EEPROM.get(8 + i * 24, historicalData[i][1]);
    EEPROM.get(12 + i * 24, historicalData[i][2]);
    EEPROM.get(16 + i * 24, historicalData[i][3]);
    EEPROM.get(20 + i * 24, historicalData[i][4]);
    EEPROM.get(24 + i * 24, historicalData[i][5]);
  }
}

// ============= WEB HANDLERS =============

void handleWelcome() {
  String html = R"=====(
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DESIGN AND DEVELOPMENT OF A HIGH-VOLTAGE DC POWER FEEDING PROTOTYPE - SVM</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
            background: #0a0a0a;
            color: #fff; 
            min-height: 100vh; 
            overflow-x: hidden;
            position: relative;
        }
        body::before {
            content: '';
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: radial-gradient(circle at 20% 50%, rgba(255, 0, 0, 0.15) 0%, transparent 50%),
                        radial-gradient(circle at 80% 80%, rgba(255, 0, 0, 0.1) 0%, transparent 50%);
            pointer-events: none;
            z-index: -1;
        }
        .notification-bar { 
            position: fixed; 
            top: 0; 
            left: 0; 
            right: 0; 
            padding: 15px; 
            text-align: center; 
            font-weight: bold; 
            z-index: 1000; 
            box-shadow: 0 2px 20px rgba(255, 0, 0, 0.3); 
            animation: slideDown 0.5s ease-out;
            border-bottom: 2px solid #ff0000;
        }
        .notification-normal { background: linear-gradient(90deg, #1a1a1a, #2a2a2a); color: #ff4444; }
        .notification-warning { background: linear-gradient(90deg, #2a1a1a, #3a2a2a); color: #ff8888; }
        .notification-alert { background: linear-gradient(90deg, #4a0000, #6a0000); color: #ffffff; animation: pulse 1s infinite; }
        .welcome-container { max-width: 1200px; margin: 0 auto; padding: 80px 20px 40px; text-align: center; }
        .header { margin-bottom: 60px; }
        .logo { 
            font-size: 5rem; 
            margin-bottom: 20px; 
            animation: float 3s ease-in-out infinite;
            text-shadow: 0 0 30px #ff0000;
            color: #ff3333;
        }
        h1 { 
            font-size: 2.5rem; 
            margin-bottom: 20px; 
            background: linear-gradient(45deg, #ff0000, #660000); 
            -webkit-background-clip: text; 
            -webkit-text-fill-color: transparent; 
            text-shadow: 0 5px 15px rgba(255, 0, 0, 0.3);
            letter-spacing: 2px;
        }
        .battery-badge { 
            background: linear-gradient(45deg, #8b0000, #4a0000); 
            color: white; 
            padding: 10px 25px; 
            border-radius: 30px; 
            display: inline-block; 
            margin: 10px; 
            font-size: 1.2rem;
            font-weight: bold;
            border: 1px solid #ff0000;
            box-shadow: 0 0 20px rgba(255, 0, 0, 0.5);
            text-transform: uppercase;
            letter-spacing: 2px;
        }
        .subtitle { 
            font-size: 1.3rem; 
            color: #ff8888; 
            margin-bottom: 40px; 
            font-weight: 300;
            text-shadow: 0 2px 5px rgba(255, 0, 0, 0.3);
        }
        .features-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 30px; margin: 60px 0; }
        .feature-card { 
            background: rgba(20, 20, 20, 0.9); 
            backdrop-filter: blur(10px); 
            border-radius: 20px; 
            padding: 30px; 
            text-align: center; 
            transition: transform 0.3s ease; 
            border: 1px solid #8b0000;
            box-shadow: 0 10px 30px rgba(255, 0, 0, 0.2);
        }
        .feature-card:hover { 
            transform: translateY(-10px); 
            box-shadow: 0 20px 40px rgba(255, 0, 0, 0.4);
            border-color: #ff0000;
        }
        .feature-icon { 
            font-size: 3rem; 
            margin-bottom: 20px; 
            color: #ff4444;
            filter: drop-shadow(0 0 10px rgba(255, 0, 0, 0.5));
        }
        .feature-card h3 { 
            font-size: 1.3rem; 
            margin-bottom: 15px; 
            color: #ff6666;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .feature-card p { color: #aaa; line-height: 1.6; }
        .cta-button { 
            display: inline-block; 
            padding: 15px 40px; 
            font-size: 1.2rem; 
            text-decoration: none; 
            background: linear-gradient(45deg, #8b0000, #4a0000); 
            color: white; 
            border-radius: 50px; 
            transition: all 0.3s ease; 
            margin: 20px; 
            border: 1px solid #ff0000;
            cursor: pointer; 
            box-shadow: 0 10px 20px rgba(255, 0, 0, 0.3);
            font-weight: bold;
            letter-spacing: 1px;
        }
        .cta-button:hover { 
            transform: scale(1.05); 
            box-shadow: 0 15px 30px rgba(255, 0, 0, 0.5);
        }
        .Motor-button { background: linear-gradient(45deg, #660000, #330000); border-color: #ff6666; }
        .battery-specs { 
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 20px;
            margin: 40px 0;
        }
        .spec-card {
            background: rgba(0, 0, 0, 0.5);
            padding: 20px;
            border-radius: 15px;
            border-left: 3px solid #ff0000;
            text-align: left;
        }
        .spec-label {
            color: #888;
            font-size: 0.9rem;
            text-transform: uppercase;
        }
        .spec-value {
            color: #ff4444;
            font-size: 1.8rem;
            font-weight: bold;
        }
        .spec-unit { color: #666; font-size: 1rem; }
        @keyframes float { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-20px); } }
        @keyframes slideDown { from { transform: translateY(-100%); } to { transform: translateY(0); } }
        @keyframes pulse { 0% { opacity: 1; } 50% { opacity: 0.8; } 100% { opacity: 1; } }
        .threshold-table {
            width: 100%;
            margin: 30px 0;
            border-collapse: collapse;
            background: rgba(0, 0, 0, 0.3);
            border-radius: 10px;
            overflow: hidden;
        }
        .threshold-table th {
            background: #8b0000;
            color: white;
            padding: 12px;
            text-transform: uppercase;
        }
        .threshold-table td {
            padding: 10px;
            border-bottom: 1px solid #330000;
            color: #ddd;
            text-align: left;
        }
        .threshold-table tr:hover { background: rgba(139, 0, 0, 0.3); }
    </style>
</head>
<body>
    <div id="notificationBar" class="notification-bar notification-normal">Loading system status...</div>
    <div class="welcome-container">
        <div class="header">
            <div class="logo">⚡</div>
            <h1>DESIGN AND DEVELOPMENT OF A HIGH-VOLTAGE DC POWER FEEDING PROTOTYPE</h1>
            <span class="battery-badge">⚡ SVM-PROTECTED ⚡</span>
            <p class="subtitle">Multi-Sensor Protection: Voltage, Current (Monitor Only), Gas, Temp, Humidity</p>
            
            <div class="battery-specs">
                <div class="spec-card">
                    <div class="spec-label">Battery Type</div>
                    <div class="spec-value">12V 1.3Ah <span class="spec-unit">Sealed Lead Acid</span></div>
                </div>
                <div class="spec-card">
                    <div class="spec-label">Protections</div>
                    <div class="spec-value">6<span class="spec-unit"> Sensors</span></div>
                </div>
                <div class="spec-card">
                    <div class="spec-label">Cutoff Triggers</div>
                    <div class="spec-value">4<span class="spec-unit"> (Current Monitor Only)</span></div>
                </div>
                <div class="spec-card">
                    <div class="spec-label">AI Core</div>
                    <div class="spec-value">SVM<span class="spec-unit"> Prognostics</span></div>
                </div>
            </div>

            <a href="/dashboard" class="cta-button pulse">🚀 LAUNCH DASHBOARD</a>
            <button class="cta-button" onclick="toggleRelay()" id="relayButton">🔴 EMERGENCY STOP</button>
            <button class="cta-button Motor-button" onclick="toggleMotor()" id="MotorButton">💡 TOGGLE Motor</button>
        </div>
        
        <h2 style="color: #ff6666; margin: 40px 0 20px;">⚡ SAFETY THRESHOLDS ⚡</h2>
        
        <table class="threshold-table">
            <tr><th>Parameter</th><th>Normal Range</th><th>Warning</th><th>Cutoff</th><th>Action</th></tr>
            <tr><td>Voltage</td><td>11.0V - 13.8V</td><td>< 11.0V or > 13.8V</td><td>< 10.5V or > 14.4V</td><td>Cutoff + Alert</td></tr>
            <tr><td>Current</td><td>< 0.65A</td><td>> 0.8A</td><td>> 1.0A</td><td>Monitor Only</td></tr>
            <tr><td>Temperature</td><td>20°C - 35°C</td><td>> 40°C</td><td>> 45°C</td><td>Cutoff + Alert</td></tr>
            <tr><td>Gas Level</td><td>< 300</td><td>> 500</td><td>> 800</td><td>Cutoff + Alert</td></tr>
            <tr><td>Humidity</td><td>30% - 70%</td><td>< 20% or > 85%</td><td>-</td><td>Alert Only</td></tr>
        </table>

        <div class="features-grid">
            <div class="feature-card"><div class="feature-icon">⚡</div><h3>VOLTAGE PROTECTION</h3><p>High voltage (14.4V) and low voltage (10.5V) automatic cutoff to protect 1.3Ah battery</p></div>
            <div class="feature-card"><div class="feature-icon">💧</div><h3>GAS DETECTION</h3><p>MQ-2 sensor monitors for smoke/LPG - automatic cutoff at critical levels (800+)</p></div>
            <div class="feature-card"><div class="feature-icon">🌡️</div><h3>TEMP PROTECTION</h3><p>DHT11 temperature monitoring with cutoff at 45°C, critical at 50°C</p></div>
            <div class="feature-card"><div class="feature-icon">💨</div><h3>CURRENT MONITOR</h3><p>0.65A ideal charge, warnings at >0.8A and >1.0A - No cutoff, only monitoring</p></div>
            <div class="feature-card"><div class="feature-icon">💧</div><h3>HUMIDITY ALERT</h3><p>Low/high humidity alerts to prevent corrosion and ensure safety</p></div>
            <div class="feature-card"><div class="feature-icon">🤖</div><h3>SVM ANALYTICS</h3><p>AI-powered anomaly detection and battery health prediction</p></div>
        </div>
        
        <div class="footer" style="margin-top: 60px; color: #666; border-top: 1px solid #330000; padding-top: 30px;">
            <p>© 2024 12V 1.3Ah Battery Protection System | SVM-Powered</p>
            <p>IP Address: )=====";
  html += WiFi.localIP().toString();
  html += R"=====( | Current Monitoring Only - No Cutoff</p>
        </div>
    </div>
    
    <script>
        async function toggleRelay() {
            try { await fetch('/relay?toggle=1'); updateStatus(); } 
            catch (error) { console.error('Error:', error); }
        }
        
        async function toggleMotor() {
            try { await fetch('/Motor?toggle=1'); updateStatus(); } 
            catch (error) { console.error('Error:', error); }
        }
        
        async function updateStatus() {
            try {
                const response = await fetch('/data');
                const data = await response.json();
                const bar = document.getElementById('notificationBar');
                
                if (data.notificationType === 'alert') {
                    bar.className = 'notification-bar notification-alert';
                } else if (data.notificationType === 'warning') {
                    bar.className = 'notification-bar notification-warning';
                } else {
                    bar.className = 'notification-bar notification-normal';
                }
                bar.textContent = data.notification;
            } catch (error) {}
        }
        
        setInterval(updateStatus, 2000);
    </script>
</body>
</html>
)=====";
  server.send(200, "text/html", html);
}

void handleRoot() {
  String html = R"=====(
<!DOCTYPE html>
<html>
<head>
    <title>DESIGN AND DEVELOPMENT OF A HIGH-VOLTAGE DC POWER FEEDING PROTOTYPE Dashboard</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', Arial, sans-serif; 
            margin: 0; 
            padding: 20px; 
            background: #0a0a0a;
            color: #fff;
            min-height: 100vh;
        }
        body::before {
            content: '';
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: radial-gradient(circle at 30% 40%, rgba(255, 0, 0, 0.15) 0%, transparent 50%);
            pointer-events: none;
            z-index: -1;
        }
        .container { 
            max-width: 1400px; 
            margin: 0 auto; 
            background: rgba(20, 20, 20, 0.95); 
            border-radius: 20px; 
            padding: 30px; 
            box-shadow: 0 10px 40px rgba(255, 0, 0, 0.3);
            border: 1px solid #8b0000;
        }
        .header { 
            text-align: center; 
            background: linear-gradient(135deg, #1a1a1a, #2a0000); 
            color: #ff6666; 
            padding: 30px; 
            border-radius: 15px; 
            margin-bottom: 30px;
            border: 1px solid #8b0000;
        }
        .battery-spec { 
            background: linear-gradient(135deg, #8b0000, #4a0000); 
            padding: 10px; 
            border-radius: 5px; 
            margin-top: 10px; 
            font-size: 1.1rem;
            color: white;
        }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(350px, 1fr)); gap: 25px; }
        .card { 
            background: rgba(30, 30, 30, 0.9); 
            padding: 25px; 
            margin: 15px 0; 
            border-radius: 15px; 
            box-shadow: 0 4px 15px rgba(255, 0, 0, 0.2); 
            border-left: 4px solid #ff0000;
            border: 1px solid #8b0000;
        }
        .metric-value { 
            font-size: 32px; 
            font-weight: bold; 
            color: #ff4444;
            text-shadow: 0 0 15px rgba(255, 0, 0, 0.5);
        }
        .status-badge {
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-weight: bold;
            margin: 5px;
        }
        .status-good { background: #004d00; color: #00ff00; border: 1px solid #00ff00; }
        .status-warning { background: #664d00; color: #ffaa00; border: 1px solid #ffaa00; }
        .status-danger { background: #660000; color: #ff0000; border: 1px solid #ff0000; animation: pulse 1s infinite; }
        button { 
            background: #8b0000; 
            color: white; 
            border: none; 
            padding: 12px 25px; 
            border-radius: 8px; 
            cursor: pointer; 
            margin: 8px; 
            font-size: 14px;
            font-weight: bold;
            border: 1px solid #ff0000;
            transition: all 0.3s ease;
        }
        button:hover { 
            background: #a00000; 
            transform: scale(1.05);
            box-shadow: 0 0 20px rgba(255, 0, 0, 0.5);
        }
        .Motor-button { background: #660000; border-color: #ff6666; }
        .notification-bar { 
            padding: 15px; 
            border-radius: 10px; 
            margin: 15px 0; 
            text-align: center; 
            font-weight: bold;
            border: 1px solid;
        }
        .notification-normal { background: #1a1a1a; color: #ff4444; border-color: #ff0000; }
        .notification-warning { background: #2a1a1a; color: #ff8888; border-color: #ff6666; }
        .notification-alert { background: #4a0000; color: white; border-color: #ff0000; animation: pulse 1s infinite; }
        .chart-container { position: relative; height: 300px; width: 100%; margin: 20px 0; }
        .sensor-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 15px;
            margin: 20px 0;
        }
        .sensor-box {
            background: rgba(0, 0, 0, 0.5);
            padding: 15px;
            border-radius: 10px;
            border-left: 3px solid #ff0000;
            text-align: center;
        }
        .sensor-label {
            color: #888;
            font-size: 0.9rem;
            text-transform: uppercase;
        }
        .sensor-reading {
            color: #ff4444;
            font-size: 1.8rem;
            font-weight: bold;
        }
        .sensor-unit { color: #666; font-size: 0.9rem; }
        .alert { 
            color: #ff6666; 
            background: rgba(139, 0, 0, 0.3); 
            padding: 10px; 
            border-radius: 5px; 
            margin: 5px 0; 
            border-left: 4px solid #ff0000;
        }
        @keyframes pulse { 0% { opacity: 1; } 50% { opacity: 0.7; } 100% { opacity: 1; } }
    </style>
</head>
<body>
    <div class="container">
        <button onclick="window.location.href='/'" style="background: #2a2a2a;">← BACK</button>
        <div class="header">
            <h1>⚡ DESIGN AND DEVELOPMENT OF A HIGH-VOLTAGE DC POWER FEEDING PROTOTYPE ⚡</h1>
            <div class="battery-spec">Multi-Sensor Protection | Current Monitoring Only (No Cutoff) | SVM AI Core</div>
        </div>
        
        <div id="notificationBar" class="notification-bar notification-normal">Loading...</div>
        
        <div class="grid">
            <div class="card">
                <h3>🔌 RELAY CONTROL</h3>
                <p>Main Power: <span id="systemStatus">Loading...</span></p>
                <p>Motor: <span id="MotorStatus">Loading...</span></p>
                <button id="relayButton" onclick="toggleRelay()">🔴 EMERGENCY STOP</button>
                <button id="MotorButton" class="Motor-button" onclick="toggleMotor()">💡 TOGGLE Motor</button>
            </div>
            
            <div class="card">
                <h3>🔋 BATTERY STATUS</h3>
                <div id="batteryStatus">Loading...</div>
                <p>Status: <span id="batteryState" class="status-good">NORMAL</span></p>
            </div>
        </div>

        <div class="sensor-grid">
            <div class="sensor-box">
                <div class="sensor-label">Voltage</div>
                <div class="sensor-reading" id="voltage">0.00</div>
                <div class="sensor-unit">V</div>
            </div>
            <div class="sensor-box">
                <div class="sensor-label">Current</div>
                <div class="sensor-reading" id="current">0.000</div>
                <div class="sensor-unit">A</div>
            </div>
            <div class="sensor-box">
                <div class="sensor-label">Power</div>
                <div class="sensor-reading" id="power">0.00</div>
                <div class="sensor-unit">W</div>
            </div>
            <div class="sensor-box">
                <div class="sensor-label">Temperature</div>
                <div class="sensor-reading" id="temperature">0.0</div>
                <div class="sensor-unit">°C</div>
            </div>
            <div class="sensor-box">
                <div class="sensor-label">Humidity</div>
                <div class="sensor-reading" id="humidity">0.0</div>
                <div class="sensor-unit">%</div>
            </div>
            <div class="sensor-box">
                <div class="sensor-label">Gas Level</div>
                <div class="sensor-reading" id="gas">0</div>
                <div class="sensor-unit">ppm</div>
            </div>
        </div>

        <div class="grid">
            <div class="card">
                <h3>📈 VOLTAGE & CURRENT</h3>
                <div class="chart-container"><canvas id="voltageChart"></canvas></div>
            </div>
            <div class="card">
                <h3>🌡️ TEMP, HUMIDITY & GAS</h3>
                <div class="chart-container"><canvas id="envChart"></canvas></div>
            </div>
        </div>

        <div class="card">
            <h3>⚠️ ACTIVE ALERTS</h3>
            <div id="alerts">No active alerts</div>
        </div>

        <div class="card">
            <h3>📋 SYSTEM INFO</h3>
            <p>SOH: <span id="soh">100%</span> | SVM Confidence: <span id="svmConf">95%</span></p>
            <p>Battery Cycles: <span id="cycles">0</span> | Remaining: <span id="remaining">1.30</span> Ah</p>
            <button onclick="downloadData()">📥 DOWNLOAD CSV</button>
            <button onclick="refreshData()">🔄 REFRESH</button>
        </div>
    </div>

    <script>
        let voltageChart, envChart;
        
        async function updateData() {
            try {
                const response = await fetch('/data');
                const data = await response.json();
                
                // Update notification
                const bar = document.getElementById('notificationBar');
                bar.className = 'notification-bar notification-' + data.notificationType;
                bar.textContent = data.notification;
                
                // Update relay status
                document.getElementById('systemStatus').innerHTML = data.systemEnabled ? 
                    '<span style="color: #ff4444;">ENABLED</span>' : 
                    '<span style="color: #666;">DISABLED</span>';
                document.getElementById('MotorStatus').innerHTML = data.MotorState ? 
                    '<span style="color: #ffaa00;">ON</span>' : 
                    '<span style="color: #444;">OFF</span>';
                
                document.getElementById('relayButton').textContent = data.systemEnabled ? 
                    '🔴 EMERGENCY STOP' : '🟢 ENABLE SYSTEM';
                
                // Update sensors - current now always positive
                document.getElementById('voltage').textContent = data.voltage.toFixed(2);
                document.getElementById('current').textContent = data.current.toFixed(3);
                document.getElementById('power').textContent = (data.voltage * data.current).toFixed(2);
                document.getElementById('temperature').textContent = data.temperature.toFixed(1);
                document.getElementById('humidity').textContent = data.humidity.toFixed(1);
                document.getElementById('gas').textContent = Math.round(data.gasLevel);
                
                // Update battery status
                const batteryState = document.getElementById('batteryState');
                if (data.voltage > 14.4 || data.voltage < 10.5 || data.temperature > 45 || data.gasLevel > 800) {
                    batteryState.className = 'status-danger';
                    batteryState.textContent = 'CRITICAL - CUTOFF';
                } else if (data.voltage < 11 || data.voltage > 13.8 || data.temperature > 40 || data.gasLevel > 500 || data.current > 0.8) {
                    batteryState.className = 'status-warning';
                    batteryState.textContent = 'WARNING';
                } else {
                    batteryState.className = 'status-good';
                    batteryState.textContent = 'NORMAL';
                }
                
                // Update battery info
                document.getElementById('batteryStatus').innerHTML = `
                    Voltage: ${data.voltage.toFixed(2)}V / 12.6V<br>
                    Current: ${data.current.toFixed(3)}A<br>
                    Capacity: ${((data.voltage - 10.5) / 2.1 * 100).toFixed(0)}%
                `;
                
                document.getElementById('soh').textContent = data.soh.toFixed(1) + '%';
                document.getElementById('svmConf').textContent = data.svmConfidence.toFixed(1) + '%';
                document.getElementById('cycles').textContent = data.batteryCycles;
                
                const remainingAh = Math.max(0, (data.voltage - 10.5) / 2.1 * 1.3);
                document.getElementById('remaining').textContent = remainingAh.toFixed(2);
                
                // Update alerts - current warnings only (no cutoff mention)
                let alerts = '';
                if (data.voltage > 14.4) alerts += '<div class="alert">⚡ HIGH VOLTAGE CUTOFF: ' + data.voltage + 'V</div>';
                if (data.voltage < 10.5) alerts += '<div class="alert">⚡ LOW VOLTAGE CUTOFF: ' + data.voltage + 'V</div>';
                if (data.current > 1.0) alerts += '<div class="alert">💨 CRITICAL CURRENT: ' + data.current + 'A (Monitor Only)</div>';
                else if (data.current > 0.8) alerts += '<div class="alert">💨 HIGH CURRENT: ' + data.current + 'A (Monitor Only)</div>';
                if (data.temperature > 45) alerts += '<div class="alert">🌡️ HIGH TEMP CUTOFF: ' + data.temperature + '°C</div>';
                if (data.gasLevel > 800) alerts += '<div class="alert">💧 GAS LEAK CUTOFF: ' + data.gasLevel + '</div>';
                if (data.humidity > 85) alerts += '<div class="alert">💧 HIGH HUMIDITY: ' + data.humidity + '%</div>';
                if (data.humidity < 20) alerts += '<div class="alert">💧 LOW HUMIDITY: ' + data.humidity + '%</div>';
                document.getElementById('alerts').innerHTML = alerts || '✅ All systems normal';
                
                // Update charts
                await updateCharts();
                
            } catch (error) {
                console.error('Error:', error);
            }
        }
        
        async function updateCharts() {
            try {
                const response = await fetch('/chartdata');
                const data = await response.json();
                
                // Voltage/Current chart
                if (voltageChart) voltageChart.destroy();
                voltageChart = new Chart(document.getElementById('voltageChart'), {
                    type: 'line',
                    data: {
                        labels: data.timestamps,
                        datasets: [
                            { label: 'Voltage (V)', data: data.voltages, borderColor: '#ff4444', yAxisID: 'y' },
                            { label: 'Current (A)', data: data.currents, borderColor: '#ffaa00', yAxisID: 'y1' }
                        ]
                    },
                    options: {
                        responsive: true,
                        scales: {
                            y: { type: 'linear', position: 'left', min: 9, max: 15, grid: { color: '#330000' } },
                            y1: { type: 'linear', position: 'right', min: 0, max: 1.5, grid: { drawOnChartArea: false } }
                        },
                        plugins: { legend: { labels: { color: '#aaa' } } }
                    }
                });
                
                // Environment chart
                if (envChart) envChart.destroy();
                envChart = new Chart(document.getElementById('envChart'), {
                    type: 'line',
                    data: {
                        labels: data.timestamps,
                        datasets: [
                            { label: 'Temperature (°C)', data: data.temps, borderColor: '#ff6666', yAxisID: 'y' },
                            { label: 'Humidity (%)', data: data.humidities, borderColor: '#44aaff', yAxisID: 'y1' },
                            { label: 'Gas', data: data.gases, borderColor: '#ffaa00', yAxisID: 'y2' }
                        ]
                    },
                    options: {
                        responsive: true,
                        scales: {
                            y: { type: 'linear', position: 'left', min: 0, max: 60, grid: { color: '#330000' } },
                            y1: { type: 'linear', position: 'right', min: 0, max: 100, grid: { drawOnChartArea: false } },
                            y2: { type: 'linear', position: 'right', min: 0, max: 1000, grid: { drawOnChartArea: false } }
                        },
                        plugins: { legend: { labels: { color: '#aaa' } } }
                    }
                });
                
            } catch (error) {
                console.error('Chart error:', error);
            }
        }
        
        async function toggleRelay() {
            try { await fetch('/relay?toggle=1'); updateData(); } 
            catch (error) { console.error('Error:', error); }
        }
        
        async function toggleMotor() {
            try { await fetch('/Motor?toggle=1'); updateData(); } 
            catch (error) { console.error('Error:', error); }
        }
        
        async function downloadData() {
            try {
                const response = await fetch('/download');
                const blob = await response.blob();
                const url = window.URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'battery_data.csv';
                a.click();
            } catch (error) { console.error('Download error:', error); }
        }
        
        function refreshData() { updateData(); }
        
        setInterval(updateData, 2000);
        updateData();
    </script>
</body>
</html>
)=====";
  server.send(200, "text/html", html);
}

void handleData() {
  StaticJsonDocument<800> doc;
  doc["voltage"] = voltage;
  doc["current"] = current;
  doc["temperature"] = temperature;
  doc["humidity"] = humidity;
  doc["gasLevel"] = gasLevel;
  doc["soh"] = soh;
  doc["systemEnabled"] = systemEnabled;
  doc["MotorState"] = MotorState;
  doc["svmPredictedSOH"] = svmPredictedSOH;
  doc["svmConfidence"] = svmConfidenceScore;
  doc["svmAnomalyScore"] = svmAnomalyScore;
  doc["batteryCycles"] = batteryCycles;
  doc["notification"] = notificationMessage;
  doc["notificationType"] = notificationType;
  
  String response;
  serializeJson(doc, response);
  server.send(200, "application/json", response);
}

void handleChartData() {
  StaticJsonDocument<1500> doc;
  JsonArray voltages = doc.createNestedArray("voltages");
  JsonArray currents = doc.createNestedArray("currents");
  JsonArray sohs = doc.createNestedArray("sohs");
  JsonArray temps = doc.createNestedArray("temps");
  JsonArray humidities = doc.createNestedArray("humidities");
  JsonArray gases = doc.createNestedArray("gases");
  JsonArray timestamps = doc.createNestedArray("timestamps");
  
  for (int i = 0; i < 20; i++) {
    int idx = (chartIndex + i) % 20;
    voltages.add(voltageHistory[idx]);
    currents.add(currentHistory[idx]);
    sohs.add(sohHistory[idx]);
    temps.add(tempHistory[idx]);
    humidities.add(humidityHistory[idx]);
    gases.add(gasHistory[idx]);
    timestamps.add(String(i * 5) + "s");
  }
  
  String response;
  serializeJson(doc, response);
  server.send(200, "application/json", response);
}

void handleAIData() {
  StaticJsonDocument<500> doc;
  doc["svmAnomalyScore"] = svmAnomalyScore * 100;
  doc["currentSOH"] = soh;
  doc["svmConfidence"] = svmConfidenceScore;
  doc["svmPredictedSOH"] = svmPredictedSOH;
  doc["batteryCycles"] = batteryCycles;
  doc["gasLevel"] = gasLevel;
  doc["humidity"] = humidity;
  
  String response;
  serializeJson(doc, response);
  server.send(200, "application/json", response);
}

void handleRelayControl() {
  if (server.hasArg("toggle")) {
    controlMainRelay(!systemEnabled);
  }
  server.send(200, "text/plain", "Main Relay " + String(systemEnabled ? "ENABLED" : "DISABLED"));
}

void handleMotorControl() {
  if (server.hasArg("toggle")) {
    controlMotorRelay(!MotorState);
  }
  server.send(200, "text/plain", "Motor " + String(MotorState ? "ON" : "OFF"));
}

void handleDownload() {
  String csv = "Timestamp,Voltage(V),Current(A),Temperature(°C),Humidity(%),GasLevel,SOH(%),Cycles\n";
  for (int i = 0; i < 100; i++) {
    if (historicalData[i][5] > 0) {
      csv += String(millis()/1000 - i*60) + ",";
      csv += String(historicalData[i][0]) + ",";
      csv += String(historicalData[i][1]) + ",";
      csv += String(historicalData[i][2]) + ",";
      csv += String(historicalData[i][3]) + ",";
      csv += String(historicalData[i][4]) + ",";
      csv += String(historicalData[i][5]) + ",";
      csv += String(batteryCycles) + "\n";
    }
  }
  server.send(200, "text/csv", csv);
}

void handleDownloadExcel() {
  String html = R"(<html><head><meta charset='utf-8'><style>
    body { font-family: Arial; background: #0a0a0a; color: #fff; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border: 1px solid #8b0000; padding: 8px; text-align: left; }
    th { background: #8b0000; color: white; }
    h1 { color: #ff6666; }
  </style></head><body>
    <h1>12V 1.3Ah Battery Report</h1>
    <h3>Generated: )" + String(millis()/1000) + R"(</h3>
    
    <h2>Current Status</h2>
    <table>
      <tr><th>Parameter</th><th>Value</th></tr>
      <tr><td>Voltage</td><td>)" + String(voltage) + R"( V</td></tr>
      <tr><td>Current</td><td>)" + String(current) + R"( A</td></tr>
      <tr><td>Temperature</td><td>)" + String(temperature) + R"( °C</td></tr>
      <tr><td>Humidity</td><td>)" + String(humidity) + R"( %</td></tr>
      <tr><td>Gas Level</td><td>)" + String(gasLevel) + R"(</td></tr>
      <tr><td>SOH</td><td>)" + String(soh) + R"( %</td></tr>
      <tr><td>Cycles</td><td>)" + String(batteryCycles) + R"(</td></tr>
    </table>
    
    <h2>Historical Data</h2>
    <table>
      <tr><th>Time</th><th>Voltage</th><th>Current</th><th>Temp</th><th>Humidity</th><th>Gas</th><th>SOH</th></tr>)";
  
  for (int i = 0; i < 20; i++) {
    if (historicalData[i][5] > 0) {
      html += "<tr><td>" + String(i*60) + "s ago</td>";
      html += "<td>" + String(historicalData[i][0]) + "V</td>";
      html += "<td>" + String(historicalData[i][1]) + "A</td>";
      html += "<td>" + String(historicalData[i][2]) + "°C</td>";
      html += "<td>" + String(historicalData[i][3]) + "%</td>";
      html += "<td>" + String(historicalData[i][4]) + "</td>";
      html += "<td>" + String(historicalData[i][5]) + "%</td></tr>";
    }
  }
  
  html += R"(</table></body></html>)";
  server.send(200, "application/vnd.ms-excel", html);
}

void handleClear() {
  for (int i = 0; i < 100; i++) {
    for (int j = 0; j < 6; j++) {
      historicalData[i][j] = 0;
    }
  }
  dataIndex = 0;
  saveHistoricalData();
  server.send(200, "text/plain", "Data cleared");
}

void handleUpdateSVM() {
  if (server.hasArg("learningRate")) {
    learningRate = server.arg("learningRate").toFloat();
  }
  server.send(200, "text/plain", "SVM updated");
}

void handleAlerts() {
  server.send(200, "text/html", "<h1 style='color:#ff6666;'>Alert History</h1><p>Check dashboard for current alerts</p>");
}
