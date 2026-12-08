/**
 * ============================================================================
 * VERSION 1.0 (ARCHIVED REFERENCE): FULL PERIPHERAL HARDWARE BOX EDITION
 * Automated Classroom Attendance System - ESP32-WROVER-DEV
 * ============================================================================
 * Use ONLY when all external hardware components are connected:
 *   - GPIO 13 : 30mm Arcade Push Button (Active LOW + 10kΩ pull-up to 3V3)
 *   - GPIO 32 : Green Status LED (+ via 220Ω resistor to GPIO 32, - to GND)
 *   - GPIO 33 : Red Status LED   (+ via 220Ω resistor to GPIO 33, - to GND)
 *   - GPIO 14 : 5V Active Buzzer (+ via 100Ω resistor to GPIO 14, - to GND)
 *   - Power   : 5V 2.0A Micro-USB + 100µF capacitor across 5V & GND
 *
 * NOTE: Do NOT run this v1 sketch if you removed the 10kΩ resistor & button!
 *       Use firmware/v2_camera_only/v2_camera_only.ino for camera-only setup.
 * ============================================================================
 */

#include "esp_camera.h"
#include "esp_http_server.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"
#include <WiFi.h>
#include <HTTPClient.h>

// ============================================================================
// 1. USER NETWORK & DJANGO SERVER CONFIGURATION
// ============================================================================
const char* WIFI_SSID     = "iQOO Neo6";
const char* WIFI_PASSWORD = "00000000";

// Run `ipconfig` in Windows PowerShell to verify your laptop IPv4 address
const char* DJANGO_HOST   = "10.17.174.39";
const int   DJANGO_PORT   = 8000;

// ============================================================================
// 2. HARDWARE PERIPHERAL PINS (ESP32-WROVER-DEV SAFE GPIOS)
// ============================================================================
#define PIN_BUTTON      13   // 30mm Arcade Button (10kΩ pull-up to 3V3, closes to GND)
#define PIN_LED_GREEN   32   // Green LED (+ via 220Ω -> IO32, - -> GND)
#define PIN_LED_RED     33   // Red LED   (+ via 220Ω -> IO33, - -> GND)
#define PIN_BUZZER      14   // 5V Active Buzzer (+ via 100Ω -> IO14, - -> GND)
#define PIN_ONBOARD_LED  2   // Onboard Blue LED on ESP32-WROVER-DEV

// ============================================================================
// 3. ESP32-WROVER-DEV OV2640 CAMERA PINS (CAMERA_MODEL_WROVER_KIT)
//    WARNING: GPIO 4 is Y2 camera data here (DO NOT use as Flash LED!)
// ============================================================================
#define PWDN_GPIO_NUM    -1
#define RESET_GPIO_NUM   -1
#define XCLK_GPIO_NUM    21
#define SIOD_GPIO_NUM    26
#define SIOC_GPIO_NUM    27
#define Y9_GPIO_NUM      35
#define Y8_GPIO_NUM      34
#define Y7_GPIO_NUM      39
#define Y6_GPIO_NUM      36
#define Y5_GPIO_NUM      19
#define Y4_GPIO_NUM      18
#define Y3_GPIO_NUM       5
#define Y2_GPIO_NUM       4
#define VSYNC_GPIO_NUM   25
#define HREF_GPIO_NUM    23
#define PCLK_GPIO_NUM    22

// ============================================================================
// 4. HTTP STREAM & SERVER HANDLES
// ============================================================================
#define PART_BOUNDARY "123456789000000000000987654321"
static const char* _STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* _STREAM_BOUNDARY     = "\r\n--" PART_BOUNDARY "\r\n";
static const char* _STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static httpd_handle_t scas_camera_httpd = NULL;  // Port 80: /capture, /status
static httpd_handle_t scas_stream_httpd = NULL;  // Port 81: /stream

// Button Debounce State
unsigned long lastButtonPressMs = 0;
const unsigned long DEBOUNCE_LOCKOUT_MS = 2000;
bool lastPinState = HIGH;

// ============================================================================
// 5. AUDIO & LED INDICATOR HELPERS
// ============================================================================
void playBeep(int onMs, int offMs, int count) {
  for (int i = 0; i < count; i++) {
    digitalWrite(PIN_BUZZER, HIGH);
    delay(onMs);
    digitalWrite(PIN_BUZZER, LOW);
    if (i < count - 1) {
      delay(offMs);
    }
  }
}

void setLedState(bool greenOn, bool redOn) {
  digitalWrite(PIN_LED_GREEN, greenOn ? HIGH : LOW);
  digitalWrite(PIN_LED_RED,   redOn   ? HIGH : LOW);
  digitalWrite(PIN_ONBOARD_LED, greenOn ? HIGH : LOW);
}

// ============================================================================
// 6. PORT 80: SINGLE SNAPSHOT (/capture) FOR FOCUSING & TESTING
// ============================================================================
static esp_err_t capture_handler(httpd_req_t *req) {
  setLedState(false, true);

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[ERR] /capture: Camera frame capture failed");
    httpd_resp_send_500(req);
    setLedState(true, false);
    return ESP_FAIL;
  }

  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Content-Disposition", "inline; filename=capture.jpg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  esp_err_t res = httpd_resp_send(req, (const char *)fb->buf, fb->len);
  esp_camera_fb_return(fb);

  setLedState(true, false);
  return res;
}

// ============================================================================
// 7. PORT 80: STATUS JSON (/status)
// ============================================================================
static esp_err_t status_handler(httpd_req_t *req) {
  String json = "{";
  json += "\"board\":\"ESP32-WROVER-DEV\",";
  json += "\"firmware_version\":\"v1_full_hardware\",";
  json += "\"status\":\"online\",";
  json += "\"ip\":\"" + WiFi.localIP().toString() + "\",";
  json += "\"stream_url\":\"http://" + WiFi.localIP().toString() + ":81/stream\",";
  json += "\"capture_url\":\"http://" + WiFi.localIP().toString() + "/capture\",";
  json += "\"psram_free\":" + String(ESP.getFreePsram()) + ",";
  json += "\"rssi\":" + String(WiFi.RSSI());
  json += "}";

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, json.c_str(), json.length());
}

// ============================================================================
// 8. PORT 81: CONTINUOUS MJPEG STREAM (/stream) FOR DJANGO OPENCV
// ============================================================================
static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res = ESP_OK;
  char part_buf[64];

  Serial.println("[STREAM] Client connected (Django CameraService / Browser)");
  setLedState(false, true);

  res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
  if (res != ESP_OK) {
    setLedState(true, false);
    return res;
  }
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("[ERR] /stream: Frame capture failed");
      res = ESP_FAIL;
      break;
    }

    res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY, strlen(_STREAM_BOUNDARY));
    if (res == ESP_OK) {
      size_t hlen = snprintf(part_buf, sizeof(part_buf), _STREAM_PART, fb->len);
      res = httpd_resp_send_chunk(req, part_buf, hlen);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
    }

    esp_camera_fb_return(fb);
    fb = NULL;

    if (res != ESP_OK) {
      break;
    }
    delay(50);
  }

  Serial.println("[STREAM] Client disconnected");
  setLedState(true, false);
  return res;
}

static void scas_startCameraServers() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  config.ctrl_port   = 32768;

  httpd_uri_t capture_uri = { .uri = "/capture", .method = HTTP_GET, .handler = capture_handler, .user_ctx = NULL };
  httpd_uri_t status_uri  = { .uri = "/status",  .method = HTTP_GET, .handler = status_handler,  .user_ctx = NULL };

  if (httpd_start(&scas_camera_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(scas_camera_httpd, &capture_uri);
    httpd_register_uri_handler(scas_camera_httpd, &status_uri);
  }

  httpd_config_t stream_config = HTTPD_DEFAULT_CONFIG();
  stream_config.server_port = 81;
  stream_config.ctrl_port   = 32769;

  httpd_uri_t stream_uri = { .uri = "/stream", .method = HTTP_GET, .handler = stream_handler, .user_ctx = NULL };

  if (httpd_start(&scas_stream_httpd, &stream_config) == ESP_OK) {
    httpd_register_uri_handler(scas_stream_httpd, &stream_uri);
  }
}

// ============================================================================
// 9. OV2640 CAMERA INITIALIZATION (WROVER-DEV PROFILE)
// ============================================================================
bool initCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  if (psramFound()) {
    config.frame_size   = FRAMESIZE_XGA;
    config.jpeg_quality = 10;
    config.fb_count     = 2;
    config.fb_location  = CAMERA_FB_IN_PSRAM;
    config.grab_mode    = CAMERA_GRAB_LATEST;
  } else {
    config.frame_size   = FRAMESIZE_SVGA;
    config.jpeg_quality = 12;
    config.fb_count     = 1;
    config.fb_location  = CAMERA_FB_IN_DRAM;
    config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[FATAL] Camera init failed with error 0x%x\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s != NULL) {
    s->set_vflip(s, 0);
    s->set_hmirror(s, 0);
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 1);
    s->set_gain_ctrl(s, 1);
  }
  return true;
}

// ============================================================================
// 10. PHYSICAL ARCADE BUTTON -> DJANGO INSTANT CAPTURE TRIGGER
// ============================================================================
void triggerDjangoAttendanceCapture() {
  Serial.println("[BTN] 30mm Arcade Button Pressed! Sending trigger to Django...");
  setLedState(false, true);
  playBeep(60, 0, 1);

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[ERR] Wi-Fi disconnected!");
    playBeep(350, 100, 2);
    setLedState(false, true);
    return;
  }

  HTTPClient http;
  String apiUrl    = "http://" + String(DJANGO_HOST) + ":" + String(DJANGO_PORT) + "/api/camera/instant-capture/";
  String streamUrl = "http://" + WiFi.localIP().toString() + ":81/stream";
  String payload   = "{\"camera_source\":\"" + streamUrl + "\"}";

  http.setTimeout(15000);
  http.begin(apiUrl);
  http.addHeader("Content-Type", "application/json");

  int httpCode = http.POST(payload);
  if (httpCode == 200) {
    String resp = http.getString();
    Serial.println("[OK] Django AI Capture Completed:");
    Serial.println(resp);
    playBeep(80, 70, 2);
    setLedState(true, false);
  } else {
    Serial.printf("[ERR] Django HTTP %d: %s\n", httpCode, http.errorToString(httpCode).c_str());
    playBeep(400, 0, 1);
    setLedState(true, false);
  }

  http.end();
}

// ============================================================================
// 11. SETUP
// ============================================================================
void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  Serial.begin(115200);
  Serial.println("\n==================================================");
  Serial.println("  SMART ATTENDANCE - ESP32-WROVER-DEV (v1 FULL HW)");
  Serial.println("==================================================");

  pinMode(PIN_BUTTON,      INPUT);
  pinMode(PIN_LED_GREEN,   OUTPUT);
  pinMode(PIN_LED_RED,     OUTPUT);
  pinMode(PIN_BUZZER,      OUTPUT);
  pinMode(PIN_ONBOARD_LED, OUTPUT);

  digitalWrite(PIN_BUZZER, LOW);
  setLedState(false, true);

  if (!initCamera()) {
    playBeep(450, 150, 3);
    while (true) {
      digitalWrite(PIN_LED_RED, !digitalRead(PIN_LED_RED));
      delay(200);
    }
  }
  Serial.println("[+] OV2640 Camera Initialized successfully!");

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("[*] Connecting to Wi-Fi");

  int retries = 0;
  while (WiFi.status() != WL_CONNECTED) {
    delay(350);
    digitalWrite(PIN_LED_RED, !digitalRead(PIN_LED_RED));
    Serial.print(".");
    retries++;
    if (retries > 60) {
      Serial.println("\n[ERR] Wi-Fi Timeout. Restarting...");
      playBeep(500, 0, 1);
      ESP.restart();
    }
  }

  Serial.println("\n[+] Wi-Fi Connected!");
  Serial.print("[+] Node IP Address  : "); Serial.println(WiFi.localIP());
  Serial.print("[+] Django Stream URL: http://"); Serial.print(WiFi.localIP()); Serial.println(":81/stream");
  Serial.print("[+] Browser Snapshot : http://"); Serial.print(WiFi.localIP()); Serial.println("/capture");

  scas_startCameraServers();

  setLedState(true, false);
  playBeep(70, 60, 2);
}

// ============================================================================
// 12. MAIN LOOP
// ============================================================================
void loop() {
  bool currentState = digitalRead(PIN_BUTTON);

  if (lastPinState == HIGH && currentState == LOW) {
    delay(40);
    if (digitalRead(PIN_BUTTON) == LOW && (millis() - lastButtonPressMs > DEBOUNCE_LOCKOUT_MS)) {
      lastButtonPressMs = millis();
      triggerDjangoAttendanceCapture();
    }
  }

  lastPinState = currentState;
  delay(20);
}
