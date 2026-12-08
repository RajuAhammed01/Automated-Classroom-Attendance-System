/**
 * ============================================================================
 * VERSION 2.0 (CURRENT ACTIVE): MINIMAL CAMERA-ONLY EDITION
 * Automated Classroom Attendance System - ESP32-WROVER-DEV
 * ============================================================================
 * Hardware Required (ONLY):
 *   - ESP32-WROVER-DEV Board (with OV2640 Camera + 4MB/8MB PSRAM)
 *   - USB Power / Data Cable (connected to 5V 2.0A adapter or PC USB)
 *
 * External Components Removed in v2.0:
 *   - NO external 30mm push button (GPIO 13 untouched)
 *   - NO external Green/Red LEDs or 220Ω resistors (GPIO 32/33 untouched)
 *   - NO external 5V buzzer or 100Ω resistor (GPIO 14 untouched)
 *   - NO 10kΩ pull-up resistor
 *
 * Endpoints Exposed Over Wi-Fi:
 *   - http://<ESP32_IP>/capture     -> Port 80: Single JPEG snapshot (used by Dashboard & Live Auto-Detect)
 *   - http://<ESP32_IP>/status      -> Port 80: JSON node diagnostics
 *   - http://<ESP32_IP>:81/stream   -> Port 81: Continuous MJPEG stream for burst capture
 *
 * Arduino IDE Upload Settings (Tools menu):
 *   - Board            : "ESP32 Wrover Module"
 *   - Upload Speed     : "921600" (or "115200" if upload fails)
 *   - Flash Frequency  : "80MHz"
 *   - Flash Mode       : "QIO"
 *   - Partition Scheme : "Huge APP (3MB No OTA/1MB SPIFFS)"
 *   - PSRAM            : "Enabled" (if shown in Tools menu)
 * ============================================================================
 */

#include "esp_camera.h"
#include "esp_http_server.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"
#include <WiFi.h>
#include <ESPmDNS.h>

// ============================================================================
// 1. WI-FI CONFIGURATION (2.4 GHz Hotspot / Router)
// ============================================================================
const char* WIFI_SSID     = "iQOO Neo6";
const char* WIFI_PASSWORD = "00000000";

// Onboard Blue LED on ESP32-WROVER-DEV (no external components needed)
#define PIN_ONBOARD_LED  2

// ============================================================================
// 2. ESP32-WROVER-DEV OV2640 CAMERA PINS (CAMERA_MODEL_WROVER_KIT)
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
// 3. HTTP STREAM & SERVER HANDLES (Unique scas_v2 names)
// ============================================================================
#define PART_BOUNDARY "123456789000000000000987654321"
static const char* _STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* _STREAM_BOUNDARY     = "\r\n--" PART_BOUNDARY "\r\n";
static const char* _STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static httpd_handle_t scas_v2_camera_httpd = NULL;  // Port 80: /capture, /status
static httpd_handle_t scas_v2_stream_httpd = NULL;  // Port 81: /stream

// ============================================================================
// 4. PORT 80: SINGLE JPEG SNAPSHOT (/capture) FOR DASHBOARD LIVE DETECTION
// ============================================================================
static esp_err_t capture_handler(httpd_req_t *req) {
  digitalWrite(PIN_ONBOARD_LED, LOW); // Brief blink while capturing

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[ERR] /capture: Camera frame capture failed");
    httpd_resp_send_500(req);
    digitalWrite(PIN_ONBOARD_LED, HIGH);
    return ESP_FAIL;
  }

  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Content-Disposition", "inline; filename=capture.jpg");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store, no-cache, must-revalidate");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  esp_err_t res = httpd_resp_send(req, (const char *)fb->buf, fb->len);
  esp_camera_fb_return(fb);

  digitalWrite(PIN_ONBOARD_LED, HIGH); // Solid ON = online & ready
  return res;
}

// ============================================================================
// 5. PORT 80: NODE DIAGNOSTICS (/status)
// ============================================================================
static esp_err_t status_handler(httpd_req_t *req) {
  String json = "{";
  json += "\"board\":\"ESP32-WROVER-DEV\",";
  json += "\"firmware_version\":\"v2_camera_only\",";
  json += "\"status\":\"online\",";
  json += "\"ip\":\"" + WiFi.localIP().toString() + "\",";
  json += "\"capture_url\":\"http://" + WiFi.localIP().toString() + "/capture\",";
  json += "\"stream_url\":\"http://" + WiFi.localIP().toString() + ":81/stream\",";
  json += "\"psram_free\":" + String(ESP.getFreePsram()) + ",";
  json += "\"rssi\":" + String(WiFi.RSSI());
  json += "}";

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, json.c_str(), json.length());
}

// ============================================================================
// 6. PORT 81: CONTINUOUS MJPEG STREAM (/stream)
// ============================================================================
static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res = ESP_OK;
  char part_buf[64];

  Serial.println("[STREAM] Client connected (Django CameraService / Browser)");

  res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
  if (res != ESP_OK) {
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
  return res;
}

static void scas_v2_startCameraServers() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  config.ctrl_port   = 32768;
  config.stack_size  = 8192; // Avoid HTTP stack overflow with PSRAM + JPEG handlers

  httpd_uri_t capture_uri = { .uri = "/capture", .method = HTTP_GET, .handler = capture_handler, .user_ctx = NULL };
  httpd_uri_t status_uri  = { .uri = "/status",  .method = HTTP_GET, .handler = status_handler,  .user_ctx = NULL };

  esp_err_t err80 = httpd_start(&scas_v2_camera_httpd, &config);
  if (err80 == ESP_OK) {
    httpd_register_uri_handler(scas_v2_camera_httpd, &capture_uri);
    httpd_register_uri_handler(scas_v2_camera_httpd, &status_uri);
    Serial.println("[OK] Port 80 HTTP Server started (/capture, /status)");
  } else {
    Serial.printf("[ERR] Port 80 httpd_start failed: %s\n", esp_err_to_name(err80));
  }

  httpd_config_t stream_config = HTTPD_DEFAULT_CONFIG();
  stream_config.server_port = 81;
  stream_config.ctrl_port   = 32769;
  stream_config.stack_size  = 8192;

  httpd_uri_t stream_uri = { .uri = "/stream", .method = HTTP_GET, .handler = stream_handler, .user_ctx = NULL };

  esp_err_t err81 = httpd_start(&scas_v2_stream_httpd, &stream_config);
  if (err81 == ESP_OK) {
    httpd_register_uri_handler(scas_v2_stream_httpd, &stream_uri);
    Serial.println("[OK] Port 81 MJPEG Stream started (/stream)");
  } else {
    Serial.printf("[ERR] Port 81 httpd_start failed: %s\n", esp_err_to_name(err81));
  }
}

// ============================================================================
// 7. OV2640 CAMERA INITIALIZATION (WROVER-DEV PROFILE)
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

  // Use PSRAM for crisp XGA (1024x768) + always grab latest frame for live detection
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
    s->set_vflip(s, 0);        // Set to 1 if camera image appears upside down
    s->set_hmirror(s, 0);      // Set to 1 if camera image is mirrored horizontally
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 1);
    s->set_gain_ctrl(s, 1);
  }
  return true;
}

// ============================================================================
// 8. SETUP
// ============================================================================
void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  Serial.begin(115200);
  Serial.println("\n==================================================");
  Serial.println("  SMART ATTENDANCE - ESP32-WROVER-DEV (v2 CAMERA ONLY)");
  Serial.println("==================================================");

  pinMode(PIN_ONBOARD_LED, OUTPUT);
  digitalWrite(PIN_ONBOARD_LED, LOW);

  if (!initCamera()) {
    while (true) {
      digitalWrite(PIN_ONBOARD_LED, !digitalRead(PIN_ONBOARD_LED));
      delay(150); // Rapid blink = camera error
    }
  }
  Serial.println("[+] OV2640 Camera Initialized successfully!");

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false); // Keep Wi-Fi responsive for fast dashboard capture
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("[*] Connecting to Wi-Fi");

  int retries = 0;
  while (WiFi.status() != WL_CONNECTED) {
    delay(350);
    digitalWrite(PIN_ONBOARD_LED, !digitalRead(PIN_ONBOARD_LED));
    Serial.print(".");
    retries++;
    if (retries > 60) {
      Serial.println("\n[ERR] Wi-Fi Timeout. Restarting...");
      ESP.restart();
    }
  }

  // Allow DHCP lease to settle so localIP() never prints 0.0.0.0
  delay(300);
  int ipWait = 0;
  while (WiFi.localIP()[0] == 0 && ipWait < 20) {
    delay(150);
    ipWait++;
  }

  Serial.println("\n[+] Wi-Fi Connected!");
  Serial.print("[+] Node IP Address  : "); Serial.println(WiFi.localIP());
  Serial.print("[+] Snapshot URL     : http://"); Serial.print(WiFi.localIP()); Serial.println("/capture");
  Serial.print("[+] MJPEG Stream URL : http://"); Serial.print(WiFi.localIP()); Serial.println(":81/stream");
  Serial.printf("[+] PSRAM Found: %s | Free PSRAM: %u bytes | RSSI: %d dBm\n",
                psramFound() ? "YES" : "NO", ESP.getFreePsram(), WiFi.RSSI());

  if (MDNS.begin("esp32cam")) {
    MDNS.addService("http", "tcp", 80);
    Serial.println("[+] mDNS Active      : http://esp32cam.local/capture");
  }

  scas_v2_startCameraServers();
  Serial.println("[+] READY FOR DASHBOARD LIVE DETECTION (Wi-Fi HTTP or USB Serial SCAS_SNAP)");
  Serial.flush();

  // Ready state: Onboard blue LED solid ON
  digitalWrite(PIN_ONBOARD_LED, HIGH);
}

// ============================================================================
// 9. USB SERIAL BRIDGE & HEARTBEAT LOOP
// ============================================================================
static unsigned long lastHeartbeatMs = 0;

static void scas_sendSerialSnapshot() {
  digitalWrite(PIN_ONBOARD_LED, LOW);
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("<<JPEG_ERR>>");
    digitalWrite(PIN_ONBOARD_LED, HIGH);
    return;
  }
  Serial.printf("\n<<JPEG_START:%u>>\n", (unsigned int)fb->len);
  Serial.write(fb->buf, fb->len);
  Serial.println("\n<<JPEG_END>>");
  Serial.flush();
  esp_camera_fb_return(fb);
  digitalWrite(PIN_ONBOARD_LED, HIGH);
}

void loop() {
  // Handle wired USB Serial bridge commands from PC/Django (optional wire-only mode)
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd == "SCAS_SNAP") {
      scas_sendSerialSnapshot();
    } else if (cmd == "SCAS_STATUS") {
      Serial.printf("{\"ip\":\"%s\",\"capture_url\":\"http://%s/capture\",\"psram_free\":%u,\"rssi\":%d}\n",
                    WiFi.localIP().toString().c_str(), WiFi.localIP().toString().c_str(),
                    ESP.getFreePsram(), WiFi.RSSI());
      Serial.flush();
    }
  }

  // Automatically reconnect if hotspot temporarily drops
  if (WiFi.status() != WL_CONNECTED) {
    digitalWrite(PIN_ONBOARD_LED, LOW);
    Serial.println("[WARN] Wi-Fi dropped, reconnecting...");
    WiFi.reconnect();
    delay(3000);
    return;
  }

  // Print periodic alive heartbeat every 10s so Serial Monitor stays informative
  if (millis() - lastHeartbeatMs > 10000) {
    lastHeartbeatMs = millis();
    Serial.printf("[ALIVE] IP: %s | Capture: http://%s/capture | RSSI: %d dBm\n",
                  WiFi.localIP().toString().c_str(),
                  WiFi.localIP().toString().c_str(),
                  WiFi.RSSI());
  }
  delay(20);
}
