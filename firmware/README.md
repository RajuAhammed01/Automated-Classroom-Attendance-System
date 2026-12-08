# ESP32-WROVER-DEV Firmware Versions

Choose the folder that matches your current physical hardware setup so you can easily switch between both versions:

| Version | Folder | Hardware Connected | Capture Trigger | Status Indicators |
| :--- | :--- | :--- | :--- | :--- |
| **v2.0 (Active)** | [`v2_camera_only/v2_camera_only.ino`](./v2_camera_only/v2_camera_only.ino) | **ESP32-WROVER-DEV + OV2640 Camera + USB only** *(no external LEDs, buzzer, resistors, or button)* | Django Dashboard (**Capture Once** / **Start Live Auto-Detect** / Checkpoints) | Onboard Blue LED (`GPIO 2`) only |
| **v1.0 (Full Box)** | [`v1_full_hardware/v1_full_hardware.ino`](./v1_full_hardware/v1_full_hardware.ino) | ESP32-WROVER-DEV + OV2640 + 30mm Arcade Button (`GPIO 13`, `10kΩ`) + Green/Red LEDs (`GPIO 32/33`, `220Ω`) + Buzzer (`GPIO 14`, `100Ω`) + `100µF` Cap | Physical 30mm Button **and** Django Dashboard | External Green/Red LEDs + Active Buzzer chimes |

> **Why keep two separate sketches?**
> In **v1.0**, `GPIO 13` is configured for an external push button with a `10kΩ` pull-up resistor. When external components are removed, running **v2.0** avoids any floating-pin phantom triggers and reduces the sketch strictly to Wi-Fi + camera endpoints (`/capture`, `/status`, `:81/stream`).
