# Chat2Me Display Firmware

ESP-IDF firmware for the Waveshare ESP32-S3 LCD status display.

The firmware initializes the board PMU, LCD, backlight, and LVGL UI. It reads newline-delimited JSON status updates from the USB Serial/JTAG console:

```json
{"state":"speaking","expression":"gentle","levels":"01478520","gaze":"left"}
```

Supported states:

- `idle`
- `listening`
- `thinking`
- `speaking`
- `error`

The display draws the face locally. A line must fit in 1023 bytes before the newline. USB packets may split a message. The receiver discards oversized lines and resumes on the next line.

- `expression` supports `neutral`, `happy`, `gentle`, `curious` and `surprised`. The latter two share the raised eyebrow animation.
- `levels` contains up to 320 loudness digits from 0 to 9, one per 50 ms of mono PCM. Repeated heartbeats keep the current playback position.
- `gaze` moves the eyes left, right or center while listening. Without a heartbeat the display returns to idle after six seconds. Thinking has a separate 15 second limit.
- USB logs report frames, elapsed milliseconds, maximum refresh interval, average drawing time and refreshed pixels for continuous refresh windows. Idle blinking intentionally skips unchanged frames.

## Build And Flash

Stop `chat2me-relay` before flashing and restart it afterwards. The app expects the ESP-IDF bootloader and partition layout in this directory.

```bash
. /opt/esp-idf-v5.5.4/export.sh
cd firmware/display
idf.py build
idf.py -p /dev/ttyACM0 flash
```

Use ESP-IDF 5.5.x for this board. The Waveshare examples require ESP-IDF 5.4.0 or newer, and this firmware has been verified with ESP-IDF 5.5.4. This board uses an ST7796 LCD controller.

The boot sequence forces the backlight off before PMU/LCD initialization, clears the panel to black, renders the first Chat2Me status frame, and only then enables the backlight. Status updates are normally forwarded by the optional `chat2me-relay` container.
