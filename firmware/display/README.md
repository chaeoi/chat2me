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

The display draws status symbols locally in the existing 272 x 192 refresh region. A line must fit in 1023 bytes before the newline. USB packets may split a message. The receiver discards oversized lines and resumes on the next line.

- Idle shows a floating crescent and clouds. Listening follows the speaker with a microphone and sound waves. Thinking uses three moving dots inside a speech bubble. Errors show a red stop sign.
- Normal speech uses a waveform. The speaking tones `curious`, `confused`, `surprised`, `happy`, `gentle` and `celebrate` show an exclamation, a question mark, a lightning bolt, a star, a heart and a party horn respectively.
- Chinese captions describe the activity. The panel updates the caption on a state or tone change. Each refresh uses one timestamp and loudness sample across all LVGL strips.
- `playback_id` identifies a new audio segment. Distinct segments with identical loudness data restart their envelope. Repeated heartbeats keep the same ID and playback position.
- `levels` contains up to 320 loudness digits from 0 to 9, one per 50 ms of mono PCM. Repeated heartbeats keep the current playback position.
- `gaze` moves the microphone left, right or center while listening. Without a heartbeat the display returns to idle after six seconds. Thinking has a separate 15 second limit.
- USB logs report frames, elapsed milliseconds, maximum refresh interval, average drawing time and refreshed pixels for continuous refresh windows. Idle breathing runs at a lower cadence. Active symbols measured about 25 completed refreshes per second on the same hardware.

## Preview

Run from the repository root with a C++11 compiler, Python, NumPy and Pillow with WebP support.

```bash
python3 firmware/display/tools/preview.py
```

Open `build/status-animation/preview.html` to select an animation. The gallery and `overview.png` use the firmware's RGB565 rasterizer, logo and captions with simulated loudness and direction. The executable also checks geometry and compares full-frame vs. strip rendering.

The checked-in masks in `main/status_labels.h` contain the existing logo and five captions rendered with Noto Sans CJK SC. To change the captions, edit `tools/labels.py` and run `python3 firmware/display/tools/labels.py /path/to/NotoSansCJK-Regular.ttc`. Firmware builds do not need a font installation.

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
