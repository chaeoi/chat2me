# Chat2Me Display Firmware

ESP-IDF firmware for the Waveshare ESP32-S3 LCD status display.

The firmware initializes the board PMU, LCD, backlight and SPI DMA transfers. It reads newline-delimited JSON status updates from the USB Serial/JTAG console:

```json
{"state":"speaking","expression":"gentle","levels":"01478520","playback_id":"123"}
```

Supported states:

- `idle`
- `listening`
- `thinking`
- `speaking`
- `error`

The camera above the 320 × 480 display serves as the robot's eyes. The panel draws a continuous light ring on black, centered in a 320 × 320 square. It has no persistent text or logo.

- Idle drifts slowly through blue and pink. Listening shifts the cyan highlight toward the speaker using `gaze` (`left`, `right` or `center`). Thinking tightens the ring and sends two purple highlights around it. Errors pulse red.
- During speech, the ring responds to loudness and `expression`. The available tones are `neutral`, `happy`, `gentle`, `curious`, `surprised`, `confused` and `celebrate`. Entering `curious` shows a gold exclamation mark for about a second. Keeping this tone across multiple audio segments does not repeat the mark.
- `levels` holds up to 320 loudness digits from 0 to 9, one per 50 ms. A new `playback_id` restarts the envelope even for identical levels. Heartbeats preserve playback position.
- A line may contain up to 1023 bytes before the newline, split across multiple USB packets. The receiver discards oversized lines and resumes on the next line. Without a heartbeat the display returns to idle after six seconds. Thinking has an additional 15 second limit.

## Rendering

A 33,333 µs timer drives the same 30 fps cadence in all states, including idle. The animation uses elapsed time for fades and phase advances. Core 0 builds the next frame's radial light profiles while core 1 samples the current profiles and sends the pixels to the LCD. The two profile buffers are exchanged only after both tasks finish. Fixed spatial dithering smooths the RGB565 gradients without alternating colors between frames.

A quadrant map and the exclamation mask live in PSRAM. Two 16-line DMA buffers let one strip transfer while the other is drawn. The panel is cleared on boot, so each strip can omit corners outside the ring. This sends 85,120 RGB565 pixels per frame at 80 MHz SPI.

USB logs report completed frames, elapsed milliseconds, maximum frame interval, average drawing time including transfer and average preparation time in microseconds. The two stages overlap. The `over` counter counts frame intervals more than 10% above target. See the [board measurements](../../benchmarks/ring-display.md).

## Preview

Run from the repository root with a C++11 compiler, Python, NumPy and Pillow with WebP support.

```bash
python3 firmware/display/tools/preview.py
```

Open `build/status-animation/preview.html` to select an animation. The gallery and `overview.png` use the firmware's RGB565 renderer with simulated loudness and direction. The executable also checks geometry and compares full-frame output to the packed strips sent to the panel.

## Build And Flash

Stop `chat2me-relay` before flashing and restart it afterwards. Use `app-flash` in place of `flash` to update only the application on a board that already has the matching bootloader and partition table. The app expects the ESP-IDF bootloader and partition layout in this directory.

```bash
. /opt/esp-idf-v5.5.4/export.sh
cd firmware/display
idf.py build
idf.py -p /dev/ttyACM0 flash
```

Use ESP-IDF 5.5.x for this board. The Waveshare examples require ESP-IDF 5.4.0 or newer, and this firmware has been verified with ESP-IDF 5.5.4. This board uses an ST7796 LCD controller.

The boot sequence forces the backlight off before PMU/LCD initialization, clears the panel to black, renders the first Chat2Me status frame, and only then enables the backlight. Status updates are normally forwarded by the optional `chat2me-relay` container.
