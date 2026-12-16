#include <stdio.h>
#include <initializer_list>
#include "cJSON.h"
#include "driver/usb_serial_jtag.h"
#include <string.h>

#include "bsp_axp2101.h"
#include "bsp_display.h"
#include "bsp_i2c.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_io_expander_tca9554.h"
#include "esp_lcd_panel_ops.h"
#include "esp_log.h"
#include "esp_system.h"
#include "status_animation.h"
#include "lv_port.h"

#define EXAMPLE_DISPLAY_ROTATION LV_DISP_ROT_NONE
#define EXAMPLE_LCD_H_RES 320
#define EXAMPLE_LCD_V_RES 480
#define LCD_BUFFER_PIXELS (EXAMPLE_LCD_H_RES * EXAMPLE_LCD_V_RES)
#define LCD_TRANSFER_PIXELS (LCD_BUFFER_PIXELS / 10)
#define LCD_TRANSFER_BYTES (LCD_TRANSFER_PIXELS * sizeof(uint16_t))

#define BOOT_PATTERN_MS 120
#define BOOT_PATTERN_LINES 32
#define DISPLAY_LINE_SIZE 1024
#define DISPLAY_BRIGHTNESS 100
#define THINKING_TIMEOUT_MS 15000
#define ANIMATION_FRAME_MS 33
#define STARTUP_REFRESH_COUNT 8
#define STARTUP_REFRESH_DELAY_MS 140
#define UI_INIT_RETRY_COUNT 60
#define UI_INIT_LOCK_TIMEOUT_MS 500
#define UI_INIT_RETRY_DELAY_MS 100

static const char *TAG = "chat2me_display";

static esp_io_expander_handle_t expander_handle = NULL;
static esp_lcd_panel_io_handle_t io_handle = NULL;
static esp_lcd_panel_handle_t panel_handle = NULL;
static lv_disp_t *lvgl_disp = NULL;

static lv_obj_t *root = NULL;
static bool ui_ready = false;
static bool backlight_enabled = false;

static char current_state[24] = "idle";
static uint32_t state_changed_ms = 0;

static lv_color_t color_bg = lv_color_hex(status_art::background);

extern "C" void app_main(void);
void lv_port_init(void);
static void set_display_state_locked(const char *state);
static void apply_state_ui(void);
static void animate_cb(lv_timer_t *timer);
static void force_display_refresh_locked(void);

static void draw_boot_pattern(void)
{
    uint16_t *band = (uint16_t *)heap_caps_malloc(
        EXAMPLE_LCD_H_RES * BOOT_PATTERN_LINES * sizeof(uint16_t), MALLOC_CAP_DMA | MALLOC_CAP_INTERNAL);
    if (!band) {
        ESP_LOGW(TAG, "boot pattern band allocation failed");
        return;
    }

    ESP_LOGI(TAG, "clearing display");
    for (int y = 0; y < EXAMPLE_LCD_V_RES; y += BOOT_PATTERN_LINES) {
        int h = BOOT_PATTERN_LINES;
        if (y + h > EXAMPLE_LCD_V_RES) {
            h = EXAMPLE_LCD_V_RES - y;
        }

        for (int row = 0; row < h; ++row) {
            for (int x = 0; x < EXAMPLE_LCD_H_RES; ++x) {
                band[row * EXAMPLE_LCD_H_RES + x] = 0x0000;
            }
        }

        ESP_ERROR_CHECK(esp_lcd_panel_draw_bitmap(panel_handle, 0, y, EXAMPLE_LCD_H_RES, y + h, band));
    }

    vTaskDelay(pdMS_TO_TICKS(BOOT_PATTERN_MS));
    heap_caps_free(band);
}

static void io_expander_init(i2c_master_bus_handle_t bus_handle)
{
    ESP_ERROR_CHECK(esp_io_expander_new_i2c_tca9554(
        bus_handle, ESP_IO_EXPANDER_I2C_TCA9554_ADDRESS_000, &expander_handle));
    ESP_ERROR_CHECK(esp_io_expander_set_dir(expander_handle, IO_EXPANDER_PIN_NUM_1, IO_EXPANDER_OUTPUT));
    ESP_ERROR_CHECK(esp_io_expander_set_level(expander_handle, IO_EXPANDER_PIN_NUM_1, 0));
    vTaskDelay(pdMS_TO_TICKS(100));
    ESP_ERROR_CHECK(esp_io_expander_set_level(expander_handle, IO_EXPANDER_PIN_NUM_1, 1));
    vTaskDelay(pdMS_TO_TICKS(200));
}

void lv_port_init(void)
{
    lvgl_port_cfg_t port_cfg = {};
    port_cfg.task_priority = 4;
    port_cfg.task_stack = 1024 * 5;
    port_cfg.task_affinity = 1;
    port_cfg.task_max_sleep_ms = 500;
    port_cfg.timer_period_ms = 5;
    lvgl_port_init(&port_cfg);

    lvgl_port_display_cfg_t disp_cfg = {};
    disp_cfg.io_handle = io_handle;
    disp_cfg.panel_handle = panel_handle;
    disp_cfg.buffer_size = LCD_TRANSFER_PIXELS * 2;
    disp_cfg.sw_rotate = EXAMPLE_DISPLAY_ROTATION;
    disp_cfg.hres = EXAMPLE_LCD_H_RES;
    disp_cfg.vres = EXAMPLE_LCD_V_RES;
    disp_cfg.trans_size = LCD_TRANSFER_PIXELS;
    disp_cfg.draw_wait_cb = NULL;
    disp_cfg.flags.buff_dma = false;
    disp_cfg.flags.buff_spiram = true;

    if (disp_cfg.sw_rotate == LV_DISP_ROT_180 || disp_cfg.sw_rotate == LV_DISP_ROT_NONE) {
        disp_cfg.hres = EXAMPLE_LCD_H_RES;
        disp_cfg.vres = EXAMPLE_LCD_V_RES;
    } else {
        disp_cfg.hres = EXAMPLE_LCD_V_RES;
        disp_cfg.vres = EXAMPLE_LCD_H_RES;
    }
    lvgl_disp = lvgl_port_add_disp(&disp_cfg);
}

static int smooth_follow(int current, int target, int divisor)
{
    int delta = target - current;
    if (delta == 0) {
        return current;
    }
    int step = delta / divisor;
    if (step == 0) {
        step = delta > 0 ? 1 : -1;
    }
    return current + step;
}

static StatusFrame frame = {};
static status_art::Canvas canvas;
static char tone[24] = "neutral";
static char envelope[321] = "";
static char playback_id[40] = "";
static int gaze = 0, target_gaze = 0;
static uint32_t heartbeat_ms = 0, audio_start_ms = 0, visual_start_ms = 0;
static uint32_t last_draw_ms = 0;
static int visual_key = -1;

static DisplayState display_state()
{
    if (!strcmp(current_state,"listening")) return DisplayState::Listening;
    if (!strcmp(current_state,"thinking")) return DisplayState::Thinking;
    if (!strcmp(current_state,"speaking")) return DisplayState::Speaking;
    if (!strcmp(current_state,"error")) return DisplayState::Error;
    return DisplayState::Idle;
}

static DisplayTone display_tone()
{
    if (!strcmp(tone,"happy")) return DisplayTone::Happy;
    if (!strcmp(tone,"gentle")) return DisplayTone::Gentle;
    if (!strcmp(tone,"curious")) return DisplayTone::Curious;
    if (!strcmp(tone,"surprised")) return DisplayTone::Surprised;
    if (!strcmp(tone,"confused")) return DisplayTone::Confused;
    if (!strcmp(tone,"celebrate")) return DisplayTone::Celebrate;
    return DisplayTone::Neutral;
}

static void paint_status(lv_event_t *event)
{
    static_assert(LV_COLOR_DEPTH == 16 && LV_COLOR_16_SWAP, "RGB565 swapped panel required");
    auto *ctx = lv_event_get_draw_ctx(event);
    const auto *buf = ctx->buf_area;
    const auto *clip = ctx->clip_area;
    canvas.surface = {
        static_cast<uint8_t *>(ctx->buf), buf->x1, buf->y1, lv_area_get_width(buf),
        clip->x1, clip->y1, clip->x2+1, clip->y2+1,
    };
    status_art::chrome(canvas.surface, frame);
    if (clip->y2 >= status_art::top && clip->y1 < status_art::top + status_art::areaHeight)
        status_art::draw(canvas, frame);
}

static void render_status(uint32_t now)
{
    using namespace status_art;
    if (!root) return;
    auto state = display_state();
    auto expression = state == DisplayState::Speaking ? display_tone() : DisplayTone::Neutral;
    bool changed = state != frame.state || expression != frame.tone;
    if (!changed && state == DisplayState::Idle && now-last_draw_ms < 100) return;
    last_draw_ms = now;
    gaze = smooth_follow(gaze, state == DisplayState::Listening ? target_gaze : 0, 4);
    // Freeze time and level for all LVGL strips belonging to the same refresh.
    unsigned index = (now-audio_start_ms)/50;
    int target = index < strlen(envelope) ? envelope[index]-'0' : 0;
    float level = frame.level + (target-frame.level)*(target>frame.level ? .72f : .40f);
    if (state != DisplayState::Speaking) level = 0;
    frame = {state, expression, now-visual_start_ms, gaze, level};

    const lv_area_t animated = {left, top, left+areaWidth-1, top+areaHeight-1};
    lv_obj_invalidate_area(root, &animated);
    if (changed) {
        const lv_area_t label = {108,367,211,398};
        lv_obj_invalidate_area(root, &label);
    }
}

static void build_ui(void)
{
    root = lv_scr_act();
    lv_obj_remove_style_all(root);
    lv_obj_clear_flag(root, LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_set_style_bg_opa(root, LV_OPA_COVER, 0);
    lv_obj_set_style_bg_color(root, color_bg, 0);
    lv_obj_add_event_cb(root, paint_status, LV_EVENT_DRAW_MAIN, NULL);
}

static void ensure_ui_ready_locked(void)
{
    if (ui_ready) {
        return;
    }

    build_ui();
    set_display_state_locked("idle");
    apply_state_ui();
    lv_timer_create(animate_cb, ANIMATION_FRAME_MS, NULL);
    animate_cb(NULL);
    force_display_refresh_locked();
    ui_ready = true;
    ESP_LOGI(TAG, "ui ready");
}

static bool initialize_ui_with_retry(void)
{
    for (int attempt = 1; attempt <= UI_INIT_RETRY_COUNT; ++attempt) {
        if (lvgl_port_lock(UI_INIT_LOCK_TIMEOUT_MS)) {
            ensure_ui_ready_locked();
            force_display_refresh_locked();
            lvgl_port_unlock();
            return true;
        }

        ESP_LOGW(TAG, "ui init lock timeout, retry %d/%d", attempt, UI_INIT_RETRY_COUNT);
        vTaskDelay(pdMS_TO_TICKS(UI_INIT_RETRY_DELAY_MS));
    }

    return false;
}

static void set_display_state_locked(const char *state)
{
    strncpy(current_state, state, sizeof(current_state) - 1);
    current_state[sizeof(current_state) - 1] = '\0';
    state_changed_ms = lv_tick_get();
    visual_start_ms = state_changed_ms;
    visual_key = -1;
    last_draw_ms = 0;
}

static void apply_state_ui(void)
{
    render_status(lv_tick_get());
}

static void animate_cb(lv_timer_t *timer)
{
    (void)timer;
    uint32_t now = lv_tick_get();
    bool thinking = strcmp(current_state, "thinking") == 0;

    if ((thinking && now - state_changed_ms > THINKING_TIMEOUT_MS) ||
        (strcmp(current_state, "idle") && now - heartbeat_ms > 6000)) {
        set_display_state_locked("idle");
        apply_state_ui();
    }

    render_status(now);
}

static void force_display_refresh_locked(void)
{
    if (!root || !lvgl_disp) {
        return;
    }
    lv_obj_invalidate(root);
    lv_refr_now(lvgl_disp);
}

static void startup_refresh_task(void *arg)
{
    (void)arg;
    for (int i = 0; i < STARTUP_REFRESH_COUNT; i++) {
        vTaskDelay(pdMS_TO_TICKS(STARTUP_REFRESH_DELAY_MS));
        if (lvgl_port_lock(250)) {
            esp_err_t err = esp_lcd_panel_disp_on_off(panel_handle, true);
            if (err != ESP_OK) {
                ESP_LOGW(TAG, "display on retry failed: %s", esp_err_to_name(err));
            }
            ensure_ui_ready_locked();
            apply_state_ui();
            animate_cb(NULL);
            force_display_refresh_locked();
            lvgl_port_unlock();
            if (!backlight_enabled) {
                bsp_display_set_brightness(DISPLAY_BRIGHTNESS);
                backlight_enabled = true;
            }
        }
    }
    vTaskDelete(NULL);
}

static const char *field(cJSON *obj, const char *name, const char *fallback)
{
    const char *s = cJSON_GetStringValue(cJSON_GetObjectItemCaseSensitive(obj, name));
    return s ? s : fallback;
}

static void handle_line(const char *line)
{
    cJSON *obj = cJSON_Parse(line);
    if (!obj) return;
    const char *state = field(obj, "state", "");
    if (*state && lvgl_port_lock(100)) {
        heartbeat_ms = lv_tick_get();
        const char *next_tone = field(obj, "expression", "neutral");
        const char *levels = field(obj, "levels", "");
        bool changed = strcmp(state,current_state) || strcmp(tone,next_tone);
        if (strcmp(state,current_state)) set_display_state_locked(state);
        const char *next_id = field(obj, "playback_id", "");
        if (changed || strcmp(levels,envelope) || (*next_id && strcmp(next_id,playback_id))) {
            strlcpy(tone, next_tone, sizeof(tone));
            strlcpy(envelope, levels, sizeof(envelope));
            envelope[strspn(envelope,"0123456789")] = 0;
            strlcpy(playback_id, next_id, sizeof(playback_id));
            audio_start_ms = heartbeat_ms;
        }
        const char *side = field(obj, "gaze", "");
        target_gaze = !strcmp(side,"left") ? -11 : !strcmp(side,"right") ? 11 : 0;
        int next_key = (int)display_state()*16 +
            (display_state() == DisplayState::Speaking ? (int)display_tone() : 0);
        if (next_key != visual_key) {
            visual_key = next_key;
            visual_start_ms = heartbeat_ms;
        }
        if (changed) {
            apply_state_ui();
            ESP_LOGI(TAG, "state=%s expression=%s levels=%u", current_state, tone, (unsigned)strlen(envelope));
        }
        lvgl_port_unlock();
    }
    cJSON_Delete(obj);
}

static void uart_task(void *arg)
{
    // A JSON event may span several 64-byte USB packets. Discard overlong
    // events until the next newline without interpreting their suffix.
    char line[DISPLAY_LINE_SIZE];
    uint8_t bytes[128];
    size_t used = 0;
    while (true) {
        int count = usb_serial_jtag_read_bytes(bytes, sizeof(bytes), portMAX_DELAY);
        for (int i = 0; i < count; ++i) {
            if (bytes[i] == '\n') {
                if (used && used < sizeof(line)) {
                    line[used] = 0;
                    handle_line(line);
                }
                used = 0;
            } else if (used < sizeof(line)) {
                line[used++] = (char)bytes[i];
            }
        }
    }
}

extern "C" void app_main(void)
{
    bsp_display_backlight_force_off();
    // A serial open can reset the S3. Queue the first event while the LCD
    // and power rails settle, then process it after LVGL becomes available.
    usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    cfg.rx_buffer_size = DISPLAY_LINE_SIZE * 2;
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&cfg));

    i2c_master_bus_handle_t i2c_bus_handle = bsp_i2c_init();

    ESP_ERROR_CHECK(bsp_axp2101_init(i2c_bus_handle));
    io_expander_init(i2c_bus_handle);
    bsp_display_brightness_init();
    bsp_display_set_brightness(0);
    bsp_display_init(&io_handle, &panel_handle, LCD_TRANSFER_BYTES);
    draw_boot_pattern();

    lv_port_init();

    if (!initialize_ui_with_retry()) {
        ESP_LOGE(TAG, "ui init failed after retries, restarting");
        esp_restart();
    }
    bsp_display_set_brightness(DISPLAY_BRIGHTNESS);
    backlight_enabled = true;

    xTaskCreate(startup_refresh_task, "display_startup_refresh", 4096, NULL, 5, NULL);
    xTaskCreate(uart_task, "uart_status", 6144, NULL, 8, NULL);
}
