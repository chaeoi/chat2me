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
#include "logo_mark_data.h"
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

static lv_color_t color_bg = lv_color_hex(0x020607);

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

static lv_obj_t *logo_img = NULL;
static lv_img_dsc_t logo_dsc = {};
static uint8_t *logo_pixels = NULL;
static void fill_logo_pixels(void)
{
    uint16_t white = lv_color_white().full;
    for (int i = 0; i < LOGO_MARK_WIDTH * LOGO_MARK_HEIGHT; i++) {
        logo_pixels[i * LV_IMG_PX_SIZE_ALPHA_BYTE + 0] = (uint8_t)(white & 0xff);
        logo_pixels[i * LV_IMG_PX_SIZE_ALPHA_BYTE + 1] = (uint8_t)((white >> 8) & 0xff);
        logo_pixels[i * LV_IMG_PX_SIZE_ALPHA_BYTE + 2] = kLogoMarkAlpha[i];
    }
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

static int wave_value(uint32_t now, uint32_t period_ms, int phase_deg, int amplitude)
{
    int angle = (int)((now * 360 / period_ms + phase_deg) % 360);
    return lv_trigo_sin((int16_t)angle) * amplitude / LV_TRIGO_SIN_MAX;
}

// Keep animated pixels in a single 272 x 192 invalidation rectangle.
static lv_obj_t *face;
static char tone[24] = "neutral";
static char envelope[321] = "";
static int gaze = 0, target_gaze = 0;
static uint32_t heartbeat_ms = 0, audio_start_ms = 0;
static int last_blink = -1;

static void stroke(lv_draw_ctx_t *ctx, int x, int y, int xx, int yy, int width, lv_color_t color)
{
    lv_draw_line_dsc_t d;
    lv_draw_line_dsc_init(&d);
    d.width = width;
    d.color = color;
    d.round_start = d.round_end = 1;
    lv_point_t a = {(lv_coord_t)x, (lv_coord_t)y}, b = {(lv_coord_t)xx, (lv_coord_t)yy};
    lv_draw_line(ctx, &d, &a, &b);
}

static void arc(lv_draw_ctx_t *ctx, int x, int y, int half, int height, int width, lv_color_t color)
{
    int px = x-half, py = y;
    for (int i = -7; i <= 8; ++i) {
        int nx = x + half*i/8, ny = y + height*(64-i*i)/64;
        stroke(ctx, px, py, nx, ny, width, color);
        px = nx;
        py = ny;
    }
}

static int blink_at(uint32_t now)
{
    int distance = abs((int)(now % 4300) - 3700);
    return distance >= 120 ? 100 : distance*100/120;
}

static void paint_face(lv_event_t *event)
{
    lv_draw_ctx_t *ctx = lv_event_get_draw_ctx(event);
    uint32_t now = lv_tick_get();
    bool speaking = !strcmp(current_state, "speaking");
    bool thinking = !strcmp(current_state, "thinking");
    bool listening = !strcmp(current_state, "listening");
    bool error = !strcmp(current_state, "error");
    bool happy = speaking && !strcmp(tone, "happy");
    bool gentle = speaking && !strcmp(tone, "gentle");
    bool curious = speaking && (!strcmp(tone, "curious") || !strcmp(tone, "surprised"));
    lv_color_t ink = lv_color_hex(error ? 0xff967d : gentle ? 0xffcb92 : thinking ? 0xc3beff :
                                curious ? 0xa8f3ae : speaking && !happy ? 0x94e2ff : 0x7dffdc);
    int dy = thinking ? -9 : happy ? wave_value(now, 1250, 0, 4) : gentle ? 4 : 0;
    int x = 160 + gaze, y = 225 + dy;
    for (int side : {-1, 1}) {
        int cx = x + side*63;
        if (error) {
            stroke(ctx,cx-18,y,cx+18,y,9,ink);
        } else if (happy) {
            arc(ctx,cx,y+5,24,-19,12,ink);
            for (int j=-1;j<=1;j++)
                stroke(ctx,cx+9*j,y+32,cx+9*j+3,y+26,5,lv_color_hex(0xff9b96));
        } else {
            int height = (listening ? 31 : curious ? 24-side*6 : gentle ? 17 : 22)*blink_at(now)/100;
            if (height < 5) stroke(ctx,cx-14,y,cx+14,y,6,ink);
            else {
                int radius = height < 14 ? height : 14;
                stroke(ctx,cx,y-height+radius,cx,y+height-radius,2*radius,ink);
                if (height>12) stroke(ctx,cx-4,y-8,cx-4,y-6,7,lv_color_white());
            }
            if (gentle) stroke(ctx,cx-side*17,y-40,cx+side*17,y-32,6,ink);
            if (curious && side==-1) arc(ctx,cx,y-45,17,-7,6,ink);
            if (listening) {
                int h=6+wave_value(now,1100,side*90+90,3);
                stroke(ctx,cx+side*35,y-h,cx+side*35,y+h,5,ink);
            }
        }
    }
    if (happy) {
        int r=8+wave_value(now,1500,0,3);
        stroke(ctx,x+98,y-32-r,x+98,y-32+r,4,lv_color_hex(0xffde89));
        stroke(ctx,x+98-r,y-32,x+98+r,y-32,4,lv_color_hex(0xffde89));
    }
    if (thinking) {
        for(int i=-1;i<=1;i++) {
            int dot = y+63+wave_value(now,920,120+i*90,6);
            stroke(ctx,x+i*21,dot,x+i*21,dot+1,9,ink);
        }
    } else if (error) {
        stroke(ctx,x,y+34,x,y+50,6,ink);
        stroke(ctx,x,y+64,x,y+65,7,ink);
    } else {
        unsigned idx = (now-audio_start_ms)/50;
        int level = speaking && idx < strlen(envelope) ? envelope[idx]-'0' : 0;
        int width=happy ? 30 : gentle ? 18 : 23;
        int lift=gentle ? 2 : happy ? 14 : 7;
        arc(ctx,x,y+47,width,lift,7,ink);
        if (level>0) arc(ctx,x,y+47,width,lift+level*(gentle ? 1 : 2),7,ink);
    }
}

static void render_face(uint32_t now)
{
    if (!face) return;
    bool idle = !strcmp(current_state,"idle");
    int blink = blink_at(now);
    int target = !strcmp(current_state,"listening") ? target_gaze : !strcmp(current_state,"thinking") ? 8 : 0;
    if (idle && last_blink == blink && gaze == target) return;
    gaze = smooth_follow(gaze,target,4);
    last_blink = blink;
    lv_obj_invalidate(face);
}


static bool create_logo_mark(int logo_x, int logo_y)
{
    size_t bytes = LV_IMG_PX_SIZE_ALPHA_BYTE * LOGO_MARK_WIDTH * LOGO_MARK_HEIGHT;
    logo_pixels = (uint8_t *)heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!logo_pixels) {
        logo_pixels = (uint8_t *)heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    }
    if (!logo_pixels) {
        ESP_LOGE(TAG, "logo allocation failed");
        return false;
    }

    fill_logo_pixels();
    logo_dsc.header.always_zero = 0;
    logo_dsc.header.w = LOGO_MARK_WIDTH;
    logo_dsc.header.h = LOGO_MARK_HEIGHT;
    logo_dsc.header.cf = LV_IMG_CF_TRUE_COLOR_ALPHA;
    logo_dsc.data_size = bytes;
    logo_dsc.data = logo_pixels;

    logo_img = lv_img_create(root);
    lv_obj_clear_flag(logo_img, LV_OBJ_FLAG_CLICKABLE | LV_OBJ_FLAG_SCROLLABLE);
    lv_img_set_src(logo_img, &logo_dsc);
    lv_img_set_pivot(logo_img, LOGO_MARK_WIDTH / 2, LOGO_MARK_HEIGHT / 2);
    lv_img_set_antialias(logo_img, true);
    lv_img_set_angle(logo_img, 0);
    lv_img_set_zoom(logo_img, 48);
    lv_obj_set_style_img_opa(logo_img, LV_OPA_COVER, 0);
    lv_obj_set_pos(logo_img, logo_x, logo_y);
    return true;
}

static void build_ui(void)
{
    root = lv_scr_act();
    lv_obj_clear_flag(root, LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_set_style_bg_opa(root, LV_OPA_COVER, 0);
    lv_obj_set_style_bg_color(root, color_bg, 0);
    lv_obj_set_style_bg_grad_dir(root, LV_GRAD_DIR_NONE, 0);

    create_logo_mark((EXAMPLE_LCD_H_RES - LOGO_MARK_WIDTH) / 2, 70 - LOGO_MARK_HEIGHT / 2);
    face = lv_obj_create(root);
    lv_obj_remove_style_all(face);
    lv_obj_set_size(face,272,192);
    lv_obj_center(face);
    lv_obj_clear_flag(face, LV_OBJ_FLAG_CLICKABLE | LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_add_event_cb(face, paint_face, LV_EVENT_DRAW_MAIN, NULL);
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
}

static void apply_state_ui(void)
{
    render_face(lv_tick_get());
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

    render_face(now);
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
        if (changed || strcmp(levels,envelope)) {
            strlcpy(tone, next_tone, sizeof(tone));
            strlcpy(envelope, levels, sizeof(envelope));
            envelope[strspn(envelope,"0123456789")] = 0;
            audio_start_ms = heartbeat_ms;
            last_blink = -1;
        }
        const char *side = field(obj, "gaze", "");
        target_gaze = !strcmp(side,"left") ? -11 : !strcmp(side,"right") ? 11 : 0;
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
    usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    cfg.rx_buffer_size = DISPLAY_LINE_SIZE * 2;
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&cfg));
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
