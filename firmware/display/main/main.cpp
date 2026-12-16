#include <cstdio>
#include <cstring>
#include <new>
#include "cJSON.h"
#include "driver/usb_serial_jtag.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "bsp_axp2101.h"
#include "bsp_display.h"
#include "bsp_i2c.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_io_expander_tca9554.h"
#include "esp_lcd_panel_ops.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "status_animation.h"

namespace {
using ring::band;
constexpr int transfer_bytes = ring::width * band * sizeof(uint16_t);
constexpr int line_size = 1024;
constexpr auto TAG = "chat2me_display";

esp_io_expander_handle_t expander_handle;
esp_lcd_panel_io_handle_t io_handle;
esp_lcd_panel_handle_t panel_handle;
SemaphoreHandle_t dma_done, state_lock, profiles_done;
TaskHandle_t render_task, worker;
uint16_t *buffers[2];
ring::Renderer renderer;
ring::Motion motion;
ring::Geometry *geometry;

struct Status {
    DisplayState state=DisplayState::Idle;
    DisplayTone tone=DisplayTone::Neutral;
    int side=0;
    uint32_t heartbeat=0, changed=0, start=0;
    char levels[321]={};
    char id[40]={};
} status;

uint32_t clock_ms() { return uint32_t(esp_timer_get_time()/1000); }

void io_expander_init(i2c_master_bus_handle_t bus_handle)
{
    ESP_ERROR_CHECK(esp_io_expander_new_i2c_tca9554(
        bus_handle, ESP_IO_EXPANDER_I2C_TCA9554_ADDRESS_000, &expander_handle));
    ESP_ERROR_CHECK(esp_io_expander_set_dir(expander_handle, IO_EXPANDER_PIN_NUM_1, IO_EXPANDER_OUTPUT));
    ESP_ERROR_CHECK(esp_io_expander_set_level(expander_handle, IO_EXPANDER_PIN_NUM_1, 0));
    vTaskDelay(pdMS_TO_TICKS(100));
    ESP_ERROR_CHECK(esp_io_expander_set_level(expander_handle, IO_EXPANDER_PIN_NUM_1, 1));
    vTaskDelay(pdMS_TO_TICKS(200));
}

const char *field(cJSON *obj, const char *name)
{
    const char *s = cJSON_GetStringValue(cJSON_GetObjectItemCaseSensitive(obj, name));
    return s ? s : "";
}

DisplayTone parse_tone(const char *tone)
{
    if (!strcmp(tone,"happy")) return DisplayTone::Happy;
    if (!strcmp(tone,"gentle")) return DisplayTone::Gentle;
    if (!strcmp(tone,"curious")) return DisplayTone::Curious;
    if (!strcmp(tone,"surprised")) return DisplayTone::Surprised;
    if (!strcmp(tone,"confused")) return DisplayTone::Confused;
    if (!strcmp(tone,"celebrate")) return DisplayTone::Celebrate;
    return DisplayTone::Neutral;
}

void handle_line(const char *line)
{
    cJSON *obj=cJSON_Parse(line);
    if (!obj) return;
    const char *name=field(obj,"state");
    DisplayState state;
    if (!strcmp(name,"speaking")) state=DisplayState::Speaking;
    else if (!strcmp(name,"listening")) state=DisplayState::Listening;
    else if (!strcmp(name,"thinking")) state=DisplayState::Thinking;
    else if (!strcmp(name,"error")) state=DisplayState::Error;
    else if (!strcmp(name,"idle")) state=DisplayState::Idle;
    else { cJSON_Delete(obj); return; }

    const char *expression=field(obj,"expression");
    DisplayTone tone=state==DisplayState::Speaking ? parse_tone(expression) : DisplayTone::Neutral;
    const char *gaze=field(obj,"gaze");
    int side=!strcmp(gaze,"left") ? -1 : !strcmp(gaze,"right") ? 1 : 0;
    const char *levels=field(obj,"levels"), *id=field(obj,"playback_id");
    size_t count=std::min(sizeof(status.levels)-1,strspn(levels,"0123456789"));

    xSemaphoreTake(state_lock,portMAX_DELAY);
    const uint32_t now=clock_ms();
    bool changed=state!=status.state || tone!=status.tone;
    bool wake=status.state==DisplayState::Idle && state!=DisplayState::Idle;
    bool started=changed || (id[0] && strncmp(id,status.id,sizeof(status.id)-1)) ||
                 strlen(status.levels)!=count || memcmp(levels,status.levels,count);
    if (started) {
        memcpy(status.levels,levels,count);
        status.levels[count]=0;
        strlcpy(status.id,id,sizeof(status.id));
        status.start=now;
    }
    if (state!=status.state) status.changed=now;
    status.heartbeat=now;
    status.state=state;
    status.tone=tone;
    status.side=side;
    xSemaphoreGive(state_lock);
    if(wake) xTaskNotifyGive(render_task);
    if(changed || started) {
        ESP_LOGI(TAG,"state=%s expression=%s levels=%u gaze=%d",name,
                 *expression?expression:"neutral",unsigned(count),side);
    }
    cJSON_Delete(obj);
}

void uart_task(void *)
{
    char line[line_size];
    uint8_t bytes[128];
    size_t used=0;
    while(true) {
        int count=usb_serial_jtag_read_bytes(bytes,sizeof(bytes),portMAX_DELAY);
        for(int i=0;i<count;i++) {
            if(bytes[i]=='\n') {
                if(used && used<sizeof(line)) {
                    line[used]=0;
                    handle_line(line);
                }
                used=0;
            } else if(used<sizeof(line)) {
                line[used++]=char(bytes[i]);
            }
        }
    }
}

bool IRAM_ATTR transfer_complete(esp_lcd_panel_io_handle_t,esp_lcd_panel_io_event_data_t *,void *)
{
    BaseType_t wake=pdFALSE;
    xSemaphoreGiveFromISR(dma_done,&wake);
    return wake==pdTRUE;
}

void wait_transfer()
{
    ESP_ERROR_CHECK(xSemaphoreTake(dma_done,pdMS_TO_TICKS(500))==pdTRUE ? ESP_OK : ESP_ERR_TIMEOUT);
}

void send_band(int y,uint16_t *pixels,int inset=0)
{
    ESP_ERROR_CHECK(esp_lcd_panel_draw_bitmap(panel_handle,inset,y,ring::width-inset,y+band,pixels));
}

void sample(ring::Motion &m, uint32_t &last)
{
    xSemaphoreTake(state_lock,portMAX_DELAY);
    const uint32_t now=clock_ms();
    if((status.state==DisplayState::Thinking && now-status.changed>15000) ||
       (status.state!=DisplayState::Idle && now-status.heartbeat>6000)) {
        status=Status{};
        status.changed=now;
    }
    unsigned index=(now-status.start)/50;
    int level=index<strlen(status.levels) ? status.levels[index]-'0' : 0;
    auto state=status.state;
    auto tone=status.tone;
    int side=status.side;
    xSemaphoreGive(state_lock);
    m.tick(state,tone,side,level,now-last);
    last=now;
}

void profile_task(void *)
{
    while(true) {
        ulTaskNotifyTake(pdTRUE,portMAX_DELAY);
        renderer.profiles(motion,ring::angles/2,ring::angles);
        xSemaphoreGive(profiles_done);
    }
}

void draw_task(void *)
{
    int margins[ring::width/band];
    unsigned pixels=0;
    for(int y=0;y<ring::width;y+=band) {
        int inset=ring::margin(y);
        margins[y/band]=inset;
        pixels+=band*(ring::width-2*inset);
    }
    uint32_t last=clock_ms()-40;
    uint32_t start=0,previous=0,count=0,peak=0,cost=0,prep=0;
    bool first=true;
    TickType_t deadline=xTaskGetTickCount();
    while(true) {
        uint32_t begin=clock_ms();
        sample(motion,last);
        // Both cores read the same snapshot until the second half is ready.
        xTaskNotifyGive(worker);
        renderer.profiles(motion,0,ring::angles/2);
        xSemaphoreTake(profiles_done,portMAX_DELAY);
        renderer.finish(motion);
        uint32_t ready=clock_ms();
        for(int y=0;y<ring::width;y+=band) {
            uint16_t *buf=buffers[(y/band)%2];
            int inset=margins[y/band];
            renderer.rows(*geometry,buf,y,band,inset);
            if(y) wait_transfer();
            send_band(y+ring::top,buf,inset);
        }
        wait_transfer();
        uint32_t now=clock_ms();
        if(first) {
            bsp_display_set_brightness(100);
            ESP_LOGI(TAG,"ring ready, internal free=%u",unsigned(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
            first=false;
            start=now;
        } else {
            ++count;
            peak=std::max(peak,now-previous);
            cost+=now-begin;
            prep+=ready-begin;
            if(now-start>=3000) {
                ESP_LOGI(TAG,"refresh: frames=%u span=%u peak=%u draw=%u prep=%u px=%u",
                    unsigned(count),unsigned(now-start),unsigned(peak),unsigned(cost/count),
                    unsigned(prep/count),pixels);
                start=now;
                count=peak=cost=prep=0;
            }
        }
        previous=now;
        // A notification interrupts the idle delay immediately on wake.
        bool idle=motion.previous==DisplayState::Idle && motion.age>.6f;
        deadline+=pdMS_TO_TICKS(idle?120:40);
        int32_t ticks=int32_t(deadline-xTaskGetTickCount());
        if(ticks>0) {
            if(ulTaskNotifyTake(pdTRUE,ticks)) deadline=xTaskGetTickCount();
        } else {
            deadline=xTaskGetTickCount();
            taskYIELD();
        }
    }
}
} // namespace

extern "C" void app_main(void)
{
    bsp_display_backlight_force_off();
    // Opening the USB serial port may reset the S3. Buffer the first
    // heartbeat while power, panel and the coordinate map are coming up.
    usb_serial_jtag_driver_config_t cfg=USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    cfg.rx_buffer_size=line_size*2;
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&cfg));

    i2c_master_bus_handle_t bus=bsp_i2c_init();
    ESP_ERROR_CHECK(bsp_axp2101_init(bus));
    io_expander_init(bus);
    bsp_display_brightness_init();
    bsp_display_set_brightness(0);
    bsp_display_init(&io_handle,&panel_handle,transfer_bytes);

    state_lock=xSemaphoreCreateMutex();
    dma_done=xSemaphoreCreateBinary();
    profiles_done=xSemaphoreCreateBinary();
    ESP_ERROR_CHECK(state_lock && dma_done && profiles_done ? ESP_OK : ESP_ERR_NO_MEM);
    esp_lcd_panel_io_callbacks_t callbacks={};
    callbacks.on_color_trans_done=transfer_complete;
    ESP_ERROR_CHECK(esp_lcd_panel_io_register_event_callbacks(io_handle,&callbacks,nullptr));
    for(auto &buf:buffers) {
        buf=static_cast<uint16_t *>(heap_caps_calloc(1,transfer_bytes,MALLOC_CAP_DMA|MALLOC_CAP_INTERNAL));
        ESP_ERROR_CHECK(buf ? ESP_OK : ESP_ERR_NO_MEM);
    }
    for(int y=0;y<ring::height;y+=band) {
        send_band(y,buffers[0]);
        wait_transfer();
    }
    void *storage=heap_caps_malloc(sizeof(ring::Geometry),MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    ESP_ERROR_CHECK(storage ? ESP_OK : ESP_ERR_NO_MEM);
    geometry=new(storage) ring::Geometry;
    geometry->init();
    renderer.init();
    ESP_ERROR_CHECK(xTaskCreatePinnedToCore(profile_task,"profiles",4096,nullptr,4,&worker,0)==pdPASS
                    ? ESP_OK : ESP_ERR_NO_MEM);
    ESP_ERROR_CHECK(xTaskCreatePinnedToCore(draw_task,"ring",6144,nullptr,4,&render_task,1)==pdPASS
                    ? ESP_OK : ESP_ERR_NO_MEM);
    ESP_ERROR_CHECK(xTaskCreate(uart_task,"uart_status",6144,nullptr,8,nullptr)==pdPASS
                    ? ESP_OK : ESP_ERR_NO_MEM);
}
