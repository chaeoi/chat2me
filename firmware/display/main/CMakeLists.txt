idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "."
    REQUIRES "esp_driver_usb_serial_jtag" "json" "esp_bsp" "esp_timer" "espressif__esp_io_expander_tca9554" "esp_lcd"
)

# Keep the per-pixel drawing loops optimized even in an IDF debug build.
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -ffast-math)
