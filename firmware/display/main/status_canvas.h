#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

// Coordinates are in panel pixels. The surface may be a single LVGL strip.
// RGB565 is stored most significant byte first, just like the ST7796 bus.
namespace status_art {
using Color = uint32_t;
constexpr Color background = 0x060b19;
constexpr int width = 320, height = 480;
constexpr int left = 24, top = 136, areaWidth = 272, areaHeight = 192;

inline Color mix(Color a, Color b, int t)
{
    constexpr Color rb = 0xff00ff, g = 0xff00;
    return ((((a & rb)*(256-t) + (b & rb)*t) >> 8) & rb) |
           ((((a & g)*(256-t) + (b & g)*t) >> 8) & g);
}

inline uint16_t rgb565(Color c)
{
    return ((c >> 8) & 0xf800) | ((c >> 5) & 0x7e0) | ((c >> 3) & 31);
}

struct Surface {
    uint8_t *pixels;
    int x0, y0, stride;
    int x1, y1, x2, y2; // exclusive upper bounds

    uint8_t *at(int x, int y) const {
        return pixels + 2*((y-y0)*stride + x-x0);
    }

    static void put(uint8_t *dst, uint16_t color, int alpha) {
        if (alpha < 256) {
            uint32_t old = (dst[0] << 8) | dst[1];
            constexpr uint32_t r=0xf800, g=0x07e0, b=31;
            color = ((((color & r)*alpha + (old & r)*(256-alpha)) >> 8) & r) |
                    ((((color & b)*alpha + (old & b)*(256-alpha)) >> 8) & b) |
                    ((((color & g)*alpha + (old & g)*(256-alpha)) >> 8) & g);
        }
        dst[0] = color >> 8;
        dst[1] = color & 255;
    }

    void mask(int x, int y, int w, int h, const uint8_t *data, Color color) const {
        for (int j = std::max(y, y1); j < std::min(y+h, y2); ++j) {
            for (int i = std::max(x, x1); i < std::min(x+w, x2); ++i) {
                int n = (j-y)*w + i-x;
                int a = (data[n/2] >> ((n & 1)*4)) & 15;
                if (a) put(at(i,j), rgb565(color), (a*256+7)/15);
            }
        }
    }
};

// One closed contour at a time. Use signed edge coverage at four subpixel
// heights, then integrate across the row. No heap, texture or frame buffer.
class Canvas {
    struct Point { float x, y; };
    Point points[128];
    int count = 0;
    int16_t coverage[width+2];
    float ox, oy, sx, sy, skew;
    float lastX, lastY;
    int xmin, xmax, ymin, ymax;

public:
    Surface surface;

    void origin(float x, float y, float scale = 1, float lean = 0, float stretch = 1) {
        ox=x; oy=y; sx=scale; sy=scale*stretch; skew=lean*scale;
    }

    Canvas &to(float x, float y) {
        float px = ox + sx*x - skew*y, py = oy + sy*y;
#ifndef ESP_PLATFORM
        assert(px >= left && px <= left+areaWidth && py >= top && py <= top+areaHeight);
        assert(count < 128);
#endif
        if (count < 128) points[count++] = {px,py};
        xmin = std::min(xmin, int(px));
        xmax = std::max(xmax, int(px)+1);
        ymin = std::min(ymin, int(py));
        ymax = std::max(ymax, int(py)+1);
        lastX=x; lastY=y;
        return *this;
    }

    Canvas &start(float x, float y) {
        count=0;
        xmin=width; xmax=0; ymin=height; ymax=0;
        return to(x,y);
    }

    Canvas &curve(float ax, float ay, float bx, float by, float x, float y, int steps=10) {
        float x0=lastX, y0=lastY;
        float dt = 1.f/steps;
        for (int i=1; i<steps; ++i) {
            float t=i*dt, u=1-t;
            to(u*u*u*x0 + 3*u*t*(u*ax+t*bx) + t*t*t*x,
               u*u*u*y0 + 3*u*t*(u*ay+t*by) + t*t*t*y);
        }
        return to(x,y);
    }

    void fill(Color upper, Color lower) {
        const int x1 = std::max(surface.x1, xmin), x2 = std::min(surface.x2, xmax);
        const int y1 = std::max(surface.y1, ymin), y2 = std::min(surface.y2, ymax);
        if (x1>=x2 || y1>=y2) return;
        // Precompute dx/dy. Only edges crossing this strip are visited.
        struct Edge { float x, dx; int start, end, sign; };
        static Edge edges[128]; // single LVGL drawing task
        int n=0;
        for (int i=0, j=count-1; i<count; j=i++) {
            Point a=points[j], b=points[i];
            int sign=1;
            if (a.y>b.y) { std::swap(a,b); sign=-1; }
            int first = int(a.y*4+.5f);
            int end = std::min(y2*4, int(b.y*4+.5f));
            if (first>=end || end<=4*y1) continue;
            float dx = (b.x-a.x)/(b.y-a.y);
            edges[n++] = {a.x+(.25f*first+.125f-a.y)*dx, dx*.25f, first, end, sign};
        }
        for (int y=y1; y<y2; ++y) {
            std::memset(coverage+xmin, 0, (xmax-xmin+2)*sizeof(coverage[0]));
            for (int i=0; i<n; ++i) {
                Edge &e = edges[i];
                int samples = std::min(e.end, 4*y+4)-std::max(e.start, 4*y);
                for (int k=0; k<samples; ++k) {
                    int sample = std::max(e.start,4*y)+k;
                    int x = int((e.x + (sample-e.start)*e.dx)*64+.5f);
                    int ix = x>>6, frac = x&63;
                    coverage[ix] += e.sign*(64-frac);
                    coverage[ix+1] += e.sign*frac;
                }
            }
            int a=0;
            uint16_t color=rgb565(mix(upper,lower,256*(y-ymin)/(ymax-ymin)));
            for (int x=xmin; x<x1; ++x) a+=coverage[x];
            uint8_t *dst=surface.at(x1,y);
            for (int x=x1; x<x2; ++x, dst+=2) {
                a+=coverage[x];
                if (a) Surface::put(dst,color,std::min(256,std::abs(a)));
            }
        }
    }

    void fill(Color color) { fill(color,color); }

    void oval(float x, float y, float rx, float ry, Color a, Color b) {
        float u=rx*.552285f, v=ry*.552285f;
        int n = rx+ry > 36 ? 10 : 5;
        start(x,y-ry).curve(x+u,y-ry,x+rx,y-v,x+rx,y,n).curve(x+rx,y+v,x+u,y+ry,x,y+ry,n)
            .curve(x-u,y+ry,x-rx,y+v,x-rx,y,n).curve(x-rx,y-v,x-u,y-ry,x,y-ry,n).fill(a,b);
    }

    void dot(float x, float y, float r, Color c) { oval(x,y,r,r,c,c); }

    void line(float x, float y, float xx, float yy, float r, Color a, Color b) {
        float dx=xx-x, dy=yy-y;
        float length=std::sqrt(dx*dx+dy*dy);
        if (length<.01f) { oval(x,y,r,r,a,b); return; }
        float u=dx*r/length, v=dy*r/length;
        int n = r > 12 ? 10 : 5;
        start(x+v,y-u).to(xx+v,yy-u)
            .curve(xx+v+u*1.333f, yy-u+v*1.333f, xx-v+u*1.333f, yy+u+v*1.333f, xx-v,yy+u,n)
            .to(x-v,y+u).curve(x-v-u*1.333f,y+u-v*1.333f,x+v-u*1.333f,y-u-v*1.333f,x+v,y-u,n)
            .fill(a,b);
    }

    void line(float x, float y, float xx, float yy, float r, Color c) {
        line(x,y,xx,yy,r,c,c);
    }
};
} // namespace status_art
