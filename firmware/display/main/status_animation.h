#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

enum class DisplayState { Idle, Listening, Thinking, Speaking, Error };
enum class DisplayTone { Neutral, Happy, Gentle, Curious, Surprised, Confused, Celebrate };

namespace ring {
constexpr int width = 320, height = 480, top = (height-width)/2, half = width/2;
constexpr float tau = 6.28318530718f;
constexpr int angles = 384, strands = 15, samples = 128, inner = half-samples;
constexpr int paletteSize = 128, sectors = angles/4;
constexpr float scale = 1.84f;
constexpr int band = 16, cueWidth = 76, cueHeight = 208;
static_assert(width % band == 0 && height % band == 0 && angles % 8 == 0,
              "panel strips and both profile ranges must be complete");

// Keep the black corners from the boot clear. Each strip covers the widest
// chord it can contain, rounded out to pairs of pixels for DMA.
inline int margin(int y) {
    int dy=std::max(0,std::abs(y+band/2-half)-band/2);
    int extent=int(std::ceil(std::sqrt(float(half*half-dy*dy))));
    return (half-extent)&~1;
}

inline float clip(float x) { return std::max(0.f,std::min(1.f,x)); }
inline float smooth(float x) { x=clip(x); return x*x*(3-2*x); }
inline float blend(float a,float b,float w) { return a+(b-a)*w; }
inline float bump(float t,float mid,float span) { return smooth(1-std::fabs(t-mid)/span); }

struct RGB {
    float r,g,b;
    RGB operator*(float f) const { return {r*f,g*f,b*f}; }
    RGB operator+(RGB q) const { return {r+q.r,g+q.g,b+q.b}; }
};
inline RGB mix(RGB a,RGB b,float w) { return a*(1-w)+b*w; }
inline uint16_t panelColor(int r,int g,int b) {
    return __builtin_bswap16(uint16_t((r<<11)|(g<<5)|b));
}

// State changes never restart the angular phase. Audio segments have their
// own clock so repeated heartbeats and sentence breaks cannot replay the cue.
struct Motion {
    float awake=0, listen=0, think=0, emphasis=0, joy=0, care=0, direction=0;
    float happy=0, surprised=0, confused=0, error=0;
    float phase=0, time=0, age=0, smoothAudio=0, beat=0;
    float voice[8]={};
    DisplayState previous = DisplayState::Idle;
    DisplayTone tone = DisplayTone::Neutral;

    void tick(DisplayState state, DisplayTone next, int side, int level, uint32_t ms) {
        const bool speak=state==DisplayState::Speaking;
        if(!speak) next=DisplayTone::Neutral;
        float dt=std::min<uint32_t>(ms,160)*.001f;
        age=(state==previous && tone==next) ? std::min(age+dt,10.f) : 0;
        previous=state;
        tone=next;
        time+=dt;
        if(time>=100) time-=100;
        awake=blend(awake,state!=DisplayState::Idle,state==DisplayState::Idle?.24f:.36f);
        listen=blend(listen,state==DisplayState::Listening,.24f);
        think=blend(think,state==DisplayState::Thinking,.28f);
        direction=blend(direction,state==DisplayState::Listening?float(side):0,.14f);
        emphasis=blend(emphasis,tone==DisplayTone::Curious,.29f);
        joy=blend(joy,tone==DisplayTone::Celebrate,speak?.36f:.14f);
        care=blend(care,tone==DisplayTone::Gentle,speak?.25f:.09f);
        happy=blend(happy,tone==DisplayTone::Happy,.24f);
        surprised=blend(surprised,tone==DisplayTone::Surprised,.28f);
        confused=blend(confused,tone==DisplayTone::Confused,.21f);
        error=blend(error,state==DisplayState::Error,.35f);
        for(int j=7;j;j--) voice[j]=voice[j-1];
        float target=speak?level/9.f:0;
        voice[0]=blend(voice[0],target,target>voice[0]?.70f:.32f);
        smoothAudio=blend(smoothAudio,voice[0],.33f);
        phase+=dt*(.40f+awake*.52f+think*1.12f+voice[0]*.86f-care*.27f);
        // All rates used below repeat after 1000 cycles.
        if(phase>=1000) phase-=1000;
        beat=tone==DisplayTone::Curious ? smooth(age/.14f)*(1-smooth((age-.66f)/.32f)) : 0;
    }
};

// One quadrant covers the complete panel by reflection. Allocate in PSRAM.
// Radius and angle are 8.8 fixed point. Each sample covers four pixels.
struct Coordinates {
    uint16_t radius, angle;
};
struct Geometry {
    Coordinates map[half][half];
    uint8_t cue[cueHeight][cueWidth];
    void init() {
        for(int y=0;y<half;y++) for(int x=0;x<half;x++){
            float a=x+.5f,b=y+.5f;
            float r=std::sqrt(a*a+b*b)-inner;
            map[y][x]={uint16_t(r>=0 && r<samples-1 ? int(r*256) : 0),
                       uint16_t(std::atan2(b,a)*((angles*256)/tau)+.5f)};
        }
        // The highlight only changes scale and opacity. Rasterize the
        // rounded stem, dot and glow once at the largest displayed size.
        constexpr float zoom=1.06f*scale;
        for(int y=0;y<cueHeight;y++){
            float yy=(y+.5f-cueHeight/2)/zoom;
            float dy=yy-std::max(-33.f,std::min(7.f,yy));
            float dotY=yy-32,stem=7-yy*.085f;
            for(int x=0;x<cueWidth;x++){
                float xx=(x+.5f-cueWidth/2)/zoom+yy*.075f;
                float gap=zoom*std::min(std::sqrt(xx*xx+dy*dy)-stem,
                                        std::sqrt(xx*xx+dotY*dotY)-8);
                cue[y][x]=uint8_t(208*(1-smooth((gap+1.1f)/2.2f)+.18f/(1+.008f*gap*gap))+.5f);
            }
        }
    }
};

// Build one radial brightness profile per angle, then bilinearly sample
// those profiles from two alternating DMA buffers. No framebuffer needed.
class Renderer {
    static constexpr int kernelRadius=12, kernelWidth=kernelRadius*2+1;
    uint8_t light[angles+1][samples];
    uint16_t colors[sectors][paletteSize];
    float sinus[1025];
    uint8_t kernel[16][kernelWidth];
    uint16_t halo[320];
    uint16_t fade[samples];
    uint16_t tint[paletteSize],white[paletteSize];
    uint8_t response[1024];
    int opacity=0, stride=0;

    float sine(float v) const {
        float s=v*1024.f;
        int n=int(s);
        if(s<n) --n;
        return blend(sinus[n&1023],sinus[(n&1023)+1],s-n);
    }

    void palette(int idx,RGB c) {
        int r=int(clip(c.r)*31*256),g=int(clip(c.g)*63*256),b=int(clip(c.b)*31*256);
        for(int i=0;i<paletteSize;i++){
            int t=tint[i],w=white[i];
            colors[idx][i]=panelColor((r*t+31*w+32768)>>16,
                                      (g*t+63*w+32768)>>16,
                                      (b*t+31*w+32768)>>16);
        }
    }

    void profile(int index,const Motion &m) {
        float t=m.phase,u=float(index)/angles;
        float delay=(.5f+.5f*sine(3*u-t*.17f))*6.99f;
        int ix=int(delay);
        float energy=blend(m.voice[ix],m.voice[ix+1],delay-ix);
        float x=sine(u+.25f);
        float face=clip(.5f+.5f*x*m.direction);
        float focus=face*face*m.listen;
        float travelling=.5f+.5f*sine(2*u-.53f*t);
        float crest=travelling*travelling;
        if(index%4==0){
            float rose=.5f+.5f*sine(u-.088f*t+.011f*sine(5*u+.38f*t));
            float blue=.5f+.5f*sine(u+.25f-.09f*t);
            RGB color=mix({.17f,.44f,1},{.93f,.1f,.77f},rose);
            color=mix(color,{.23f,.86f,1},(1-rose)*blue*.93f);
            color=mix(color,{1,.22f,.31f},rose*rose*(1-blue)*.82f);
            color=mix(color,mix({.12f,.29f,1},{.12f,1,.84f},.23f+.65f*face+.1f*sine(2*u-t*.2f)),m.listen);
            color=mix(color,mix({.29f,.08f,.96f},{.84f,.47f,1},crest),m.think*.92f);
            color=mix(color,mix({.99f,.27f,.10f},{1,.89f,.24f},.50f+.48f*sine(u-.38f*t)),m.emphasis*.85f);
            color=mix(color,mix({1,.15f,.56f},{1,.83f,.19f},.56f+.43f*sine(3*u-.53f*t)),m.joy);
            color=mix(color,mix({.94f,.16f,.48f},{1,.65f,.43f},.54f+.44f*sine(u+.14f*t)),m.care);
            color=mix(color,mix({1,.38f,.06f},{1,.88f,.30f},travelling),m.happy);
            color=mix(color,mix({1,.16f,.035f},{1,.88f,.42f},crest),m.surprised);
            color=mix(color,mix({.42f,.16f,1},{1,.22f,.84f},face),m.confused);
            color=mix(color,{1,.045f,.06f},m.error);
            palette(index/4,color);
        }
        float r=68+2*m.awake-8*m.think+m.listen+2.7f*sine(.31f*t)
                +4*m.smoothAudio-2*m.care+2*m.beat;
        float q=1-.39f*m.listen-.48f*m.think-.48f*m.care;
        float fold=q*(3.25f*sine(3*u+.19f*t)+3.6f*sine(4*u-.23f*t)
                      +1.85f*sine(7*u+.37f*t)+1.5f*sine(9*u-.45f*t));
        float waves=energy*(6*sine(5*u+.26f*t)+4*sine(8*u-.38f*t)+2.5f*sine(13*u+.58f*t));
        float flower=m.joy*(9*sine(5*u+.065f*t)+2*sine(10*u+.13f*t));
        float calm=m.care*(7*sine(3*u+.50f)+3*sine(2*u+.25f)+3*sine(.71f*m.time));
        float shape=fold+waves*(1-.5f*m.care-.4f*m.joy)+flower+calm+m.think*(
                    4*sine(2*u-.53f*t)+2*sine(3*u+.36f*t))+m.direction*x*6;
        shape+=m.happy*4*sine(6*u-.56f*t)+m.confused*7*x*sine(.74f*t);
        shape+=m.surprised*(7*sine(8*u+.3f*t)+9*bump(m.age,.26f,.26f));
        float center=blend(r+shape,65+2*sine(.85f*t),m.error);
        float spread=9+3.1f*sine(3*u-.35f*t)+3*focus+energy*3-2*m.think;
        float brightness=(.78f+.27f*m.awake+.32f*m.voice[0]+.16f*sine(u*5-t*.45f)+.12f*sine(3*u+.22f*t))*
                         (1+m.listen*(focus*.85f-.28f)+m.think*(crest*1.19f-.63f));
        brightness=blend(brightness,.80f+.47f*sine(.8f*t),m.error);

        // Add short radial kernels at subpixel strand positions. The padding
        // admits a complete kernel even when its center is on the outer edge.
        uint16_t row[samples+2*kernelRadius]={};
        float bend=.34f+.57f*sine(2*u+.22f*t)+.34f*sine(5*u-.17f*t);
        for(int j=0;j<strands;j++){
            float w=float(j)/(strands-1),k=2*w-1;
            float z=sine(2*u-.21f*t+.36f*w);
            float thread=k*bend+.49f*sine(4*u-.13f*t+.72f*w)+.22f*sine(7*u+.33f*t-.61f*w)
                        +.11f*sine(12*u-.27f*t+.85f*w);
            float d=center+spread*thread+(.6f+energy*1.2f)*sine(16*u+.43f*t+w);
            if(d>69){
                float ex=d-69;
                d=69+17*ex/std::sqrt(289+ex*ex);
            }
            int position=int((d*scale-inner)*16+.5f);
            if(position<0 || position>=samples*16) continue;
            float edge=j==0||j==strands-1?1.f:0;
            int weight=int(96*(.28f+.24f*z*z+.48f*edge)*(.88f+.12f*sine(9*u+.34f*t+1.4f*w)));
            const uint8_t *weights=kernel[position&15];
            uint16_t *dst=row+(position>>4);
            for(int n=0;n<kernelWidth;n++) dst[n]+=weight*weights[n];
        }
        int gain=int(brightness*256);
        int middle=int(center*scale+.5f)-inner;
        for(int i=0;i<samples;i++){
            int dist=std::min(319,std::abs(middle-i));
            int sum=row[i+kernelRadius]+halo[dist];
            int value=(((sum*gain)>>8)*fade[i]+8192)>>14;
            light[index][i]=response[std::min(1023,value)];
        }
    }

    inline uint16_t pixel(int a, unsigned radius) const {
        int index=a>>8,frac=a&255,dr=radius&255;
        const uint8_t *row=&light[index][radius>>8];
        int low=row[0]*(256-dr)+row[1]*dr;
        const uint8_t *next=&light[index+1][radius>>8];
        int high=next[0]*(256-dr)+next[1]*dr;
        int intensity=(low*(256-frac)+high*frac+32768)>>16;
        return colors[index>>2][intensity];
    }

    void punctuation(const Geometry &g,uint16_t *center,int y) const {
        if(!opacity) return;
        unsigned row=(cueHeight*128+y*stride+stride/2)>>8;
        if(row>=cueHeight) return;
        float f=clip(.55f+y/129.f);
        int green=int(63*(.93f-.44f*f)+.5f), blue=int(31*(.59f-.52f*f)+.5f);
        for(int x=-cueWidth/2;x<cueWidth/2;x++){
            unsigned col=(cueWidth*128+x*stride+stride/2)>>8;
            if(col>=cueWidth) continue;
            int glow=g.cue[row][col]*opacity;
            if(glow<512) continue;
            uint16_t c=__builtin_bswap16(center[x]);
            center[x]=panelColor(std::min(31,(c>>11)+((glow*31+32768)>>16)),
                     std::min(63,((c>>5)&63)+((glow*green+32768)>>16)),
                     std::min(31,(c&31)+((glow*blue+32768)>>16)));
        }
    }

public:
    void init() {
        for(int i=0;i<=1024;i++) sinus[i]=std::sin(tau*i/1024.f);
        for(int f=0;f<16;f++) for(int i=0;i<kernelWidth;i++){
            float q=(i-kernelRadius-f/16.f)/scale;
            kernel[f][i]=uint8_t(36*(.68f/(1+1.75f*q*q)+.18f/(1+.18f*q*q))+.5f);
        }
        for(int i=0;i<320;i++) halo[i]=uint16_t(637.f/(1+.0068f*i*i/(scale*scale))+.5f);
        for(int i=0;i<samples;i++){
            float d=(i+inner)/scale;
            fade[i]=uint16_t(256*smooth((85.8f-d)/6)*smooth((d-20)/16));
        }
        for(int i=0;i<1024;i++){
            float a=i*(64*.76f/(36*96));
            float l=a*(2.3f+a);
            response[i]=uint8_t(.5f+127*l/(1+l));
        }
        for(int i=0;i<paletteSize;i++){
            float l=i/127.f;
            float a=std::sqrt(1.15f*1.15f+l/std::max(.0001f,1-l))-1.15f;
            float w=.62f*a*a/(2.8f+a*a);
            tint[i]=uint16_t(256*(1-w)*l+.5f);
            white[i]=uint16_t(65535*w*l+.5f);
        }
    }

    // The two halves write disjoint rows of light and colors. Both must
    // complete before closing the seam or sampling the first pixel.
    void profiles(const Motion &m, int begin, int end) {
        for(int i=begin;i<end;i++) profile(i,m);
    }

    void finish(const Motion &m) {
        opacity=m.beat>.01f ? int(m.beat*65536/208+.5f) : 0;
        float zoom=.99f*m.beat+.07f*bump(m.age,.19f,.095f);
        stride=opacity ? int(256*1.06f/zoom+.5f) : 0;
        std::memcpy(light[angles],light[0],samples);
    }

    void rows(const Geometry &geometry,uint16_t *out,int start,int count,int inset=0) const {
        int extent=half-inset;
        for(int y=start;y<start+count;y++,out+=2*extent){
            const auto *map=geometry.map[y<half?half-y-1:y-half];
            int sign=y<half?-1:1;
            int origin=y<half?angles*256:0;
            for(int i=0;i<extent;i++){
                unsigned r=map[i].radius;
                if(!r){
                    out[extent+i]=out[extent-1-i]=0;
                    continue;
                }
                int a=sign*map[i].angle;
                out[extent+i]=pixel(origin+a,r);
                out[extent-1-i]=pixel(angles*128-a,r);
            }
            punctuation(geometry,out+extent,y-half);
        }
    }
};
} // namespace ring
