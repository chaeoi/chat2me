#include <cstdio>
#include <cstdlib>
#include "../main/status_animation.h"

using namespace status_art;

static StatusFrame sample(int index, uint32_t t, float level, int gaze) {
    auto state=index < 3 ? DisplayState(index) : index==10 ? DisplayState::Error : DisplayState::Speaking;
    auto tone=state==DisplayState::Speaking ? DisplayTone(index-3) : DisplayTone::Neutral;
    return {state,tone,t,gaze,level};
}

static uint8_t screen[2*width*height], sliced[sizeof(screen)];
static Canvas canvas;

static void paint(uint8_t *dst, const StatusFrame &f, int rows) {
    for (int i=0; i<width*height; ++i) Surface::put(dst+2*i,rgb565(background),256);
    for (int y=0; y<height; y+=rows) {
        canvas.surface={dst+y*width*2,0,y,width,0,y,width,std::min(height,y+rows)};
        chrome(canvas.surface,f);
        if (y<top+areaHeight && y+rows>top) draw(canvas,f);
    }
}

int main(int argc, char **argv) {
    if (argc==4) {
        int index=std::atoi(argv[1]), count=std::atoi(argv[2]), step=std::atoi(argv[3]);
        if (index<0 || index>10 || count<1 || step<1) return 1;
        for (int i=0; i<count; ++i) {
            uint32_t t=i*step;
            float level=4.5f+2.6f*wave(t,800)+1.9f*wave(t,320);
            StatusFrame f=sample(index,t,level,int(wave(t,4000)*11));
            paint(screen,f,height);
            if (std::fwrite(screen,1,sizeof(screen),stdout)!=sizeof(screen)) return 2;
        }
        return 0;
    }
    // Exercise all amplitudes and both listening extremes without pixel writes.
    canvas.surface={nullptr,0,0,width,0,0,0,0};
    for (int i=0; i<=10; ++i) {
        for (int t=0; t<8100; t+=11) {
            for (int k=0; k<=9; ++k) draw(canvas,sample(i,t,k,(k%2?11:-11)));
        }
        for (int t=0; t<4000; t+=113) {
            auto f=sample(i,t,9,11);
            paint(screen,f,height);
            paint(sliced,f,96);
            if (std::memcmp(screen,sliced,sizeof(screen))) {
                std::fprintf(stderr,"render differs between strips at %d/%d\n",i,t);
                return 1;
            }
        }
    }
    std::fprintf(stderr,"geometry valid for 11 animations\n");
}
