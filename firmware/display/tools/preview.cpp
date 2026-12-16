#include <cstdio>
#include <cstdlib>
#include <cassert>
#include "../main/status_animation.h"

using namespace ring;
static Geometry geometry;
static Renderer renderer;
static uint16_t screen[height*width], sliced[sizeof(screen)/2];
static uint16_t strip[width*band];

static void paint(const Motion &m, bool check) {
    renderer.profiles(m,0,angles);
    renderer.finish(m);
    renderer.rows(geometry,screen+top*width,0,width);
    if(check) {
        renderer.profiles(m,angles/2,angles);
        renderer.profiles(m,0,angles/2);
        renderer.finish(m);
        for(int y=0;y<width;y+=band) {
            int inset=margin(y), pitch=width-2*inset;
            assert(inset>=0 && pitch>=cueWidth && pitch%2==0);
            renderer.rows(geometry,strip,y,band,inset);
            for(int i=0;i<band;i++)
                std::memcpy(sliced+(y+top+i)*width+inset,strip+i*pitch,pitch*sizeof(uint16_t));
        }
        assert(!std::memcmp(screen,sliced,sizeof(screen)));
        int lit=0;
        for(int i=0;i<height*width;i++) if(screen[i]) {
            assert(i%width>0 && i%width<width-1 && i/width>top && i/width<height-top-1);
            ++lit;
        }
        assert(lit>10000);
    } else if(std::fwrite(screen,1,sizeof(screen),stdout)!=sizeof(screen)) std::exit(2);
}

int main(int argc, char **argv) {
    geometry.init();
    renderer.init();
    Motion m;
    if(argc==2 && !std::strcmp(argv[1],"--replay")) {
        int state,tone,side,level;
        while(std::scanf("%d%d%d%d",&state,&tone,&side,&level)==4) {
            m.tick(DisplayState(state),DisplayTone(tone),side<0?-1:side>0?1:0,level,40);
            paint(m,false);
        }
        return 0;
    }
    const bool check=argc==1;
    if(!check && argc!=4) return 1;
    int first=check?0:std::atoi(argv[1]),last=check?10:first;
    int count=check?54:std::atoi(argv[2]),step=check?40:std::atoi(argv[3]);
    if(first<0 || first>10 || count<1 || step<1) return 1;
    for(int index=first;index<=last;index++) {
        auto state=index<3?DisplayState(index):index==10?DisplayState::Error:DisplayState::Speaking;
        auto tone=state==DisplayState::Speaking?DisplayTone(index-3):DisplayTone::Neutral;
        for(int i=0;i<count;i++) {
            float t=i*step*.001f;
            int volume=check ? i%10 : int(5+2.6f*std::sin(tau*t/.8f)+1.9f*std::sin(tau*t/.32f));
            m.tick(state,tone,int(std::round(std::sin(tau*t/4))),volume,step);
            if(check && tone==DisplayTone::Curious) {
                if(i==7) assert(m.beat>.95f);
                if(i>26) assert(m.beat==0);
            }
            paint(m,check);
        }
    }
    if(check) std::fprintf(stderr,"geometry valid for 11 animations and strip rendering\n");
}
