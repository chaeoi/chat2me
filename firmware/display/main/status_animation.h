#pragma once
#include "status_canvas.h"
#include "status_labels.h"

enum class DisplayState { Idle, Listening, Thinking, Speaking, Error };
enum class DisplayTone { Neutral, Happy, Gentle, Curious, Surprised, Confused, Celebrate };

struct StatusFrame {
    DisplayState state;
    DisplayTone tone;
    uint32_t elapsed;
    int gaze;
    float level; // 0..9, smoothed on the display clock
};

namespace status_art {
constexpr Color ice = 0xcaffff, mint = 0x49ffce, gold = 0xffdb51;
constexpr Color sky = 0x66cbff, pink = 0xff77ac, lilac = 0xbb91ff;

inline float wave(uint32_t t, int period, float phase=0)
{
    return std::sin((float(t%period)/period+phase)*6.2831853f);
}

inline float pulse(float t)
{
    float p = std::max(0.f, 1.f-std::abs(t));
    return p*p*(3-2*p);
}

inline Color accent(const StatusFrame &f)
{
    switch (f.state) {
    case DisplayState::Idle: return 0x9caaff;
    case DisplayState::Listening: return mint;
    case DisplayState::Thinking: return lilac;
    case DisplayState::Error: return 0xff786b;
    default:
        switch (f.tone) {
        case DisplayTone::Curious:
        case DisplayTone::Happy: return gold;
        case DisplayTone::Confused: return lilac;
        case DisplayTone::Surprised: return 0xff905b;
        case DisplayTone::Gentle: return pink;
        case DisplayTone::Celebrate: return 0xff92d0;
        default: return sky;
        }
    }
}

inline void chrome(const Surface &s, const StatusFrame &f)
{
    s.mask(130, 53, 60, 32, logoMask, 0xb7c4dd);
    s.mask(108, 367, 104, 32, labelMask+int(f.state)*104*16,
           mix(accent(f),0xffffff,110));
}

inline void glint(Canvas &p, float x, float y, float r, Color c)
{
    float w=r*.83f, b=r*.18f;
    p.start(x,y-r).curve(x+b,y-b,x+b,y-b,x+w,y,5)
     .curve(x+b,y+b,x+b,y+b,x,y+r,5).curve(x-b,y+b,x-b,y+b,x-w,y,5)
     .curve(x-b,y-b,x-b,y-b,x,y-r,5).fill(c);
}

inline void night(Canvas &p, uint32_t t)
{
    float rise=wave(t,4000);
    // Moon and two independently moving layers of cloud.
    p.start(-6,-64).curve(-39,-42,-23,14,30,11,16)
     .curve(46,11,49,6,45,17).curve(23,67,-62,56,-66,-6,20)
     .curve(-68,-41,-42,-68,-10,-70,14).curve(-4,-71,-2,-67,-6,-64,4)
     .fill(0xfff7a4,0xffa636);
    p.line(-47,-31,-40,-40,4,0xfffce4);
    p.dot(-31,-47,3,0xfffce4);
    glint(p,16,-26,15+rise*4,0xffef99);
    glint(p,-94,-21,10-rise*3,sky);
    glint(p,92,4,10+rise*3,0xf5c1ff);
    p.dot(-85,20,3,lilac);
    p.dot(35,-5,2.5f,ice);
    float x=8*wave(t,8000);
    p.start(x-34,55).curve(x-68,54,x-58,12,x-33,16)
     .curve(x-25,-16,x+18,-8,x+22,18).curve(x+46,14,x+52,54,x+23,55)
     .fill(0x9aa9ff,0x5352cb);
    p.start(0,68).curve(-31,68,-31,30,0,30)
     .curve(7,-3,58,1,57,35).curve(80,31,86,67,61,68)
     .fill(0xe4f6ff,0x88aaff);
    for (int i=0; i<2; ++i) {
        float z=9+i*4, xx=49+i*29, yy=-36-i*22+5*wave(t,4000,i*.25f);
        Color c=i ? 0x9eaaff : 0xe7eeff;
        p.line(xx-z*.77f,yy-z,xx+z*.8f,yy-z,2.7f,c);
        p.line(xx+z*.8f,yy-z,xx-z*.77f,yy+z,2.7f,c);
        p.line(xx-z*.77f,yy+z,xx+z*.8f,yy+z,2.7f,c);
    }
}

inline void listen(Canvas &p, uint32_t t, int gaze)
{
    for (int side : {-1,1}) {
        for (int i=0; i<3; ++i) {
            float phase=float((t+i*400)%1200)/1200;
            float radius=54+phase*52, h=10+phase*28;
            float x=side*radius, u=side*h*.46f;
            int strength=int((side*gaze<0 ? 105 : 254)*pulse(2*phase-1));
            Color c=mix(background,mint,strength);
            p.start(x,-14-h).curve(x+u,-14-h*.5f,x+u,-14+h*.5f,x,-14+h)
             .curve(x-side*3,-8+h,x-side*11,-13+h,x-side*8,-18+h,5)
             .curve(x+u-side*10,-14+h*.45f,x+u-side*10,-14-h*.45f,x-side*8,-10-h)
             .curve(x-side*11,-15-h,x-side*3,-20-h,x,-14-h,5).fill(c);
        }
    }
    p.line(0,39,0,66,7,0x1bc8ca);
    p.line(-23,67,23,67,6,0x45fadd,0x16b8c5);
    p.start(-51,-6).curve(-51,-15,-38,-15,-38,-6,6)
     .curve(-38,49,38,49,38,-6,20).curve(38,-15,51,-15,51,-6,6)
     .curve(51,66,-51,66,-51,-6,22).fill(ice,0x15dfc3);
    p.line(0,-42,0,-8,28,0x9effe1,0x0dc1c0);
    p.line(-15,-48,-10,-54,3.8f,0xeefffa);
    for (int i=-1; i<=1; ++i) p.line(i*11,-19,i*11,-7,2.7f,0x096476);
}

inline void think(Canvas &p, uint32_t t)
{
    p.start(-10,43).curve(-20,54,-38,65,-60,66)
     .curve(-65,66,-66,62,-62,57,5).curve(-54,46,-53,36,-53,31,5)
     .curve(-105,4,-86,-64,0,-64,22).curve(111,-64,110,50,-10,43,26)
     .fill(0xe1d8ff,0x9365ff);
    p.line(-54,-33,-42,-40,3.5f,0xf6f1ff);
    for (int i=-1; i<=1; ++i) {
        float v=pulse((float((t+1100-i*180)%1440)-320)/310);
        p.dot(i*35,-6-14*v,10+2*v,mix(0x432282,0x331774,int(256*v)));
    }
    glint(p,93,-48,11+wave(t,1440)*4,ice);
    glint(p,-97,20,9-wave(t,1440)*4,lilac);
}

inline void talk(Canvas &p, uint32_t t, float level)
{
    for (int i=-6; i<=6; ++i) {
        float taper=1-std::abs(i)*.138f;
        float carrier=.67f+.23f*wave(t,800,-i*.13f)+.10f*wave(t,480,i*.18f);
        float h=1+taper*(6+level*7.5f)*carrier;
        int k=(i+6)*256/12;
        p.line(i*19,-h,i*19,h,6.7f,mix(0x6affc5,0xc0adff,k),mix(0x09d6ca,0x8054ff,k));
    }
}

inline void rays(Canvas &p, float d, Color color)
{
    for (int side : {-1,1}) {
        float x=side*(60+9*d);
        p.line(x,-29,x+side*(20+9*d),-48-6*d,5.5f,color);
        p.line(x+10*side,-3,x+side*(36+7*d),-6,5.5f,color);
        p.line(x+4*side,22,x+side*(19+8*d),33+5*d,4.7f,color);
    }
}

inline void attention(Canvas &p, uint32_t t, float level)
{
    float pop=pulse((float(t%1600)-250)/240);
    rays(p,pop+level*.045f,0xffb330);
    p.start(-29,-51).curve(-33,-84,33,-84,29,-51,18).to(18,9)
     .curve(14,32,-14,32,-18,9,14).fill(0xfff989,0xffac13);
    p.line(-15,-51,-12,-30,4.5f,0xfffce8);
    float y=53+pop*4;
    p.oval(0,y,21,20,0xffed56,0xff9827);
    p.dot(-7,y-7,4.6f,0xfffac3);
}

inline void question(Canvas &p, uint32_t t)
{
    p.start(-52,-36).curve(-45,-91,54,-89,54,-35,26)
     .curve(54,4,17,-2,14,18,14).curve(10,36,-20,32,-19,12)
     .curve(-18,-16,18,-15,18,-36,12).curve(18,-56,-14,-56,-18,-31,12)
     .curve(-21,-12,-56,-16,-52,-36).fill(0xefd1ff,0x985aff);
    p.line(-34,-43,-25,-53,4,0xffefff);
    p.oval(-3,55,19,18,0xd1a1ff,0x9664ff);
    p.dot(-10,49,4,0xf9ddff);
    float drift=wave(t,1800);
    p.line(-78,4,-92,2+4*drift,4.5f,lilac);
    p.line(-73,22,-86,32+4*drift,4.5f,sky);
    glint(p,80,-44+drift*6,12+drift*4,0xffd973);
    p.dot(66,-16,4,0x9acfff);
}

inline void bolt(Canvas &p, uint32_t t)
{
    float burst=pulse((float(t%1200)-230)/220);
    rays(p,burst,0xff7556);
    p.start(3,-68).curve(11,-78,19,-77,28,-77,4).to(46,-77)
     .curve(54,-77,55,-71,50,-64,4).to(15,-14).to(45,-14)
     .curve(57,-14,56,-7,49,0,4).to(-25,74)
     .curve(-32,81,-39,77,-36,68,5).to(-15,14).to(-46,14)
     .curve(-56,14,-57,8,-51,0,5).fill(0xfffa86,0xff5d25);
    p.line(12,-59,-13,-29,4.6f,0xffffda);
}

inline void star(Canvas &p, uint32_t t)
{
    p.start(-15,-60).curve(-7,-80,7,-80,15,-60).to(30,-32).to(61,-27)
     .curve(81,-24,83,-11,69,2).to(46,24).to(51,53)
     .curve(55,74,43,78,26,69).to(0,55).to(-26,69)
     .curve(-43,78,-55,74,-51,53).to(-46,24).to(-69,2)
     .curve(-83,-11,-81,-24,-61,-27).to(-30,-32).fill(0xfff795,0xffa31a);
    p.line(-12,-38,-4,-54,4,0xffffdc);
    float wink=pulse((float(t%2400)-1320)/115);
    for (int side : {-1,1}) {
        int x=side*21;
        p.oval(x,2,5.7f,9-6*wink,0x56223f,0x56223f);
        p.oval(x*1.5f,14,7,4,0xff8664,0xff8151);
    }
    p.start(-10,13).curve(-7,10,-4,15,0,15,5).curve(4,15,7,10,10,13,5)
     .curve(9,28,-9,28,-10,13).fill(0x672435);
    glint(p,-92,-42,13+wave(t,1200)*4,0xffad59);
    glint(p,95,20,16-wave(t,1200)*5,ice);
    glint(p,69,-56,8+wave(t,1200)*3,0xffd755);
}

inline void heart(Canvas &p, Color a, Color b)
{
    p.start(0,-41).curve(-34,-91,-99,-39,-69,8,22)
     .curve(-52,35,-14,63,0,67,12).curve(14,63,52,35,69,8,12)
     .curve(99,-39,34,-91,0,-41,22).fill(a,b);
}

inline void comfort(Canvas &p, uint32_t t, float y, float scale)
{
    float beat=float(t%1800);
    float growth=.086f*pulse((beat-200)/190)+.052f*pulse((beat-490)/145);
    p.origin(160,y,scale*(.95f+growth));
    heart(p,0xffb3cd,0xff306f);
    p.start(-60,-22).curve(-59,-39,-36,-52,-30,-41)
     .curve(-27,-34,-48,-34,-51,-20).curve(-54,-13,-61,-15,-60,-22,5).fill(0xffedf5);
    p.dot(-56,-6,4,0xffeff4);
    for (int side : {-1,1}) {
        float cycle=float((t+(side+1)*600)%2400)/2400;
        float size=.22f*pulse(2*cycle-1);
        p.origin(160+side*(97+6*wave(t,2400)),y+51-110*cycle,scale*size,side*.18f);
        heart(p,0xffc7ea,0xff6fa3);
    }
}

inline void celebrate(Canvas &p, uint32_t t)
{
    float recoil=pulse((float(t%1600)-280)/240);
    // Tapered party horn with alternating bands and a dark inner rim.
    p.start(-85,65).to(-47,-24).to(12,35).to(-77,73)
     .curve(-86,76,-88,74,-85,65,5).fill(0xffed72,0xff9339);
    p.start(-73,37).to(-65,18).to(-30,53).to(-49,61).fill(0xf95a9c);
    p.start(-57,0).to(-49,-19).to(8,38).to(-11,46).fill(0xff5c99);
    p.start(-50,-22).curve(-37,-39,30,23,13,38,18)
     .curve(0,51,-66,-11,-50,-22,18).fill(0xffbbd0,0xff6582);
    p.start(-42,-17).curve(-32,-26,17,20,8,30,18)
     .curve(-3,38,-52,-9,-42,-17,18).fill(0x692456,0xb63b69);
    p.start(-17,5).curve(-8,-28,25,-10,31,-38).curve(37,-60,53,-59,68,-53)
     .to(65,-43).curve(49,-49,44,-45,40,-32).curve(30,-1,2,-19,-17,5).fill(0x89ffe6,0x17dfca);
    p.start(-20,0).curve(3,-36,-30,-39,-5,-69).to(4,-63)
     .curve(-19,-38,16,-28,-20,0).fill(0xffe86d,0xff9267);
    p.start(1,11).curve(41,-6,41,40,70,23).to(76,31)
     .curve(37,54,34,8,1,11).fill(0xff82cd,0xd462ff);
    static const float pos[][2]={{-86,-37},{-43,-59},{17,-75},{65,-19},{94,7},
                                 {83,50},{33,60},{49,9},{99,-51},{-101,11}};
    static const Color colors[]={mint, pink, gold, sky, lilac};
    for (int i=0; i<10; ++i) {
        float phase=float((t+i*310)%1600)/1600;
        float dist=.82f+.23f*phase;
        float x=-11+(pos[i][0]+11)*dist, y=pos[i][1]*dist-8*recoil+6*phase*phase;
        float r=(.25f+.75f*std::sin(phase*3.14159f))*(i%3==0 ? 12 : 5);
        Color c=mix(background,colors[i%5],int(120+136*pulse(2*phase-1)));
        if (i%3==0) glint(p,x,y,r,c);
        else p.line(x,y,x+wave(t,800,i*.3f)*8,y+wave(t,800,i*.3f+.25f)*8,r*.8f,c);
    }
}

inline void error(Canvas &p, uint32_t t)
{
    p.start(-28,-73).to(28,-73).to(73,-28).to(73,28).to(28,73).to(-28,73)
     .to(-73,28).to(-73,-28).fill(0xff8e6e,0xef3052);
    p.line(-25,-25,25,25,11,0xfff4ea);
    p.line(25,-25,-25,25,11,0xfff4ea);
    for (int side : {-1,1}) {
        float x=side*(96+4*wave(t,1600));
        p.line(x,-9,x,9,4,0xff745e);
    }
}

inline void draw(Canvas &p, const StatusFrame &f)
{
    uint32_t t=f.elapsed;
    float enter=std::max(0.f,1.f-t/220.f);
    float scale=1-.32f*enter*enter+.045f*pulse((float(t)-225)/115);
    float y=232+enter*enter*12;
    float audio=f.level*.005f;
    p.origin(160,y,scale);
    switch (f.state) {
    case DisplayState::Idle:
        p.origin(160,y+5*wave(t,4000),scale);
        return night(p,t);
    case DisplayState::Listening:
        p.origin(160+f.gaze,y+2*wave(t,2400),scale);
        return listen(p,t,f.gaze);
    case DisplayState::Thinking:
        p.origin(160,y+4*wave(t,2880),scale);
        return think(p,t);
    case DisplayState::Error:
        p.origin(160+7*wave(t,140)*std::max(0.f,1-t/540.f),y,scale);
        return error(p,t);
    case DisplayState::Speaking: break;
    }
    switch (f.tone) {
    case DisplayTone::Curious:
        p.origin(160,y,scale+audio,.11f*wave(t,1600));
        return attention(p,t,f.level);
    case DisplayTone::Confused:
        p.origin(160,y+3*wave(t,1800),scale+audio,.23f*wave(t,1800));
        return question(p,t);
    case DisplayTone::Surprised:
        p.origin(160,y-4*wave(t,1200),scale+audio);
        return bolt(p,t);
    case DisplayTone::Happy:
        p.origin(160,y+6*wave(t,1200),scale+audio,.12f*wave(t,2400));
        return star(p,t);
    case DisplayTone::Gentle:
        return comfort(p,t,y,scale+audio);
    case DisplayTone::Celebrate:
        p.origin(160,y,scale+audio);
        return celebrate(p,t);
    default: return talk(p,t,f.level);
    }
}
} // namespace status_art
