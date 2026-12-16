"""Export a standalone gallery from the actual byte-swapped panel pixels."""
import base64
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

output = Path("build/status-animation")
output.mkdir(parents=True, exist_ok=True)
binary = output / "preview"
subprocess.run(["g++", "-std=c++11", "-O2", "-Wall", "-Wextra", "-pedantic",
                str(Path(__file__).with_suffix(".cpp")), "-o", str(binary)], check=True)
subprocess.run([str(binary)], check=True)
modes = [
    (0, "待机", "月牙与云朵慢慢浮动，星光交替明暗。"),
    (1, "倾听", "麦克风跟随说话方向，声源一侧的波纹更亮。"),
    (2, "思考", "气泡里的三个点依次跳动，等待生成回答。"),
    (3, "说话", "声波跟随声音起伏。此处用模拟响度演示。"),
    (6, "疑问", "要你补充信息时，大感叹号弹起，向两边发散光线。"),
    (8, "困惑", "没理解或无法确认时，问号轻轻左右摇摆。"),
    (7, "惊讶", "闪电快速跳动，橙色光线随之弹开。"),
    (4, "开心", "星星浮动、眨眼，周围的星光交替闪烁。"),
    (9, "庆祝", "礼花筒喷出彩带和碎纸，庆祝好消息。"),
    (5, "安慰", "大心轻轻跳两下，小心向上飘。"),
    (10, "出错", "红色叉号短促晃动后停稳，等待恢复。"),
]
gallery = []
overview = Image.new("RGB", (4*320+5*14, 3*480+4*14), "#151f35")
for pos, (index, name, description) in enumerate(modes):
    step = 120 if index == 0 else 40
    raw = subprocess.check_output([str(binary), str(index), str(4800//step), str(step)])
    frames = []
    for pixels in np.frombuffer(raw, dtype=">u2").reshape(-1, 480, 320):
        r, g, b = pixels >> 11, (pixels >> 5) & 63, pixels & 31
        rgb = np.stack([r*255//31, g*255//63, b*255//31], axis=-1)
        frames.append(Image.fromarray(rgb.astype("uint8")))
    x = 14 + (pos % 4)*334 + (167 if pos >= 8 else 0)
    overview.paste(frames[round((960 if index == 3 else 680)/step)], (x, 14+(pos//4)*494))
    stream = io.BytesIO()
    frames[0].save(stream, "WEBP", save_all=True, append_images=frames[1:],
                   lossless=True, method=2, duration=step, loop=0)
    gallery.append([name, description, base64.b64encode(stream.getvalue()).decode()])
overview.save(output / "overview.png")
(output / "preview.html").write_text("""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>小银 · 状态动画</title>
<style>
*{box-sizing:border-box}body{margin:0;display:grid;place-items:center;min-height:100svh;background:#101626;color:#f5f8ff;font:16px system-ui,sans-serif}
main{width:min(94vw,800px);display:grid;grid-template-columns:320px 1fr;gap:7%;align-items:center;padding:32px 0}
img{width:100%;height:auto;border-radius:26px;box-shadow:0 0 0 1px #34415d,0 20px 46px #04071480}
small{font-size:12px;letter-spacing:2px;color:#99aecb}h1{font-size:30px;margin:12px 0}
p{min-height:3.5em;color:#bac9e5;font-size:15px;line-height:1.75;margin:10px 0 18px}
nav{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
button{color:#dbe5fa;border:1px solid #36415a;background:#192235;font:inherit;border-radius:13px;cursor:pointer;padding:11px 5px}
button:hover{border-color:#b9daff}button[aria-pressed=true]{color:#091729;background:#a5e8ff;border-color:#a5e8ff}
@media(max-width:680px){main{grid-template-columns:1fr;gap:23px;padding:24px 12px}img{width:min(60vw,270px);margin:auto}nav{grid-template-columns:repeat(4,1fr);gap:6px}h1{font-size:22px;margin:6px 0}p{margin:6px 0 12px}}
</style>
<main><img id="screen" width="320" height="480" alt="状态屏幕"><section>
<small>小银 &nbsp; / &nbsp; 320 × 480</small><h1></h1><p></p><nav aria-label="切换动画"></nav>
</section></main>
<script>
const modes=""" + json.dumps(gallery, ensure_ascii=False) + """;
const nav=document.querySelector('nav'), panel=document.querySelector('img');
function select(i){
 const [name,desc,data]=modes[i];
 panel.src='data:image/webp;base64,'+data;
 panel.alt=name+'状态动画';
 document.querySelector('h1').textContent=name;
 document.querySelector('p').textContent=desc;
 Array.from(nav.children).forEach((b,k)=>b.setAttribute('aria-pressed',String(i===k)));
}
modes.forEach(([name],i)=>{const b=document.createElement('button');b.textContent=name;b.onclick=()=>select(i);nav.appendChild(b)});
select(4);
</script></html>""", encoding="utf-8")
