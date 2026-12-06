"""Render recorded stdout into an image; progress bars and runtime warnings are omitted."""
from pathlib import Path
import re
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parent
PREFIXES={
1:r'LAB|Batch:|Stochastic:|Mini-batch:|SGD momentum |Nesterov |Adam |RMSprop |Plain:|Dropout:|L2:|Augmentation:|Early stopping:|Residual:',
2:r'LAB|Input |3x3,|2x2 |Hub |CNN |\s*\[',
3:r'LAB|Plain:|Residual|Grad-CAM:|Warmup frozen|Frozen features:|Partial fine-tuning:',
4:r'LAB|Mean embedding|Multi-kernel|Ablation:',
5:r'LAB|Wx:|Wh:|b:|Wy:|c:|Speaker-held-out|Prepared MFCC|Spoken digit',
6:r'LAB|Memory |Recurrent multiplier|Global norm|Unclipped |Clipped |Sentiment ',
}
def render(i):
    folder=ROOT/f'lab_program{i}';path=folder/'output.txt'
    raw=path.read_text(errors='replace'); raw=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '',raw)
    lines=[s.rstrip() for s in raw.splitlines() if re.match(r'^(?:'+PREFIXES[i]+')',s)]
    path.write_text('\n'.join(lines)+'\n')
    try:
        font=ImageFont.truetype('DejaVuSansMono.ttf',21); title=ImageFont.truetype('DejaVuSansMono.ttf',24)
    except OSError:
        font=ImageFont.load_default(size=21);title=ImageFont.load_default(size=24)
    width=max(950,max(int(font.getlength(s))+70 for s in lines));height=125+32*len(lines)
    im=Image.new('RGB',(width,height),'#111827');d=ImageDraw.Draw(im)
    d.rectangle((0,0,width,53),fill='#263244'); d.text((26,13),f'LAB PROGRAM {i}  |  RECORDED OUTPUT',font=title,fill='#f5f7fb')
    d.text((26,66),f'$ python lab_program{i}/lab_program{i}.py',font=font,fill='#80c7f0')
    for j,line in enumerate(lines):d.text((26,104+j*32),line,font=font,fill='#e5e7eb')
    im.save(folder/'images'/'output.png')
if __name__=='__main__':
    import sys
    for i in map(int,sys.argv[1:] or range(1,7)):render(i)
