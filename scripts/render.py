"""Draw static charts. Reads only the verified summary, no GPU access."""
import csv, os, sys
from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
import json
D=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
def table(name):
    with (D/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
rows=table("map.csv");ctl=table("barrier.csv")
machine=json.loads((D/'verified.json').read_text(encoding='utf8'))['session']['session-a']
gpu=machine["device"]["gpu"].replace("NVIDIA GeForce ","")
rt=machine["device"]["runtime"]
data={(r["mode"],int(r["runs"]),int(r["queries"])):r for r in rows}
N=[1,2,3,4,6,8,12,16]
Q=[1,2,4,6,8,12,16,24,32,48,64,96]
G=[1,2,4,8]
modes=('eager','graph')
names=['Eager','CUDA Graph']
colors={1:'#14675e',2:'#3265ac',4:'#a44c13',8:'#804495'}
tints={1:'#d7ebe6',2:'#dce8f9',4:'#fae4d3',8:'#efdef3'}
ink='#142b35';fg='#3d5462';dim='#576d79';rule='#ccd9db';paper='#f3f6f5';teal='#046e60'
def findfont(bold):
    a=["/mnt/c/Windows/Fonts","C:/Windows/Fonts","/usr/share/fonts/opentype/noto","/usr/share/fonts/truetype/wqy"]
    opts=['msyhbd.ttc','NotoSansCJK-Bold.ttc','Dengb.ttf'] if bold else ['msyh.ttc','NotoSansCJK-Regular.ttc','Deng.ttf']
    env=os.getenv("KV_FONT_BOLD" if bold else "KV_FONT")
    paths=([Path(env)] if env else [])+[Path(p)/s for p in a for s in opts+['wqy-zenhei.ttc']]
    for p in paths:
        if p.is_file():return str(p)
    raise RuntimeError("Set KV_FONT and KV_FONT_BOLD to paths for CJK fonts.")
@lru_cache(maxsize=None)
def font(sz,b):
    path=findfont(b)
    return ImageFont.truetype(path,sz,index=2 if 'NotoSansCJK' in path else 0)
def T(x,y,s,sz=24,c=ink,b=False,anc="lm",mw=None):
    fo=font(sz,b)
    if mw:
        while sz>10 and draw.textlength(s,font=fo)>mw:
            sz-=1;fo=font(sz,b)
    draw.text((x,y),s,font=fo,fill=c,anchor=anc)
def rect(x,y,w,h,c,r=10):
    draw.rounded_rectangle((x,y,x+w,y+h),radius=r,fill=c)
def L(x1,y1,x2,y2,color=rule,w=2):
    draw.line((x1,y1,x2,y2),fill=color,width=w)
def begin(height,idx,title,sub):
    global im,draw
    im=Image.new("RGB",(2000,height),paper)
    draw=ImageDraw.Draw(im)
    rect(0,0,2000,10,teal,0)
    T(68,57,f"KV MOVEMENT LAB     /     {gpu}     /     ROUND 01",25,teal,True)
    T(1930,57,idx,24,dim,True,'rm')
    T(66,129,title,53,ink,True,mw=1860)
    T(69,201,sub,27,fg,mw=1860)
def phase():
    begin(1580,"01    /    03","KV 回载策略相图   ·   一次交给计算流几层？",
          "64 MiB 固定载荷    /    8 层 BF16 GQA    /    2048 个前缀 token    /    每格每策略 84 次计时    /    数字为最快组宽")
    for j,g in enumerate(G):
        x=72+[0,281,555,831][j]
        rect(x,248,42,42,colors[g],8);T(x+21,267,str(g),24,'white',True,'mm')
        T(x+55,269,{1:'逐层放行',2:'每 2 层',4:'每 4 层',8:'整块放行'}[g],25,ink,True)
    rect(1280,248,42,42,tints[1],8);T(1301,267,'1',22,colors[1],True,'mm')
    T(1339,269,'浅色为名义最快，尚未稳定胜出',24,dim,True)
    for j,m in enumerate(modes):
        x=62+j*955; y=330
        rect(x,y,922,1048,'#ffffff',22)
        total=sum(int(v['decisive']) for v in rows if v['mode']==m)
        T(x+34,y+50,names[j],37,ink,True)
        T(x+882,y+52,f'明确胜出   {total} / 96',24,teal,True,'rm')
        T(x+64,y+114,'查询行 Q',21,dim,True,'mm')
        T(x+499,y+114,'每个层组的源端连续段数 R  →',24,fg,False,'mm')
        x0=x+118;dx=97;dy=68;yt=y+191
        for i,r in enumerate(N):T(x0+45+i*dx,y+160,str(r),24,ink,True,'mm')
        for k,q in enumerate(reversed(Q)):
            a=yt+k*dy
            T(x+62,a+30,str(q),26,ink,True,'mm')
            for i,r in enumerate(N):
                b=x0+i*dx;v=data[m,r,q];g=int(v['best']); stable=int(v['decisive'])
                rect(b,a,90,61,colors[g] if stable else tints[g],9)
                T(b+45,a+29,str(g),30 if stable else 25,"#ffffff" if stable else colors[g],True,'mm')
                if not stable:draw.ellipse((b+75,a+9,b+80,a+14),fill=colors[g])
        T(x+118,y+1017,'较连续',20,dim)
        T(x+885,y+1017,'较碎片化',20,dim,False,'rm')
    T(67,1433,"深色判据",25,teal,True)
    T(218,1433,"两次独立进程的首选相同，次优耗时至少高 3%，且每个对手均在至少 10/12 轮中被击败。",24,fg,mw=1712)
    T(67,1490,"测量边界",25,teal,True)
    T(218,1490,"从首个 CUDA 事件提交前至传输与注意力均完成。含主机提交和最终同步，不含主机预排布、建图和模型其余部分。",24,fg,mw=1712)
    T(1930,1546,f"CUDA {rt//1000}.{rt%1000//10}  ·  原始负载独立测量，无曲面插值",20,dim,False,'rm')
    im.save(D/'phase.png')
def contrast():
    v=data['eager',16,32]
    title="数据先搬完，计算却更晚结束" if float(v['copy1_us'])>float(v['copy8_us']) and float(v['g1_us'])<float(v['g8_us']) else "只搬 KV 与回载并计算的耗时对比"
    begin(1220,"02    /    03",title,
          "16 段碎片    /    32 行查询    /    64 MiB    /    Eager    /    时长越短越好    /    各组独立测量，不能相加")
    sets=[('copy','只搬 KV','纯 H2D',lambda g:float(v[f'copy{g}_us'])),
          ('pipe','搬运并计算','H2D + 前缀注意力',lambda g:float(v[f'g{g}_us']))]
    scale=max(fn(g) for _,_,_,fn in sets for g in G)*1.06
    for k,(key,title,tag,metric) in enumerate(sets):
        x=62+955*k;y=268
        rect(x,y,922,590,'#fff',22)
        T(x+40,y+58,title,36,ink,True)
        T(x+879,y+60,tag,22,dim,False,'rm')
        win=min(G,key=metric)
        for j,g in enumerate(G):
            r=y+163+j*96
            T(x+34,r,'逐层' if g==1 else '整块' if g==8 else str(g)+' 层',25,ink,True)
            rect(x+135,r-24,578,48,'#edf2f2',9)
            rect(x+135,r-24,int(metric(g)/scale*578),48,colors[g],9)
            T(x+880,r,'%.3f ms'%(metric(g)/1000),25,ink,True,'rm')
        z=(1-metric(win)/max(map(metric,G)))*100
        T(x+39,y+532,f'中位耗时最低为 G={win}，比最慢方案少 {z:.1f}% 时间。',24,teal,True)
    row=next(z for z in ctl if z['mode']=='eager' and z['runs']=='16' and z['queries']=='32' and z['group']=='1')
    rect(62,897,1877,212,'#132f3e',22)
    T(105,950,'固定逐层物理布局    /    同样 128 次 H2D 提交',31,'#c5ebe0',True)
    label='耗时减少' if float(row['saved_pct'])>=0 else '耗时增加'
    T(105,1015,'逐层就绪即可算   %.3f ms      |      等全部到齐再算   %.3f ms      |      %s   %.1f%%'%(float(row['early_us'])/1000,float(row['delayed_us'])/1000,label,abs(float(row['saved_pct']))),32,'#ffffff',True,mw=1730)
    T(105,1071,f"单独对照的 8 轮中，逐层放行有 {row['wins']} 轮更快。改变的是放行时刻及事件安排，尚未逐核追踪。",22,'#cde0e5')
    T(68,1166,'主图为 12 轮中位数的中位数，黑底为另一组固定布局对照。每轮每方案 7 次，均为微基准，非完整服务 TTFT。',24,dim,mw=1870)
    im.save(D/'contrast.png')
def overlap():
    import math
    rlist=[s for s in ctl if s['group']=='1']
    maxima=[max((s for s in rlist if s['mode']==m and int(s['runs'])==r),key=lambda s:float(s['saved_pct']))['queries']
            for m in modes for r in (1,8,16)]
    same=set(maxima)=={'32'}
    low=min(0,10*math.floor(min(float(s['saved_pct']) for s in rlist)/10))
    high=max(40,10*math.ceil(max(float(s['saved_pct']) for s in rlist)/10))
    title="逐层提前放行，收益在中等计算量处达到峰值" if same else "逐层提前放行的收益随计算量如何变化？"
    begin(1200,"03    /    03",title,
          "同一物理布局、同样的搬运字节和提交次数    /    比较逐层就绪与全部就绪    /    纵轴为同步墙钟耗时降幅")
    series={1:'#116e61',8:'#4c63af',16:'#ba5919'}
    xx=[1,8,32,64,96]
    for j,r in enumerate(series):
        x=77+j*314;col=series[r]
        L(x,272,x+54,272,col,5)
        draw.ellipse((x+19,264,x+35,280),fill=col)
        T(x+72,271,f'每层 {r} 段',25,ink,True)
    T(1930,272,'5 个实测档位，横轴按类别排列',23,dim,False,'rm')
    for j,m in enumerate(modes):
        x=62+955*j;y=323
        rect(x,y,922,635,'#ffffff',24)
        T(x+35,y+54,names[j],34,ink,True)
        T(x+877,y+52,'固定 G = 1',23,dim,False,'rm')
        def xpos(i):return x+127+181*i
        def ypos(p):return y+510-368*(p-low)/(high-low)
        rect(xpos(2)-43,y+113,86,399,'#eaf4f1',2)
        for mark in range(low,high+1,10):
            T(x+85,ypos(mark),f'{mark}%',22,dim,False,'rm')
            L(x+105,ypos(mark),x+876,ypos(mark))
        for i,n in enumerate(xx):
            T(xpos(i),y+552,str(n),25,teal if n==32 else fg,True,'mm')
        T(x+470,y+600,'每层查询行数 Q',21,dim,False,'mm')
        z=[]
        for r,col in series.items():
            v=[float(next(z for z in ctl if z['mode']==m and int(z['runs'])==r and
                       int(z['queries'])==q and z['group']=='1')['saved_pct']) for q in xx]
            z.append(v[2])
            points=[(xpos(i),ypos(t)) for i,t in enumerate(v)]
            draw.line(points,fill=col,width=5)
            for a,b in points:draw.ellipse((a-8,b-8,a+8,b+8),fill=col,outline='white',width=2)
        T(xpos(2),y+107,f'{min(z):.1f}% – {max(z):.1f}%',25,teal,True,'mm')
    T(68,1017,'共同结果',26,teal,True)
    msg='6 条曲线都在采样点 Q=32 达到最大降幅。再增加查询行，节省的相对比例回落。' if same else '绿色竖栏为 Q=32 时的对照范围，离散峰值所在查询行分别为 '+'、'.join(maxima)+'。'
    T(225,1017,msg,25,ink,mw=1690)
    T(68,1075,'判读范围',26,teal,True)
    T(225,1075,'折线仅连接观测值。没有测量 Q=32 附近的连续极值，也不能由此确定硬件计算与复制的精确重叠时长。',24,fg,mw=1700)
    T(1928,1150,'独立放行时机对照    /    8 轮 × 每轮每方案 7 次    /    分母为全部到齐再算的耗时',21,dim,False,'rm')
    im.save(D/'overlap.png')
phase()
contrast()
overlap()
