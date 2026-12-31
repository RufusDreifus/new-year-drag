"""Generate the 4:5 LinkedIn clip and cover from synchronized GPU results."""
import argparse,subprocess
from pathlib import Path
from view import *
from analyze import analyze
FPS=24; N=384; RESET=60; T2=162; T3=263
BORDER=(41,61,83)
# Saturated colours distinguish the geometry from the vorticity volume.
ACC[2027]=(136,254,165)
GREEN=ACC[2027]

def header(im,left,right):
    label(im,(56,58),left,26,LIGHT,'m')
    label(im,(1024,58),right,26,LIGHT,'m','rm')
    line(im,(56,99),(1024,99),BORDER,2)
def legend(im):
    line(im,(56,1244),(1024,1244),BORDER,2)
    label(im,(56,1292),'Wake vorticity',31,WHITE)
    label(im,(440,1292),'Low',25,LIGHT,'m','rm')
    scale(im,460,1283,479,18)
    label(im,(1024,1292),'High',25,LIGHT,'m','rm')

def setup(i):
    # The two years always use exactly the same camera. All images come from the force averaging window.
    if i<60:
        f=smooth(i/59)
        return dict(deg=31+9*f,elev=7.6+2*f,ppm=261-6*f,xc=340-31*f,yc=305+7*f,w=1080,h=560)
    f=smooth((i-60)/100)
    return dict(deg=21+31*f,elev=6.5+4.5*f,ppm=269-16*f,xc=365-104*f,yc=307+15*f,w=1080,h=560)
def paint(im,pic,top):
    r=(0,top,W,top+pic.height)
    im.paste(ImageChops.add(im.crop(r),pic),(0,top))
def hero(top,bottom):
    im=background().copy()
    paint(im,top,213)
    paint(im,bottom,679)
    header(im,'NEW YEAR WIND TUNNEL','100 km/h   /   3D CFD')
    label(im,(53,171),'Will 2027 be ',73,WHITE)
    label(im,(53+font(73).getlength('Will 2027 be '),171),'less of a drag?',73,GREEN)
    for j,year in enumerate((2026,2027)):
        label(im,(1018,664+467*j),str(year),50,ACC[year],'b','rm')
    legend(im)
    return im

def area(f):
    im=background().copy()
    header(im,'FRONT VIEW','DIGIT HEIGHT   1 m')
    label(im,(53,191),'One digit changes.',87,WHITE,maxw=974)
    label(im,(56,286),'Each solid bar is 25 × 10 × 10 cm.',43,LIGHT,'r',maxw=962)
    for k,Y in enumerate((2026,2027)):
        y=505+342*k
        col=ACC[Y]
        display(im,Y,236,322,y,0,0,highlight=True,glow=.22,unlit=True)
        label(im,(1024,y-42),f'{len(bars(Y))} bars',62,col,'b','rm')
        label(im,(1024,y+41),f'{len(bars(Y))*.025:.3f} m²',46,WHITE,'m','rm')
    line(im,(56,678),(1024,678),BORDER,2)
    line(im,(56,1042),(1024,1042),BORDER,2)
    r=smooth((f-16)/20)
    if r:
        label(im,(53,1131+int(14*(1-r))),'13.6% less frontal area',72,rgb(GREEN,r,NAVY),maxw=965)
        label(im,(56,1235+int(14*(1-r))),'Will drag fall by the same amount?',47,rgb(WHITE,r,NAVY),'r',maxw=974)
    return im

def pointer(im,i,year,top,force):
    s=setup(i)
    p=s['ppm']; a=math.radians(s['deg']); b=math.radians(s['elev'])
    x=s['xc']+p*(.3*math.cos(a)-.1*math.sin(a))
    y=top+s['yc']+p*(.50*math.cos(b)+(.30*math.sin(a)+.10*math.cos(a))*math.sin(b))+5
    # Draw a leader that stays attached to the centre of the bottom stroke.
    level=top+495
    dc=ImageDraw.Draw(im)
    for width,color in ((8,(3,6,14)),(3,WHITE)):
        dc.line([(x,y),(x,level),(735,level)],fill=color,width=width)
    dc.polygon([(x-9,y+13),(x+9,y+13),(x,y-2)],WHITE)
    label(im,(1018,level-8),f'{force:.1f} N',57,ACC[year],'b','rm')

def motion(pic1,pic2,i,t,stats):
    im=background().copy()
    paint(im,pic1,210);paint(im,pic2,680)
    header(im,'MEAN DRAG ON ONE DIGIT',f't = {t:.3f} s')
    label(im,(53,171),'Look at the second 2.',77,WHITE,maxw=970)
    for yr,top in ((2026,210),(2027,680)):
        pointer(im,i,yr,top,stats['cases'][yr]['digits_N'][2])
    legend(im)
    return im

def results(summary,f):
    im=background().copy();header(im,'TOTAL MEAN DRAG   /   3D CFD','100 km/h')
    a=summary['cases'][2026]['mean_N'];b=summary['cases'][2027]['mean_N']
    reduction=summary['drag_reduction_pct']
    title=f'{abs(reduction):.1f}% '+('less' if reduction>0 else 'more')+' drag in 2027' if abs(reduction)>=.05 else 'Drag is nearly equal'
    r=smooth((f-22)/18)
    label(im,(51,195),'2026 vs 2027',76,WHITE)
    for k,(year,D) in enumerate(((2026,a),(2027,b))):
        y=353+245*k
        c=ACC[year]
        label(im,(54,y),str(year),80,c)
        label(im,(1024,y),f'{D:.0f} N',80,WHITE,'b','rm')
        length=round(966*D/max(a,b)*smooth((f+3)/22))
        draw=ImageDraw.Draw(im)
        draw.rectangle((56,y+71,1023,y+123),(24,38,57))
        if length:draw.rectangle((56,y+71,56+length,y+123),c)
    line(im,(56,817),(1024,817),BORDER,2)
    label(im,(53,945),title,103,rgb(GREEN,r,NAVY),maxw=970)
    label(im,(56,1063),'Frontal area fell by 13.6%.',49,rgb(WHITE,r,NAVY),'r',maxw=968)
    label(im,(56,1207),f"FluidX3D    /    {1000*summary['settings']['dx_m']:g} mm grid",32,LIGHT,'m',maxw=969)
    label(im,(56,1266),'One run per sign at this resolution',32,LIGHT,'m',maxw=969)
    return im

def poster(top,bottom,summary):
    im=background().copy()
    header(im,'3D WIND TUNNEL   /   100 km/h','12.5 mm GRID')
    label(im,(53,171),'Will 2027 be ',73,WHITE)
    label(im,(53+font(73).getlength('Will 2027 be '),171),'less of a drag?',73,GREEN)
    for k,(year,pic) in enumerate(((2026,top),(2027,bottom))):
        y=206+446*k
        pic=pic.resize((840,436),Image.Resampling.LANCZOS)
        rect=(0,y,840,y+436)
        im.paste(ImageChops.add(im.crop(rect),pic),(0,y))
        val=summary['cases'][year]['mean_N']
        label(im,(1020,y+142),str(year),59,ACC[year],'b','rm')
        label(im,(1020,y+225),f'{val:.0f} N',70,WHITE,'b','rm')
        label(im,(1020,y+305),'mean drag',30,LIGHT,'m','rm')
    line(im,(56,1101),(1024,1101),BORDER,2)
    d=summary['drag_reduction_pct']
    title=f'{abs(d):.1f}% '+('less' if d>=0 else 'more')+' drag in 2027' if abs(d)>=.05 else 'Drag is nearly equal'
    label(im,(52,1180),title,78,GREEN,maxw=975)
    label(im,(56,1284),'FluidX3D   /   Wake vorticity',29,LIGHT,'m')
    scale(im,751,1277,271,15)
    return im

def cached(root,year,i):
    with Image.open(root/str(year)/f'{i:03}.png') as im:return im.convert('RGB')

def encode(frames,out,fps=FPS):
    # The input pixels are full-range RGB, the output is limited-range BT.709.
    import shutil
    ff=shutil.which('ffmpeg')
    if not ff:
        import imageio_ffmpeg
        ff=imageio_ffmpeg.get_ffmpeg_exe()
    cmd=[ff,'-loglevel','error','-y','-f','rawvideo','-vcodec','rawvideo',
         '-s',f'{W}x{L}','-pix_fmt','rgb24','-r',str(fps),'-i','-','-an','-vf',
         'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p',
         '-vcodec','libx264','-preset','veryfast','-threads','3','-crf','16',
         '-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',str(out)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for pic in frames:
            if pic.size!=(W,L) or pic.mode!='RGB':raise ValueError('frame size')
            proc.stdin.write(pic.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('ffmpeg failed')

def sequence(cache,stats):
    settings=stats['settings']
    dt=settings['dt_s']
    assert settings['steps']==54000 and settings['stride']==75
    bare_area=area(0);full_area=area(50);full_results=results(stats,50)
    for n in range(N):
        if n<RESET:
            pic=hero(cached(cache,2026,n),cached(cache,2027,n))
        elif n<T2:
            f=n-RESET;pic=area(f) if 16<f<37 else (full_area if f>=37 else bare_area)
        elif n<T3:
            i=60+(n-T2)
            step=42000+75*i
            pic=motion(cached(cache,2026,i),cached(cache,2027,i),i,dt*step,stats)
        else:
            f=n-T3;pic=results(stats,f) if f<41 else full_results
        # A two-frame dip keeps scene cuts distinct without blending different data.
        if n in (RESET-1,T2-1,T3-1):pic=Image.blend(pic,background(),.38)
        elif n in (RESET,T2,T3 ):pic=Image.blend(pic,background(),.20)
        yield pic

def render(root,stats):
    # Compute once per field and cache inside the current batch only.
    out=root/'media'
    out.mkdir(exist_ok=True)
    for yr in (2026,2027):
        flow=Flow(root/str(yr))
        folder=out/str(yr)
        folder.mkdir(exist_ok=True)
        for i in range(161):
            f=folder/f'{i:03}.png'
            if not f.exists():
                tmp=folder/f'{i:03}.tmp.png'
                view(flow,i,**setup(i)).save(tmp,compress_level=1)
                tmp.replace(f)
            if i%40==0:print(f'  {yr} 3D frame {i+1}/161',flush=True)
    poster(cached(out,2026,92),cached(out,2027,92),stats).save(root/'GPU_comparison.png')
    tmp=root/'GPU_comparison.part.mp4'
    encode(sequence(out,stats),tmp)
    tmp.replace(root/'GPU_comparison.mp4')
