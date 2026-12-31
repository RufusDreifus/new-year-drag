"""Orthographic sign and simulated wake in the same coordinate system."""
import os,math,json,ctypes as ct
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageChops,ImageFilter
from functools import lru_cache
from geometry import bars

BASE=Path(__file__).resolve().parent
W=1080; L=1350
NAVY=(5,10,20); WHITE=(243,247,252); LIGHT=(179,201,222); DIM=(127,154,183); TEAL=(54,243,210); AMBER=(255,161,73)
ACC={2026:AMBER,2027:TEAL}
SCALE=500.
def rgb(c,f=1,d=(0,0,0)):return tuple(min(255,max(0,int(round(x*f+y*(1-f))))) for x,y in zip(c,d))
def mix(a,b,x):return rgb(b,x,a)
def smooth(t):
    t=min(1,max(0,t))
    return t*t*(3-2*t)
def lerp(a,b,t):return a+(b-a)*t
@lru_cache(maxsize=160)
def font(size,f='b'):
    name={'b':'space-grotesk/SpaceGrotesk_700Bold.ttf','r':'space-grotesk/SpaceGrotesk_400Regular.ttf','c':'barlow-condensed/BarlowCondensed_700Bold.ttf','m':'dm-mono/DMMono_400Regular.ttf'}[f]
    return ImageFont.truetype(str(BASE/'fonts'/name),size)
def label(im,xy,s,size,col=WHITE,style='b',anchor='lm',maxw=None):
    ft=font(size,style)
    if maxw and ft.getlength(s)>maxw: ft=font(int(size*maxw/ft.getlength(s)),style)
    ImageDraw.Draw(im).text(xy,s,fill=col,font=ft,anchor=anchor)
def line(im,a,b,c,w=1):
    ImageDraw.Draw(im).line((a,b),c,w)
@lru_cache(None)
def background(w=W,h=L):
    y,x=np.ogrid[0:h,0:w]
    grad=np.exp(-((x-.54*w)**2/(.61*w)**2+(y-.48*h)**2/(.61*h)**2))
    arr=np.uint8(np.array([3,6,14])+grad[...,None]*np.array([5,12,22]))
    return Image.fromarray(arr)

def make_lut():
    # Physical vorticity magnitude (1/s). Weak rotation is transparent.
    stop=np.array([[0,15,12,58,0],[58,23,17,58,0],[83,44,30,117,.013],[120,70,42,210,.035],
                   [165,61,72,248,.062],[220,33,134,255,.115],[275,20,214,254,.18],
                   [330,98,248,255,.26],[410,240,247,255,.36],[500,255,140,230,.46]])
    return np.array([np.interp(np.linspace(0,SCALE,1024),stop[:,0],stop[:,i]) for i in range(1,5)],np.float32).T.copy()
LUT=make_lut()
P=ct.c_void_p; I=ct.c_int; F=ct.c_float
@lru_cache(None)
def engine():
    lib=ct.CDLL(str(BASE/'wake.so'))
    lib.curlmag.argtypes=[P,P,I,I,I,F,F];lib.curlmag.restype=None
    lib.trace.argtypes=[P,I,I,I,F,F,I,I,F,F,F,F,F,P,F,P];lib.trace.restype=None
    return lib
class Flow:
    def __init__(self,folder):
        folder=Path(folder)
        self.m=json.loads((folder/'meta.json').read_text())
        self.yr=self.m['year']
        # GPU solver resolution is 80 cells/m. Only the displayed field is coarsened.
        self.nx,self.ny,self.nz=126,140,80
        self.x0=(self.m['x0']-4)//2
        self.H=40
        self.fields=np.memmap(folder/'vorticity.u8',dtype='u1',mode='r',shape=(161,self.nz,self.ny,self.nx))
    def vort(self,i):
        return self.fields[i].astype(np.float32)*np.float32(500./255.)
    def render(self,i,w,h,ppm,xc,yc,a,b,res=.66):
        s=self.vort(i)
        img=np.empty((round(h*res),round(w*res),3),np.uint8)
        engine().trace(s.ctypes.data,self.nx,self.ny,self.nz,self.H,self.x0,img.shape[1],img.shape[0],ppm*res,
                       xc*res,yc*res,a,b,LUT.ctypes.data,SCALE,img.ctypes.data)
        return Image.fromarray(img).resize((w,h),Image.Resampling.BICUBIC)

def display(im,year,ppm,xc,yc,a,b,col=None,unlit=False,highlight=False,glow=.55):
    # Vector faces of the same 22 or 19 cuboids used in the solver. x=0 at the rear.
    sa,ca,sb,cb=math.sin(a),math.cos(a),math.sin(b),math.cos(b)
    def proj(x,y,z):
        return xc+ppm*(y*ca-x*sa),yc-ppm*(z*cb-(y*sa+x*ca)*sb)
    faces=[]
    drawn=bars(year)
    if unlit:
        from geometry import RECT
        unlitbars=[(i,s,12*i+y,z,w,h) for i in range(4) for s,(y,z,w,h) in RECT.items()]
        for i,s,y,z,w,h in unlitbars:
            if (i,s,y,z,w,h) not in drawn:
                p0=proj(.1,y*.05-1.125,z*.05-.5)
                p1=proj(.1,(y+w)*.05-1.125,(z+h)*.05-.5)
                ImageDraw.Draw(im).rectangle([p0[0],p1[1],p1[0],p0[1]],fill=(19,32,49))
    for i,seg,Y,Z,B,D in drawn:
        c=col or ACC.get(year,WHITE)
        if highlight and i<3:c=(149,172,198)
        y=Y*.05-1.125;z=Z*.05-.5;w=B*.05;h=D*.05
        lum=1 if not highlight or i==3 else .66
        corners=[proj(x,Y_,Z_) for x in (0,.1) for Z_ in (z,z+h) for Y_ in (y,y+w)]
        dep=(y+w*.5)*sa*cb+(z+h*.5)*sb
        faces.append((dep,corners,c,lum))
    m=32
    allp=np.array([p for f in faces for p in f[1]])
    xlo,ylo=np.floor(allp.min(0)).astype(int)-m
    xhi,yhi=np.ceil(allp.max(0)).astype(int)+m
    ww,hh=xhi-xlo,yhi-ylo
    ss=3
    film=Image.new('RGBA',(ww*ss,hh*ss)); d=ImageDraw.Draw(film)
    for dep,pts,c,lum in sorted(faces,key=lambda item:item[0]):
        pts=[(round(ss*(x-xlo)),round(ss*(y-ylo))) for x,y in pts]
        def facet(order,fill,edge,width):
            p=[pts[j] for j in order]
            d.polygon(p,fill=fill)
            d.line(p+p[:1],fill=edge,width=max(1,round(width*ss)),joint='curve')
        if a>.001:facet([1,3,7,5],rgb(c,.16),rgb(c,.33),.85)
        if b>.001:facet([2,3,7,6],rgb(c,.40),rgb(c,.74),.85)
        facet([4,5,7,6],rgb(mix(c,WHITE,.14),lum),rgb(mix(c,WHITE,.7),lum),1.25)
    film=film.resize((ww,hh),Image.Resampling.LANCZOS)
    if glow:
        blur=film.convert('RGB').filter(ImageFilter.GaussianBlur(min(14,.05*ppm)))
        halo=blur.point(lambda t:int(t*glow))
        part=ImageChops.add(im.crop((xlo,ylo,xhi,yhi)),halo)
        im.paste(part,(xlo,ylo))
    shadow=film.getchannel("A").filter(ImageFilter.GaussianBlur(7)).point(lambda u:min(248,u*2.7))
    im.paste((1,5,12),(xlo,ylo,xhi,yhi),shadow)
    im.paste(film,(xlo,ylo),film)
    return im

def view(flow,i,w=W,h=480,deg=32,elev=9.5,ppm=263,xc=337,yc=281,res=.50):
    a=math.radians(deg); b=math.radians(elev)
    scene=Image.new('RGB',(w,h),(0,0,0))
    plume=flow.render(i,w,h,ppm,xc,yc,a,b,res)
    scene=ImageChops.add(scene,plume)
    return display(scene,flow.yr,ppm,xc,yc,a,b,glow=.55)

def scale(im,x,y,w,h):
    ramp=LUT[np.linspace(115,1023,w).astype(int),:3].astype('uint8')
    im.paste(Image.fromarray(np.repeat(ramp[None,...],h,axis=0)),(x,y))
