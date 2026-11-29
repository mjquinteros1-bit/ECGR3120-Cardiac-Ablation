"""CAIS | Optional ECGR 3120 educational visualization; no clinical use."""
import sys
from pathlib import Path
from functools import lru_cache
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.patches import Ellipse, Circle, Polygon, FancyArrowPatch, Rectangle, PathPatch
from matplotlib.path import Path as MPath
from emlab import conduction as cd, steering as st, thermal as th, magnetostatics as ms
from emlab.geometry import AblationSettings, Catheter, CoilPair, seating_depth

BG='#101b2a'; PANEL='#17283b'; WHITE='#e6eff9'; BLUE='#64c8ed'; GOLD='#ffc16c'; RED='#f17c86'; GREEN='#7ce2bc'
cat=Catheter()
base=ms.on_axis_pair_bz(0,CoilPair())
@lru_cache(maxsize=128)
def tissue(depth):
    s=AblationSettings(depth=depth,cells_per_tip_radius=12)
    o=cd.solve(s)
    q=cd.power_density(o['v'],o['sigma'],o['grid'],s)
    return o,q,s
@lru_cache(maxsize=128)
def costs(b):
    c=CoilPair(current=CoilPair().current*b/base)
    return c.current,th.coil_dissipation(c),th.force_between_coils(c,240),th.temperature_rise(c)

def main():
    fig=plt.figure(figsize=(14,8),facecolor=BG)
    try: fig.canvas.manager.set_window_title('CAIS | Cardiac Ablation Interactive Simulator')
    except AttributeError: pass
    fig.text(.035,.95,'CAIS  /  Cardiac Ablation Interactive Simulator',color=WHITE,fontsize=21,weight='bold')
    fig.text(.035,.915,'ECGR 3120  •  Educational model  |  Anatomy and field animation are schematic',color=BLUE,fontsize=10)
    a=fig.add_axes([.035,.27,.43,.61],facecolor=PANEL); z=fig.add_axes([.49,.27,.27,.61],facecolor=PANEL); info=fig.add_axes([.78,.27,.20,.61],facecolor=PANEL)
    sa=Slider(fig.add_axes([.13,.19,.57,.027]),'Field (mT)',0,200,valinit=80,valstep=1,color=BLUE)
    ca=Slider(fig.add_axes([.13,.135,.57,.027]),'Command (°)',0,75,valinit=60,valstep=1,color=GREEN)
    speed=Slider(fig.add_axes([.13,.08,.57,.027]),'Sweep speed',1,12,valinit=4,valstep=1,color=GOLD)
    for s in (sa,ca,speed): s.label.set_color(WHITE); s.valtext.set_color(WHITE)
    buttons=[]
    for i,b in enumerate((40,80,160)):
        w=Button(fig.add_axes([.74+i*.08,.18,.073,.043]),f'{b} mT',color=PANEL,hovercolor='#35526a'); w.label.set_color(WHITE); w.on_clicked(lambda e,b=b:sa.set_val(b)); buttons.append(w)
    play=Button(fig.add_axes([.74,.115,.11,.045]),'Play',color=PANEL,hovercolor='#35526a'); reset=Button(fig.add_axes([.86,.115,.11,.045]),'Reset',color=PANEL,hovercolor='#35526a')
    for w in (play,reset): w.label.set_color(WHITE)
    state={'playing':False,'phase':0,'direction':1,'field_lines':[]}
    def setup(ax,xlim,ylim,title):
        ax.clear(); ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title,color=WHITE,fontsize=12,pad=8)
    def redraw(_=None):
        b=float(sa.val)/1000; command=np.radians(ca.val); reached=st.equilibrium_tilt(command,b,cat); err=command-reached; depth=float(seating_depth(err)); o,q,s=tissue(depth); current,power,force,temp=costs(b)
        setup(a,(-3.8,3.8),(-4.6,4.5),'01  /  Remote magnetic navigation')
        a.add_patch(Ellipse((0,3.55),1.28,1.55,facecolor='#bac8d5',alpha=.24,edgecolor=WHITE))
        pts=[(-.46,2.88),(-.62,2.45),(-2,2.15),(-2.55,1.65),(-2.7,-1.3),(-2.15,-1.45),(-1.8,.4),(-1.45,-1.35),(-1.65,-3.55),(1.65,-3.55),(1.45,-1.35),(1.8,.4),(2.15,-1.45),(2.7,-1.3),(2.55,1.65),(2,2.15),(.62,2.45),(.46,2.88)]
        a.add_patch(Polygon(pts,closed=True,facecolor='#9fb4c5',alpha=.20,edgecolor=WHITE,lw=1.4))
        for x in (-3.0,3.0):
            for off in (-.15,0,.15): a.add_patch(Ellipse((x+off,.55),.65,4.2,fill=False,edgecolor=GOLD,lw=2,alpha=.8))
        state['field_lines']=[]
        for y in np.linspace(-.85,1.95,7):
            xx=np.linspace(-2.8,2.8,120); yy=y+.12*np.cos(xx*np.pi/2.8)
            line,=a.plot(xx,yy,color=BLUE,lw=1.4,alpha=.12+.65*b/.2,ls=(0,(5,5))); state['field_lines'].append(line)
            if b: a.annotate('',xy=(2.55,y+.1),xytext=(2.1,y+.1),arrowprops=dict(arrowstyle='->',color=BLUE,alpha=.6))
        # simplified lungs and heart
        for x in (-.85,.85): a.add_patch(Ellipse((x,1.0),1.25,2.2,facecolor='#8fbdcf',alpha=.18,edgecolor=BLUE))
        heart=MPath([(.05,1.08),(-.9,2.0),(-1.2,.6),(.45,-.62),(1.65,.45),(1.2,1.9),(.05,1.08)],[MPath.MOVETO]+[MPath.CURVE4]*6)
        a.add_patch(PathPatch(heart,facecolor='#a84358',edgecolor=RED,lw=2,alpha=.94))
        a.plot([.36,.3,.4],[1.05,1.8,2.3],color=RED,lw=11,solid_capstyle='round'); a.plot([-.35,-.45,-.4],[.9,1.65,2.1],color='#527fb1',lw=9,solid_capstyle='round')
        a.plot([-.55,-.45,-.35,-.22],[-3.55,-2,-.3,.35],color='#70a8d4',lw=12,alpha=.55,solid_capstyle='round')
        # femoral-access schematic, not an anatomical navigation solver
        path=MPath([(-.65,-3.55),(-.5,-2.6),(-.65,-1.0),(-.22,.35)],[MPath.MOVETO]+[MPath.CURVE4]*3)
        a.add_patch(PathPatch(path,fill=False,edgecolor=WHITE,lw=3))
        x0,y0=-.22,.35; x1=x0+.68*np.sin(reached); y1=y0+.68*np.cos(reached)
        a.plot([x0,x1],[y0,y1],color=GREEN,lw=4,solid_capstyle='round'); a.plot(x1,y1,'o',color=GOLD,ms=6)
        a.plot([x0,x0+.84*np.sin(command)],[y0,y0+.84*np.cos(command)],'--',color=GOLD,lw=1.5)
        a.text(0,-4.15,'Femoral access (schematic)  •  tip tilt from torque balance',ha='center',color=WHITE,fontsize=8)
        a.text(0,2.65,f'{sa.val:.0f} mT applied field',ha='center',color=BLUE,fontsize=10)
        # actual axisymmetric numerical power-density threshold, mirrored for display
        setup(z,(-10,10),(-10,7),'02  /  Electrode–tissue contact')
        z.add_patch(Rectangle((-10,-10),20,10,color='#73394e',alpha=.75)); z.add_patch(Rectangle((-10,0),20,7,color='#265773',alpha=.65))
        grid=o['grid']; r=grid['R']*1000; zz=grid['Z']*1000
        hot=(q>=s.lesion_threshold)&(grid['Z']<0)&(~cd.electrode_mask(grid,s))
        if np.any(hot):
            for sign in (-1,1): z.contourf(sign*r,zz,hot.astype(float),levels=[.5,1.5],colors=[GOLD],alpha=.78)
        center=s.electrode_centre_z*1000; radius=s.electrode_radius*1000
        z.add_patch(Circle((0,center),radius,facecolor='#becbd5',edgecolor=WHITE,lw=1.5,zorder=5))
        z.plot([0,-4*np.sin(err)],[center,center+4*np.cos(err)],color=GREEN,lw=4,zorder=6)
        z.axhline(0,color=WHITE,lw=.8,alpha=.6); z.text(-9.5,5.9,'BLOOD',color=WHITE,fontsize=9); z.text(-9.5,-9,'MYOCARDIUM',color=WHITE,fontsize=9); z.text(0,-7.7,'Gold: computed threshold region',ha='center',color=GOLD,fontsize=8)
        info.clear(); info.axis('off'); info.set_title('03  /  Live model data',color=WHITE,fontsize=12,pad=8)
        rows=[('Achieved tilt',f'{np.degrees(reached):.1f}°'),('Angular error',f'{np.degrees(err):.1f}°'),('Seating depth',f'{depth*1e3:.2f} mm'),('Impedance',f'{o["impedance"]:.2f} Ω'),('Tissue power share',f'{o["fraction_myocardium"]*100:.1f}%'),('Lesion proxy',f'{o["lesion_volume"]*1e9:.1f} mm³'),('Coil current',f'{current:.1f} A'),('Both coils / heat',f'{2*power/1000:.2f} kW'),('Mounting force',f'{force:.0f} N'),('Free-convection ΔT',f'{temp:.0f} K')]
        for i,(label,value) in enumerate(rows):
            y=.96-i*.09; info.text(.03,y,label,color='#a7bed0',fontsize=9,va='top'); info.text(.03,y-.035,value,color=GOLD if i==5 else WHITE,fontsize=12,weight='bold',va='top')
        fig.canvas.draw_idle()
    def toggle(_):
        state['playing']=not state['playing']; play.label.set_text('Pause' if state['playing'] else 'Play'); fig.canvas.draw_idle()
    def restart(_):
        state['playing']=False; state['direction']=1; play.label.set_text('Play'); sa.reset(); ca.reset(); speed.reset()
    def tick():
        state['phase']=(state['phase']+1)%10
        for line in state['field_lines']: line.set_linestyle((state['phase'],(5,5)))
        if state['playing']:
            v=ca.val+state['direction']*int(speed.val)
            if v>=75: v=75; state['direction']=-1
            elif v<=0: v=0; state['direction']=1
            ca.set_val(v)
        else: fig.canvas.draw_idle()
    sa.on_changed(redraw); ca.on_changed(redraw); play.on_clicked(toggle); reset.on_clicked(restart)
    timer=fig.canvas.new_timer(interval=250); timer.add_callback(tick); timer.start()
    fig.text(.035,.025,'Static conduction • 12 cells/tip radius • Lesion = power-density proxy, not thermal injury • Not a medical device',color='#a7bed0',fontsize=9)
    redraw()
    if '--preview' in sys.argv: fig.savefig('cais_preview.png',dpi=120,facecolor=BG); plt.close(fig)
    else: plt.show()

if __name__=='__main__': main()
