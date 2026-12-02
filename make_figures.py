from pathlib import Path
from dataclasses import asdict
import json
import math
import statistics
import sys
from io import BytesIO

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle as CirclePatch, Polygon

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from fermat_optics.api import make_config
from fermat_optics.geometry import Circle, Rectangle
from fermat_optics.lattice import MoserLatticeSpec, build_moser_mesh
from fermat_optics.weights import UniformOpticalWeight, RegionInterfaceOpticalWeight
from fermat_optics.parabola_geometry import ParabolicInterface
from fermat_optics.parabola_reference import parabola_fermat_values, parabola_direct_path_is_admissible
from fermat_optics.sphere_reference import sphere_stationarity
from generate_results import reduced
from boundary_diagnostics import circle_values

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

RED='#c12c42'; BLUE='#246da5'; TAN='#f7ead9'; AIR='#eaf2f8'; GREY='#596570'; ORANGE='#b16c20'
LABELS={'mirror':'Mirror','flat':'Flat interface','tilted':'Tilted interface','prism':'Prism',
        'circle':'Circle: one contact','sphere':'Circle: two contacts','parabola':'Parabola',
        'lens_convex':'Biconvex lens','lens_concave':'Biconcave lens'}
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.labelsize':9,
    'axes.titlesize':10,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
    'mathtext.fontset':'stix','axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.65,'savefig.dpi':200,'pdf.fonttype':42,'figure.facecolor':'white',
    'axes.titlepad':8})


def read(identifier):
    return json.loads((ROOT/'data'/f'{identifier}.json').read_text())


def save(fig,name):
    for extension in ('pdf','png'):
        buffer=BytesIO()
        fig.savefig(buffer,format=extension,bbox_inches='tight',dpi=180,pad_inches=.06)
        (ROOT/'figures'/f'{name}.{extension}').write_bytes(buffer.getvalue())
    plt.close(fig)


def reference_paths(record):
    m=record['metrics'];a,b=record['endpoints']
    if 'stationary_rays' in record:
        return [r.get('path',[a,r.get('entry',r.get('contact')),r.get('exit'),b])
                if 'contact' not in r else [a,r['contact'],b] for r in record['stationary_rays']]
    if m.get('stationary_contacts') is not None:
        return [[a,p,b] for p in m['stationary_contacts']]
    p=m.get('continuous_contact',m.get('analytic_contact'))
    return [[a,p,b]] if p is not None else []


def contact_points(record):
    m=record['metrics']
    if 'numerical_contact' in m:return [m['numerical_contact']]
    if 'entry' in m:return [m['entry']['contact'],m['exit']['contact']]
    if record['case']=='prism':return [c['point'] for c in m['transitions']]
    if m.get('contacts'):
        return [c['point'] if isinstance(c,dict) and 'point' in c else c for c in m['contacts']]
    return []


def square_limits(points,pad=.12):
    arr=np.asarray(points,dtype=float);lo=arr.min(axis=0);hi=arr.max(axis=0)
    half=max(hi-lo)*(0.5+pad);center=(lo+hi)/2
    return (center[0]-half,center[0]+half,center[1]-half,center[1]+half)


def normal_at(record,p):
    case=record['case'];c=record['config'];p=np.asarray(p)
    if case in ('mirror','flat'):return np.array([0.,1.])
    if case=='tilted':
        a=math.radians(c['interface_angle_deg']);return np.array([-math.sin(a),math.cos(a)])
    if case in ('circle','sphere'):
        center=np.array(c.get('center',c.get('circle_center')));v=p-center
    elif case=='parabola':v=np.array([-2*c['coefficient']*(p[0]-c['vertex'][0]),1.])
    elif case.startswith('lens'):
        sign=(1 if c['kind']=='biconvex' else -1)*(1 if p[1]<0 else -1)
        v=np.array([-2*sign*c['curvature']*p[0],1.])
    elif case=='prism':
        verts=np.array(c['vertices']);edges=list(zip(verts,np.roll(verts,-1,axis=0)))
        def distance(e):
            a,b=e;t=np.clip(np.dot(p-a,b-a)/np.dot(b-a,b-a),0,1);return np.linalg.norm(p-a-t*(b-a))
        a,b=min(edges,key=distance);v=np.array([-(b-a)[1],(b-a)[0]])
    else:return None
    return v/np.linalg.norm(v)


def geometry(ax,record,title=None,bounds=None,normal=True,labels=True,ray_labels=False):
    case=record['case'];c=record['config'];a,b=record['endpoints'];path=np.array(record['path'])
    extras=[]
    if case in ('circle','sphere'):
        center=c.get('center',c.get('circle_center'));radius=c.get('radius',c.get('circle_radius'))
        extras=[[center[0]-radius,center[1]-radius],[center[0]+radius,center[1]+radius]]
    elif case=='prism':extras=c['vertices']
    elif case.startswith('lens'):
        w=c['semi_aperture'];sign=1 if c['kind']=='biconvex' else -1
        y=-c['half_thickness']+sign*c['curvature']*w*w
        extras=[[-w,y],[w,y],[-w,-y],[w,-y],[0,c['half_thickness']],[0,-c['half_thickness']]]
    elif case=='parabola':extras=[[0,0]]
    bounds=bounds or square_limits([a,b,*record['path'],*extras])
    xmin,xmax,ymin,ymax=bounds;span=xmax-xmin
    ax.set_facecolor(AIR)
    xs=np.linspace(xmin,xmax,501)
    if case=='mirror':
        ax.axhspan(ymin,0,facecolor='#e4e6e7',hatch='////',edgecolor='#c9ced1',lw=0)
        ax.axhline(0,color=GREY,lw=1.2)
    elif case in ('flat','tilted'):
        angle=math.radians(c.get('interface_angle_deg',0));ox,oy=c.get('interface_point',(0,c.get('interface_y',0)))
        ys=oy+math.tan(angle)*(xs-ox)
        ax.fill_between(xs,ymin,ys,color=TAN,lw=0)
        ax.plot(xs,ys,color=GREY,lw=1.2)
    elif case in ('circle','sphere'):
        ax.add_patch(CirclePatch(center,radius,facecolor=TAN,edgecolor=GREY,lw=1.2))
    elif case=='prism':ax.add_patch(Polygon(c['vertices'],facecolor=TAN,edgecolor=GREY,lw=1.2))
    elif case=='parabola':
        ys=c['vertex'][1]+c['coefficient']*(xs-c['vertex'][0])**2
        ax.fill_between(xs,ymin,ys,color=TAN,lw=0);ax.plot(xs,ys,color=GREY,lw=1.2)
    elif case.startswith('lens'):
        xx=np.linspace(-c['semi_aperture'],c['semi_aperture'],501)
        sign=1 if c['kind']=='biconvex' else -1;lower=-c['half_thickness']+sign*c['curvature']*xx**2
        poly=np.column_stack([np.r_[xx,xx[::-1]],np.r_[lower,-lower[::-1]]])
        ax.add_patch(Polygon(poly,facecolor=TAN,edgecolor=GREY,lw=1.2))
    refs=reference_paths(record)
    for i,r in enumerate(refs):
        if any(t is None for t in r):continue
        pp=np.array(r)
        ax.plot(*pp.T,'--',color=BLUE,lw=2.1,alpha=1 if i==0 else .55,zorder=4)
        ax.plot(*pp[1:-1].T,'x',color=BLUE,ms=5,mew=1.1,zorder=7)
        if ray_labels:

            fraction=(.70,.43,.54)[i]
            anchor=(1-fraction)*pp[1]+fraction*pp[2]
            offset=((4,13),(-3,-15),(0,9))[i]
            ax.annotate(str(i+1),anchor,xytext=offset,textcoords='offset points',
                ha='center',va='center',color=BLUE,fontweight='bold',fontsize=9,
                bbox=dict(boxstyle='round,pad=.15',fc='white',ec='none',alpha=.9),
                arrowprops=dict(arrowstyle='-',color=BLUE,lw=.7),zorder=10)
    if path.size:ax.plot(*path.T,'o-',color=RED,lw=1.15,ms=2.0,zorder=5)
    contacts=contact_points(record)
    for i,p in enumerate(contacts):
        p=np.asarray(p,dtype=float)
        if normal:
            n=normal_at(record,p)
            if n is not None:ax.plot(*np.array([p-.07*span*n,p+.07*span*n]).T,':',color=GREY,lw=.9,zorder=3)
        ax.plot(*p,'o',color=RED,ms=4,zorder=8)
        if labels:ax.annotate('$P_h$' if i==0 else '$Q_h$',p,xytext=(5,6),textcoords='offset points',fontsize=8)
    for label,point,offset in [('A',a,(-9,7)),('B',b,(6,-5))]:
        ax.plot(*point,'o',color='#18242d',ms=4,zorder=8)
        ax.annotate(label,point,xytext=offset,textcoords='offset points',fontsize=10,annotation_clip=True)
    if case=='mirror':ax.text(.95,.93,'$n=1$',transform=ax.transAxes,ha='right',fontsize=8,color=GREY)
    elif case in ('flat','tilted'):
        ax.text(.97,.93,'$n_1=1$',transform=ax.transAxes,ha='right',fontsize=8,color=GREY)
        ax.text(.97,.05,'$n_2=1.5$',transform=ax.transAxes,ha='right',fontsize=8,color=GREY)
    elif case in ('circle','sphere'):
        label_y=center[1]+(.1 if case=='sphere' else -.65)*radius
        if xmin <= center[0] <= xmax and ymin <= label_y <= ymax:
            ax.text(center[0],label_y,'$n_i=1.5$',ha='center',fontsize=8,color=GREY,clip_on=True)
        else:
            ax.text(.05,.93,'$n_i=1.5$',transform=ax.transAxes,fontsize=8,color=GREY)
        ax.text(.03,.05,'$n_o=1$',transform=ax.transAxes,fontsize=8,color=GREY)
    elif case=='parabola':
        ax.text(.53,.94,'$n_1=1$',transform=ax.transAxes,fontsize=8,color=GREY)
        ax.text(.04,.05,'$n_2=1.5$',transform=ax.transAxes,fontsize=8,color=GREY)
    elif case=='prism':
        centroid=np.mean(c['vertices'],axis=0)
        ax.text(.03,.94,'$n_o=1$',transform=ax.transAxes,fontsize=8,color=GREY)
        ax.text(*centroid,'$n_i=1.5$',fontsize=8,color=GREY,ha='center')
    else:
        ax.text(.03,.94,'$n_o=1$',transform=ax.transAxes,fontsize=8,color=GREY)
        ax.text(.4,.49,'$n_i=1.5$',transform=ax.transAxes,fontsize=8,color=GREY,ha='center')
    ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax),aspect='equal',xlabel='$x$',ylabel='$y$',title=title or LABELS[case])
    ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.grid(color='#9ba9b4',alpha=.14,lw=.5)


def common_legend(fig,costs=False,y=.01):
    handles=[Line2D([],[],color=BLUE,ls='--',lw=1.8,label='Continuous reference'),
             Line2D([],[],color=RED,marker='o',lw=1.1,ms=3,label='Moser-Dijkstra')]
    if costs:handles += [Line2D([],[],color=RED,ls=(0,(4,2)),lw=1.1,label='Graph contact position'),
                        Line2D([],[],color=BLUE,ls=(0,(1,2)),lw=1.2,label='Stationary contact position')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,y),ncol=2 if costs else 2,
               frameon=False,fontsize=8,columnspacing=1.6)


def profile_ax(ax,x,y,samples,chosen,stationary,xlabel,title,limits,guides=True):
    ax.plot(x,y,'--',color=BLUE,lw=1.6,zorder=2)
    vals=np.array(samples);sel=(vals[:,0]>=limits[0])&(vals[:,0]<=limits[1])
    ax.plot(vals[sel,0],vals[sel,1],'o',color=RED,ms=2.9,zorder=3)
    if guides:
        ax.axvline(chosen[0],color=RED,ls=(0,(4,2)),lw=1.0,alpha=.9,zorder=1)
        for xx,yy in stationary:
            ax.axvline(xx,color=BLUE,ls=(0,(1,2)),lw=1.1,alpha=.9,zorder=1)
    else:
        ax.plot(*chosen,'*',color=RED,ms=9,mec='white',mew=.45,zorder=7)
        for xx,yy in stationary:ax.plot(xx,yy,'x',color=BLUE,ms=7,mew=1.4,zorder=6)
    yy=np.r_[np.array(y)[np.isfinite(y)],vals[sel,1],chosen[1]]
    span=np.ptp(yy)
    ax.set(xlim=limits,ylim=(yy.min()-.1*span,yy.max()+.1*span),xlabel=xlabel,ylabel='Optical length',title=title)
    ax.yaxis.set_major_locator(MaxNLocator(4));ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.ticklabel_format(axis='y',style='plain',useOffset=False);ax.grid(alpha=.16)


def make_mesh():
    with plt.rc_context():
        from mesh_figure import main as draw_mesh
        draw_mesh()


def make_planar():
    prof=read('planar_figure_profiles')['profiles']
    fig,axes=plt.subplots(2,3,figsize=(7.1,4.9),gridspec_kw={'height_ratios':[1.1,1]})
    fig.subplots_adjust(left=.08,right=.99,bottom=.19,top=.92,wspace=.4,hspace=.48)
    for k,name in enumerate(('mirror','flat','tilted')):
        r=read(f'figure_{name}_h1_q15');m=r['metrics'];geometry(axes[0,k],r,title=f'({chr(97+k)}) '+LABELS[name],labels=False)
        angle=math.radians(r['config'].get('interface_angle_deg',0));v=np.array([math.cos(angle),math.sin(angle)])
        origin=np.array(r['config'].get('interface_point',(0,0)))
        lo,hi=(-1.2,.8) if name=='mirror' else (.6,2.7)
        us=np.linspace(lo,hi,501);points=origin+us[:,None]*v;a,b=np.array(r['endpoints'])
        nb=1 if name=='mirror' else 1.5
        costs=np.linalg.norm(points-a,axis=1)+nb*np.linalg.norm(points-b,axis=1)
        samples=[(np.dot(np.array(s['point'])-origin,v),s['value']) for s in prof[name]['samples']]
        ph=prof[name]['chosen_contact'];pref=m.get('analytic_contact',m.get('continuous_contact'))
        refvalue=m.get('analytic_optical_path',m.get('continuous_optical_path'))
        profile_ax(axes[1,k],us,costs,samples,(np.dot(np.array(ph)-origin,v),prof[name]['graph_cost']),
            [(np.dot(np.array(pref)-origin,v),refvalue)],'$u$ along interface' if name=='tilted' else 'Contact coordinate $x$',
            'Contact cost',(lo,hi))
    common_legend(fig,True,.005);save(fig,'planar')


def circle_profile_data(r,limits):
    c=r['config'];a,b=np.array(r['endpoints']);center=np.array(c['circle_center']);rad=c['circle_radius']
    alpha=math.atan2(*(a-center)[::-1]);half=math.degrees(math.acos(rad/np.linalg.norm(a-center)))
    rel=lambda p:math.degrees((math.atan2(*(np.array(p)-center)[::-1])-alpha+math.pi)%(2*math.pi)-math.pi)
    xs=np.linspace(limits[0],limits[1],1001);angs=alpha+np.radians(xs)
    pp=center+rad*np.column_stack([np.cos(angs),np.sin(angs)])
    costs=c['index_outside']*np.linalg.norm(pp-a,axis=1)+c['index_inside']*np.linalg.norm(pp-b,axis=1)
    costs[np.abs(xs)>half+1e-10]=np.nan
    prof=read('contact_profiles')['profiles'][r['id']]
    samples=[(rel(s['point']),s['value']) for s in prof['samples']]
    m=r['metrics'];stationary=[]
    for p in m.get('stationary_contacts',[]):
        stationary.append((rel(p),c['index_outside']*math.dist(a,p)+c['index_inside']*math.dist(b,p)))
    chosen=(rel(prof['chosen_contact']),prof['graph_cost'])
    return xs,costs,samples,chosen,stationary,half


def make_curved():
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.7))
    fig.subplots_adjust(left=.085,right=.985,bottom=.15,top=.94,wspace=.36,hspace=.45)
    r=read('circle');geometry(axes[0,0],r,title='(a) Circular interface')
    lim=(-45,45);xs,ys,ss,chosen,refs,half=circle_profile_data(r,lim)
    profile_ax(axes[0,1],xs,ys,ss,chosen,refs,r'Contact angle $\phi_{\rm rel}$ (deg)','(b) Circular contact cost',lim)
    r=read('parabola');c=r['config'];a,b=r['endpoints'];geometry(axes[1,0],r,title='(c) Parabolic interface')
    interface=ParabolicInterface(c['coefficient'],tuple(c['vertex']));xs=np.linspace(-.3,2.2,601)
    ys=[parabola_fermat_values(x,a,b,interface,c['index_above'],c['index_below'])[0]
        if parabola_direct_path_is_admissible(a,b,interface,interface.point_at(x)) else np.nan for x in xs]
    ss=[(s['point'][0],s['value']) for s in r['surface_functional']]
    m=r['metrics'];refs=[(ref['contact'][0],ref['opl']) for ref in r['stationary_rays']]
    profile_ax(axes[1,1],xs,ys,ss,(m['numerical_contact'][0],m['numerical_optical_path']),refs,'Contact coordinate $x$',
        '(d) Parabolic contact cost',(-.3,2.2))
    common_legend(fig,True,.005);save(fig,'curved_regular')


def make_pairs():
    for name,ids,titles in [('prism',('prism','prism_lower_left'),('(a) Entry through face 0','(b) Entry through face 1')),
                            ('lens',('lens_convex','lens_concave'),('(a) Biconvex section','(b) Biconcave section'))]:
        fig,axes=plt.subplots(1,2,figsize=(7.1,3.8))
        fig.subplots_adjust(left=.075,right=.985,bottom=.18,top=.89,wspace=.3)
        for ax,identifier,title in zip(axes,ids,titles):geometry(ax,read(identifier),title=title)
        common_legend(fig,y=.01);save(fig,name)
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.8))
    fig.subplots_adjust(left=.075,right=.985,bottom=.18,top=.89,wspace=.3)
    r=read('sphere');geometry(axes[0],r,title='(a) Stationary rays 1-3 and graph path',ray_labels=True)
    detail=dict(r,stationary_rays=[]);geometry(axes[1],detail,title='(b) Tangential exit: detail',bounds=(-.75,1.65,-3.2,-.8),labels=False)
    q=r['metrics']['exit']['contact'];axes[1].annotate('$Q_h$',q,xytext=(8,-13),textcoords='offset points')
    common_legend(fig,y=.01);save(fig,'sphere_path')


def make_circle_limits():
    fig,axes=plt.subplots(2,2,figsize=(7.1,6.7))
    fig.subplots_adjust(left=.085,right=.985,bottom=.15,top=.94,wspace=.36,hspace=.53)
    r=read('circle_tangent');geometry(axes[0,0],r,title='(a) No stationary entry found')
    limits=(-75,-30);xs,ys,ss,chosen,refs,half=circle_profile_data(r,limits)
    ax=axes[0,1];profile_ax(ax,xs,ys,ss,chosen,refs,r'$\phi_{\rm rel}$ (deg)','(b) Same configuration: cost',limits,guides=False)
    ax.axvspan(limits[0],-half,color='#d3d8dc',alpha=.3,zorder=0)
    ax.axvline(-half,color=GREY,ls=':',lw=1)
    ax.text(.02,.96,'Outside direct\nvisibility',transform=ax.transAxes,va='top',fontsize=7,color=GREY)
    d=read('boundary_diagnostics')['one_contact'];a,b=np.array(d['source']),np.array(d['target'])
    ax=axes[1,0];ax.set_facecolor(AIR);ax.add_patch(CirclePatch((0,0),2,facecolor=TAN,edgecolor=GREY,lw=1.2))
    for i,ray in enumerate(d['stationary']):
        pp=np.array([a,ray['contact'],b]);ax.plot(*pp.T,'--',color=BLUE,alpha=1 if i==0 else .5,lw=1.7)
        ax.plot(*pp[1],'x',color=BLUE,ms=6)
    tangent=np.array(d['tangent']['contact']);pp=np.array([a,tangent,b])
    ax.plot(*pp.T,color=ORANGE,lw=1.1);ax.plot(*tangent,'D',color=ORANGE,ms=4)
    for txt,p in [('A',a),('B',b)]:
        ax.plot(*p,'o',color='#18242d',ms=4);ax.annotate(txt,p,xytext=(-8,7),textcoords='offset points',fontsize=10)
    ax.set(xlim=(-4.65,2.65),ylim=(-3.65,3.65),aspect='equal',xlabel='$x$',ylabel='$y$',title='(c) Two stationary entries exist')
    ax.grid(alpha=.16);ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4))
    ax=axes[1,1];rel=np.linspace(-60,-20,1001);vals=[circle_values(math.pi+math.radians(x),a,b)[0] for x in rel]
    ax.plot(rel,vals,color=BLUE,lw=1.7)
    for item in d['stationary']:
        xx,yy=item['relative_angle_deg'],item['optical_path'];ax.plot(xx,yy,'x',color=BLUE,ms=7,mew=1.4)
        ax.annotate('Local min.' if item['type']=='local minimum' else 'Local max.',(xx,yy),xytext=(0,-18 if item['type']=='local minimum' else 10),textcoords='offset points',ha='center',fontsize=8)
    ax.plot(-60,d['tangent']['optical_path'],'D',color=ORANGE,ms=5)
    ax.annotate('Tangent entry',(-60,d['tangent']['optical_path']),xytext=(7,-14),textcoords='offset points',fontsize=8,color=ORANGE)
    ax.set(xlim=(-62,-20),ylim=(7.307,7.352),xlabel=r'$\phi_{\rm rel}$ (deg)',ylabel='Optical length',title='(d) Same configuration: cost')
    ax.ticklabel_format(axis='y',style='plain',useOffset=False);ax.grid(alpha=.16)
    handles=[Line2D([],[],ls='--',color=BLUE,label='Continuous rays / cost'),
             Line2D([],[],ls='-',marker='o',color=RED,ms=3,label='Graph path / cost samples'),
             Line2D([],[],ls='',marker='*',color=RED,ms=8,label='Graph minimum'),
             Line2D([],[],color=ORANGE,marker='D',ms=4,label='Tangent path')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,fontsize=8,frameon=False,columnspacing=1.8)
    save(fig,'circle_limits')


def make_resolution():
    names=('mirror','flat','circle','parabola','lens_convex')
    fig,axes=plt.subplots(2,2,figsize=(7,4.45))
    fig.subplots_adjust(left=.10,right=.985,bottom=.115,top=.79,wspace=.40,hspace=.78)
    colors=plt.cm.tab10.colors
    for k,name in enumerate(names):
        qrows=[reduced(read(f'sweep_{name}_h1_q{q}')) for q in (1,3,7)]
        hrows=[reduced(read(f'sweep_{name}_h{h:g}_q7')) for h in (1.,.5,.25)]
        for ax,rows,xkey,ykey in [(axes[0,0],qrows,'q','error'),(axes[0,1],hrows,'h','error'),
                                  (axes[1,0],hrows,'h','contact'),(axes[1,1],hrows,'h','hausdorff')]:
            good=[r for r in rows if r[ykey] is not None]
            ax.plot([r[xkey] for r in good],[r[ykey] for r in good],'o-',lw=1.4,ms=3.7,color=colors[k],label=LABELS[name])
            ax.set_yscale('log');ax.grid(alpha=.2)
    axes[0,0].set(xlabel='$q$ at fixed $h=1$',ylabel='Relative OPL error',xticks=[1,3,7],title='Angular enrichment')
    for ax in (axes[0,1],axes[1,0],axes[1,1]):ax.set(xlabel='$h$ at fixed $q=7$',xticks=[.25,.5,1.])
    axes[0,1].set(ylabel='Relative OPL error',title='Spatial refinement')
    axes[1,0].set(ylabel='Contact displacement',title='Contact location')
    axes[1,1].set(ylabel='Sampled Hausdorff\ndistance',title='Whole path')
    for ax in axes.flat:
        ax.tick_params(axis='both',which='major',labelsize=10.5,pad=2)
        ax.xaxis.label.set_size(11.5);ax.yaxis.label.set_size(11.5)
        ax.set_title(ax.get_title(),fontsize=12,pad=7)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.54,1.005),
               ncol=3,fontsize=10.5,frameon=False,handlelength=1.5,
               columnspacing=1.25,handletextpad=.45,labelspacing=.45)
    save(fig,'resolution')


def sphere_surface():
    r=read('sphere');cfg=make_config('sphere'); c=np.array(cfg.center);rad=cfg.radius
    a,b=np.array(cfg.source),np.array(cfg.target)
    alpha=math.atan2(*(a-c)[::-1]);beta=math.atan2(*(b-c)[::-1])
    lim_a=math.acos(rad/np.linalg.norm(a-c));lim_b=math.acos(rad/np.linalg.norm(b-c))
    ph=np.linspace(-lim_a,lim_a,321);ps=np.linspace(-lim_b,lim_b,321)
    PH,PS=np.meshgrid(ph,ps,indexing='ij')
    P=c+rad*np.stack([np.cos(PH+alpha),np.sin(PH+alpha)],axis=-1)
    Q=c+rad*np.stack([np.cos(PS+beta),np.sin(PS+beta)],axis=-1)
    d1=np.linalg.norm(P-a,axis=-1); dg=np.linalg.norm(Q-P,axis=-1);d3=np.linalg.norm(b-Q,axis=-1)
    L=cfg.index_outside*(d1+d3)+cfg.index_inside*dg
    sp=(P-a)/d1[...,None];sg=(Q-P)/dg[...,None];sq=(b-Q)/d3[...,None]
    tp=np.stack([-np.sin(PH+alpha),np.cos(PH+alpha)],axis=-1)
    tq=np.stack([-np.sin(PS+beta),np.cos(PS+beta)],axis=-1)
    gp=np.sum((cfg.index_outside*sp-cfg.index_inside*sg)*tp,axis=-1)*rad
    gq=np.sum((cfg.index_inside*sg-cfg.index_outside*sq)*tq,axis=-1)*rad
    deg=lambda z:np.degrees(z)
    relative=lambda point,angle:((math.atan2(point[1]-c[1],point[0]-c[0])-angle+math.pi)%(2*math.pi)-math.pi)
    refs=read('sphere_reference_check')[0]['rays']
    xy=np.array([[deg(relative(ray['entry'],alpha)),deg(relative(ray['exit'],beta))] for ray in refs])
    entry=r['metrics']['entry']['contact'];exit_point=r['metrics']['exit']['contact']
    xg,yg=deg(relative(entry,alpha)),deg(relative(exit_point,beta))
    lg=cfg.index_outside*(math.dist(a,entry)+math.dist(exit_point,b))+cfg.index_inside*math.dist(entry,exit_point)
    fig=plt.figure(figsize=(7.0,3.95))
    ax=fig.add_axes([.095,.28,.405,.60])
    mesh=ax.pcolormesh(deg(PH),deg(PS),L,cmap='viridis',shading='auto',rasterized=True)
    ax.contour(deg(PH),deg(PS),L,levels=9,colors='white',linewidths=.35,alpha=.55)
    ax.contour(deg(PH),deg(PS),gp,levels=[0],colors='#e9ef72',linewidths=1.2)
    ax.contour(deg(PH),deg(PS),gq,levels=[0],colors='#f8a3c2',linewidths=1.2,linestyles='--')
    ax.scatter(*xy.T,c='white',edgecolors='black',marker='X',s=45,zorder=6)
    for i,(xx,yy) in enumerate(xy,1):
        offset=(5,-12) if i==3 else (5,5)
        ax.annotate(str(i),(xx,yy),xytext=offset,textcoords='offset points',color='white',fontweight='bold',fontsize=8.5)
    ax.scatter([xg],[yg],marker='*',color=RED,edgecolor='white',s=100,zorder=8,clip_on=False)
    # Keep the boundary marker visible without extending the admissible domain.
    xa, yb = deg(lim_a), deg(lim_b)
    ax.plot([-xa, xa, xa, -xa, -xa], [-yb, -yb, yb, yb, -yb],
            color=GREY, lw=.65, zorder=5)
    display_padding = 8
    ax.set_xlim(-xa-display_padding, xa+display_padding)
    ax.set_ylim(-yb-display_padding, yb+display_padding)
    ax.set(xlabel=r'$\phi_{\rm rel}$ (degrees)',ylabel=r'$\psi_{\rm rel}$ (degrees)',title='(a) Stationarity contours',xticks=[-40,0,40],yticks=[-40,0,40])
    ax.plot([],[],color='#b8aa0d',label=r'$\partial L/\partial\phi=0$')
    ax.plot([],[],'--',color='#d66d98',label=r'$\partial L/\partial\psi=0$')
    ax.plot([],[],'X',color=GREY,label='Stationary rays 1-3')
    ax.plot([],[],'*',color=RED,label='Graph contact pair')
    cax=fig.add_axes([.095,.135,.405,.025])
    cbar=fig.colorbar(mesh,cax=cax,orientation='horizontal',ticks=[8.5,9.5,10.5,11.5])
    cbar.set_label(r'$L(\phi,\psi)$',labelpad=1)
    ax3=fig.add_axes([.525,.215,.46,.70],projection='3d')
    ax3.plot_surface(deg(PH[::5,::5]),deg(PS[::5,::5]),L[::5,::5],cmap='viridis',alpha=.6,linewidth=0,antialiased=True,rasterized=True)
    for i,(xx,yy) in enumerate(xy):
        ax3.scatter(xx,yy,refs[i]['optical_path'],color='black',marker='x',s=32,depthshade=False)
        ax3.text(xx,yy,refs[i]['optical_path']+.13,str(i+1),fontsize=8.5,color='black')
    ax3.scatter(xg,yg,lg,color=RED,marker='s',s=26,depthshade=False)
    ax3.scatter(xg,yg,r['metrics']['numerical_optical_path'],color=RED,marker='*',s=65,depthshade=False)
    ax3.set(xlabel=r'$\phi_{\rm rel}$ (deg)',ylabel=r'$\psi_{\rm rel}$ (deg)',zlabel='$L$',title='(b) Full cost surface',xticks=[-40,0,40],yticks=[-40,0,40],zticks=[8.5,9.5,10.5,11.5])
    ax3.view_init(elev=27,azim=-132)
    ax3.tick_params(labelsize=8.5,pad=0)
    ax3.xaxis.labelpad=-2;ax3.yaxis.labelpad=-2;ax3.zaxis.labelpad=0
    fig.text(.765,.14,f'Straight branches: {lg:.6f}\nActual graph: {r["metrics"]["numerical_optical_path"]:.6f}',ha='center',va='center',fontsize=9,color=RED)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.52,-.025),ncol=4,fontsize=8.5,frameon=False,handlelength=1.5,columnspacing=1.2)
    save(fig,'sphere_surface')
    payload=dict(graph_pair_relative_degrees=[xg,yg],straight_opl_at_graph_contacts=lg,
        graph_opl=r['metrics']['numerical_optical_path'],
        normalized_derivatives_at_graph_contacts=sphere_stationarity(cfg.source,cfg.target,entry,exit_point,cfg.interface,cfg.index_outside,cfg.index_inside),
        visibility_half_angles_deg=[deg(lim_a),deg(lim_b)],surface_grid=[321,321])
    (ROOT/'data/sphere_surface_details.json').write_text(json.dumps(payload,indent=2)+'\n')


def num(x,digits=4):
    if x is None:return '--'
    if abs(x)>=.001 or x==0:return f'{x:.{digits}g}'
    base,exponent=f'{x:.{digits-1}e}'.split('e')
    return rf'${base}\times10^{{{int(exponent)}}}$'


def write_rows(name,rows):
    (ROOT/'tables'/f'{name}.tex').write_text('\n'.join(' & '.join(str(v) for v in row)+r' \\' for row in rows)+'\n')


def example_metric_tables():

    groups={
        'planar_metrics': [(f'figure_{name}_h1_q15',LABELS[name]) for name in ('mirror','flat','tilted')],
        'prism_metrics': [('prism','(a): $0\\to2$'),('prism_lower_left','(b): $1\\to2$')],
        'curved_metrics': [('circle','Circle'),('parabola','Parabola')],
        'lens_metrics': [('lens_convex','Biconvex'),('lens_concave','Biconcave')],
    }
    for table,items in groups.items():
        rows=[]
        for identifier,label in items:
            record=read(identifier);r=reduced(record)
            if record['case']=='mirror':
                local=num(r['reflection_local'])+r'$^\circ$'
                macro=num(r['reflection_macro'])+r'$^\circ$'
            else:
                local,macro=num(r['local']),num(r['macro'])
            rows.append([label,num(100*r['error']),num(r['contact']),num(r['hausdorff']),local,macro])
        write_rows(table,rows)
    rows=[]
    for h in (1.,.5,.25):
        r=reduced(read(f'sweep_circle_h{h:g}_q7'))
        rows.append([num(h),num(100*r['error']),num(r['contact']),num(r['local']),num(r['macro'])])
    write_rows('circle_metrics_resolution',rows)


def tables():
    manifest=read('manifest');rows=[]
    for name in manifest['baseline']:
        if name=='sphere':continue
        r=reduced(read(name));local=(num(r['reflection_local'])+r'$^\circ$') if name=='mirror' else num(r['local'])
        rows.append([LABELS[name],f"{r['opl']:.6f}",f"{r['ref']:.6f}",num(100*r['error']) if r['error'] is not None else '--',local])
    write_rows('baseline',rows)
    rows=[]
    for name in manifest['baseline']:
        r=read(name); m=r['metrics'];z=reduced(r)
        rows.append([LABELS[name],f"{z['nodes']:,}",f"{z['edges']:,}",m.get('surface_nodes','--'),m.get('rejected_interface_chords','--')])
    write_rows('graph_sizes',rows)
    rows=[]
    for name in ('mirror','flat','tilted','prism','circle','parabola','lens_convex','lens_concave'):
        for h in (1.,.5,.25):
            vals=[reduced(read(f'sweep_{name}_h{h:g}_q{q}')) for q in (1,3,7)]
            rows.append([LABELS[name] if h==1 else '',num(h)]+[num(100*x['error']) if x['error'] is not None else r'\textit{reject}' for x in vals])
    write_rows('resolution',rows)
    rows=[]
    for name in ('mirror','flat'):
        for q in (3,7):
            for h in (1.,.5):
                values=[reduced(read(i)) for i in manifest['ensemble'] if i.startswith(f'ensemble_{name}_h{h:g}_q{q}_')]
                local='reflection_local' if name=='mirror' else 'local'
                rows.append([LABELS[name],num(q),num(h),num(100*statistics.median(r['error'] for r in values)),
                    num(statistics.median(r['contact'] for r in values)),num(statistics.median(r[local] for r in values))])
    write_rows('ensemble',rows)
    rows=[]
    for i,ray in enumerate(read('sphere_reference_check')[0]['rays'],1):
        eig=ray['hessian_eigenvalues']; kind='minimum' if min(eig)>0 else 'maximum' if max(eig)<0 else 'saddle'
        rows.append([i,f"{ray['optical_path']:.9f}",num(eig[0]),num(eig[1]),kind,num(ray['stationarity_residual'],3)])
    write_rows('sphere_rays',rows)
    rows=[]
    for identifier in manifest['sphere_sweep']:
        r=read(identifier);z=reduced(r)
        rows.append([num(z['h']),z['q'],num(z['opl'],10),num(z['opl']-z['ref']),num(z['macro']),num(z['local'])])
    write_rows('sphere_resolution',rows)
    macros=[]
    for name in manifest['baseline']:
        d=reduced(read(name));tag=name.replace('_','')
        for suffix,key in [('OPL','opl'),('Ref','ref'),('Contact','contact'),('Local','local'),('Macro','macro')]:
            if d[key] is not None:
                macros.append(r'\newcommand{' + chr(92) + tag + suffix + '}{' + num(d[key],10 if key in ('opl','ref') else 4) + '}')
    (ROOT/'tables/values.tex').write_text('\n'.join(macros)+'\n')
    macros=[]
    for name in ('mirror','flat','tilted'):
        m=read(f'figure_{name}_h1_q15')['metrics']
        values={'OPL':f"{m['numerical_optical_path']:.9f}",
                'Error':f"{100*m['relative_optical_path_error']:.5f}",
                'X':f"{m['numerical_contact'][0]:g}"}
        if name=='mirror':values['Local']=f"{m['local_angle_residual_deg']:.3f}"
        for suffix,value in values.items():
            macros.append(r'\newcommand{' + chr(92) + name + 'Figure' + suffix + '}{' + value + '}')
    (ROOT/'tables/planar_figure_values.tex').write_text('\n'.join(macros)+'\n')


def boundary_values():
    d = read('boundary_diagnostics')
    one, two = d['one_contact'], d['two_contact']
    values = {'oneLocalMin': one['stationary'][0]['optical_path'],
              'oneLocalMax': one['stationary'][1]['optical_path'],
              'oneTangent': one['tangent']['optical_path'],
              'twoLocalMin': two['stationary'][0]['optical_path'],
              'twoSaddle': two['stationary'][1]['optical_path'],
              'twoGraph': two['graph']['metrics']['numerical_optical_path'],
              'twoTangent': two['tangent_pair']['optical_path']}
    (ROOT/'tables/boundary_values.tex').write_text(''.join(
        f'\\newcommand{{\\{key}}}{{{value:.9f}}}\n' for key,value in values.items()))


def main():
    make_mesh();make_planar();make_curved();make_pairs();make_circle_limits()
    make_resolution();sphere_surface();tables();example_metric_tables();boundary_values()
    print('Publication figures and tables generated from verified records.')

if __name__=='__main__':main()
