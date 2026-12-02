def plot_sphere_notebook(run, *, show_graph_candidates=False):

    import math
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    c = run.config
    center = np.asarray(c.center, dtype=float)
    a, b = np.asarray(c.source), np.asarray(c.target)
    entry = np.asarray(run.metrics['entry']['contact'])
    exit_point = np.asarray(run.metrics['exit']['contact'])
    red, blue = '#c52e43', '#267eb0'
    fig_path, ax = plt.subplots(figsize=(9, 7))
    ax.add_patch(Circle(center, c.radius, facecolor='#f5e5cd', edgecolor='#555'))
    for i, ray in enumerate(run.references, 1):
        path = np.asarray([a, ray.entry, ray.exit, b])
        ax.plot(*path.T, '--', color=blue, alpha=max(.4, 1-.2*(i-1)),
                lw=2, label=f'Stationary ray {i}: L={ray.optical_path:.6f}')
        midpoint = (np.asarray(ray.entry)+np.asarray(ray.exit))/2
        ax.annotate(str(i), midpoint, xytext=(5, 7), textcoords='offset points', color=blue)
    path = np.asarray(run.path_points)
    ax.plot(*path.T, 'o-', color=red, lw=1.9, ms=3, label='Actual Moser-Dijkstra path', zorder=5)
    for label, point in [('A', a), ('B', b), ('$P_h$', entry), ('$Q_h$', exit_point)]:
        ax.scatter(*point, color='black', s=26, zorder=7)
        ax.annotate(label, point, xytext=(6, 8), textcoords='offset points')
    for point in (entry, exit_point):
        normal = (point-center)/c.radius
        ax.plot(*np.array([point-.3*c.radius*normal, point+.3*c.radius*normal]).T,
                ':', color='#555', lw=1)
    d = c.domain
    ax.set(xlabel='x', ylabel='y', aspect='equal', xlim=(d.xmin,d.xmax),
           ylim=(d.ymin,d.ymax), title=f'Two circle contacts | h={c.cell_size:g}, q={c.interior_points_per_side}')
    ax.legend(fontsize=8, loc='best')
    ax.grid(alpha=.2)
    fig_path.tight_layout()

    alpha = math.atan2(a[1]-center[1], a[0]-center[0])
    beta = math.atan2(b[1]-center[1], b[0]-center[0])
    width_a = math.acos(c.radius/np.linalg.norm(a-center))
    width_b = math.acos(c.radius/np.linalg.norm(b-center))
    ph, ps = np.meshgrid(np.linspace(-width_a,width_a,321),
                         np.linspace(-width_b,width_b,321), indexing='ij')
    p = center+c.radius*np.stack([np.cos(ph+alpha), np.sin(ph+alpha)], axis=-1)
    q = center+c.radius*np.stack([np.cos(ps+beta), np.sin(ps+beta)], axis=-1)
    first, middle, last = p-a, q-p, b-q
    l1, li, l3 = [np.linalg.norm(v,axis=-1) for v in (first,middle,last)]
    valid = li > 1e-10*c.radius
    cost = np.where(valid, c.index_outside*(l1+l3)+c.index_inside*li, np.nan)
    s1 = first/l1[...,None]
    si = np.divide(middle, li[...,None], out=np.full_like(middle,np.nan), where=valid[...,None])
    s3 = last/l3[...,None]
    tp = np.stack([-np.sin(ph+alpha), np.cos(ph+alpha)],axis=-1)
    tq = np.stack([-np.sin(ps+beta), np.cos(ps+beta)],axis=-1)
    gp = c.radius*np.sum((c.index_outside*s1-c.index_inside*si)*tp,axis=-1)
    gq = c.radius*np.sum((c.index_inside*si-c.index_outside*s3)*tq,axis=-1)
    x, y = np.degrees(ph), np.degrees(ps)

    def relative(point, origin):
        angle = math.atan2(point[1]-center[1],point[0]-center[0])-origin
        return math.degrees(math.atan2(math.sin(angle),math.cos(angle)))

    xg, yg = relative(entry,alpha), relative(exit_point,beta)
    straight_cost = c.index_outside*(np.linalg.norm(entry-a)+np.linalg.norm(b-exit_point))+c.index_inside*np.linalg.norm(exit_point-entry)
    candidates = []
    for sample in run.solution.second_surface_functional:
        p0, q0 = [run.graph.points[node] for node in (sample.first_surface_node,sample.second_surface_node)]
        candidates.append((relative(p0,alpha),relative(q0,beta),sample.value))
    candidates = np.asarray(candidates)

    fig_map, ax = plt.subplots(figsize=(9.5,7))
    colored = ax.pcolormesh(x,y,cost,shading='auto',cmap='viridis',rasterized=True)
    fig_map.colorbar(colored,ax=ax,label='Straight-branch optical length L(phi, psi)')
    for gradient, color, style, label in [
        (gp,'#ffed6a','-',r'$\partial L/\partial\phi=0$'),
        (gq,'#f49ac6','--',r'$\partial L/\partial\psi=0$')]:
        if np.nanmin(gradient) < 0 < np.nanmax(gradient):
            ax.contour(x,y,gradient,levels=[0],colors=[color],linestyles=[style],linewidths=1.8)
            ax.plot([],[],color=color,ls=style,lw=1.8,label=label)
    if show_graph_candidates:
        ax.scatter(candidates[:,0],candidates[:,1],s=10,color=red,alpha=.65,
                   label='Best graph entry for each exit')
    for i, ray in enumerate(run.references,1):
        xr, yr = relative(ray.entry,alpha), relative(ray.exit,beta)
        ax.scatter(xr,yr,marker='X',s=85,color='white',edgecolor='black',zorder=6,
                   label='Stationary pairs' if i==1 else None)
        offset = (7,-14) if yr > .8*math.degrees(width_b) else (7,7)
        ax.annotate(str(i),(xr,yr),xytext=offset,textcoords='offset points',color='white')
    ax.scatter(xg,yg,marker='*',s=240,color=red,edgecolor='white',zorder=8,clip_on=False,
               label='Contacts chosen by Dijkstra')
    ax.set(xlabel='Entry coordinate relative to CA (degrees)',
           ylabel='Exit coordinate relative to CB (degrees)',
           title='Full two-variable cost: both derivatives must vanish')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,fontsize=8)
    fig_map.subplots_adjust(bottom=.26,top=.91,left=.1,right=.96)

    fig_surface = plt.figure(figsize=(10,7.5))
    ax3 = fig_surface.add_subplot(111,projection='3d')
    ax3.plot_surface(x[::5,::5],y[::5,::5],cost[::5,::5],cmap='viridis',alpha=.65,linewidth=0)
    if show_graph_candidates:
        ax3.scatter(candidates[:,0],candidates[:,1],candidates[:,2],s=7,color=red,
                    depthshade=False,label='Graph costs (best entry for each exit)')
    for i,ray in enumerate(run.references,1):
        ax3.scatter(relative(ray.entry,alpha),relative(ray.exit,beta),ray.optical_path,
                    marker='x',color='black',s=70,depthshade=False,
                    label='Stationary rays' if i==1 else None)
    ax3.scatter(xg,yg,straight_cost,marker='s',s=50,color='#6c1740',depthshade=False,
                label='Straight cost at chosen graph contacts')
    ax3.scatter(xg,yg,run.metrics['numerical_optical_path'],marker='*',s=160,color=red,
                depthshade=False,label='Actual Dijkstra cost')
    ax3.set(xlabel='Entry coordinate (degrees)',ylabel='Exit coordinate (degrees)',
            zlabel='L',title='Continuous cost surface and actual graph costs')
    ax3.view_init(elev=27,azim=-132)
    ax3.legend(loc='upper left',fontsize=8)
    ax3.zaxis.labelpad=2
    fig_surface.subplots_adjust(left=.12,right=.94,bottom=.16,top=.91)
    print(f'Прямые ветви при контактах графа: {straight_cost:.9f}')
    print(f'Настоящая стоимость ломаной графа: {run.metrics["numerical_optical_path"]:.9f}')
    print('Координаты на карте задают положения контактов, а не углы падения.')
    return [fig_path,fig_map,fig_surface]
