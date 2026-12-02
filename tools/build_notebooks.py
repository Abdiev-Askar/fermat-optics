from pathlib import Path
import ast
import hashlib
import importlib.util
import json
import pprint
import sys

import nbformat

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT
CODE = PROJECT/'code/fermat_optics'
OUT = ROOT/'jupyter_examples'
sys.path.insert(0,str(PROJECT/'code'))
from fermat_optics.api import CASES,make_config
from dataclasses import asdict

TITLES = {
    'mirror':'Плоское зеркало', 'flat':'Плоская граница: преломление',
    'tilted':'Наклонная граница', 'prism':'Призма: две произвольные внешние точки',
    'circle':'Круг: один вход', 'sphere':'Круг / сечение сферы: вход и выход',
    'parabola':'Параболическая граница', 'lens_convex':'Двояковыпуклая линза',
    'lens_concave':'Двояковогнутая линза',
}
PLOTS = {'mirror':'plotting','flat':'plotting','tilted':'plotting','circle':'plotting',
         'prism':'prism_tools','parabola':'parabola_tools',
         'lens_convex':'lens_tools','lens_concave':'lens_tools'}

SOURCES={}
IS_PACKAGE={}
for path in CODE.rglob('*.py'):
    relative=path.relative_to(CODE)
    name='.'.join(relative.with_suffix('').parts)
    package=relative.name=='__init__.py'
    if package:name=name.removesuffix('.__init__') if name!='__init__' else ''
    SOURCES[name]=path.read_text()
    IS_PACKAGE[name]=package



SOURCES['problems'] = ''


def dependencies(name):


    if name=='api':return set()
    absolute='_core'+('.'+name if name else '')
    package=absolute if IS_PACKAGE[name] else absolute.rpartition('.')[0]
    found=set()
    for node in ast.walk(ast.parse(SOURCES[name])):
        if isinstance(node,ast.ImportFrom) and node.level:
            target=importlib.util.resolve_name('.'*node.level+(node.module or ''),package)
            key=target.removeprefix('_core').removeprefix('.')
            if key in SOURCES:found.add(key)
            for alias in node.names:
                child=(key+'.' if key else '')+alias.name
                if child in SOURCES:found.add(child)
    return found


def closure(roots):
    found=set();pending=list(roots)
    while pending:
        name=pending.pop()
        if name in found:continue
        found.add(name)
        pending.extend(dependencies(name)-found)
        parent=name.rpartition('.')[0]
        if parent in SOURCES and parent not in found:pending.append(parent)
    return sorted(found)


def source_literal(source):
    literal="'''"+source.replace('\\','\\\\').replace("'''","\\'\\'\\'")+"'''"
    assert ast.literal_eval(literal)==source
    return literal


LOADER = '''
import importlib.abc as _import_abc
import importlib.util as _import_util
import importlib as _importlib
import linecache as _linecache
import sys as _sys

class _EmbeddedFermat(_import_abc.MetaPathFinder, _import_abc.Loader):
    def __init__(self, prefix, sources, packages):
        self.prefix, self.sources, self.packages = prefix, sources, packages

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.prefix:
            key = ''
        elif fullname.startswith(self.prefix + '.'):
            key = fullname[len(self.prefix)+1:]
        else:
            return None
        if key not in self.sources:
            return None
        return _import_util.spec_from_loader(fullname, self, is_package=key in self.packages)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        key = module.__name__[len(self.prefix):].lstrip('.')
        source = self.sources[key]
        filename = '<embedded/' + module.__name__.replace('.', '/') + '.py>'
        module.__file__ = filename
        _linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        exec(compile(source, filename, 'exec'), module.__dict__)

for _key in list(_sys.modules):
    if _key == _BUNDLE_NAME or _key.startswith(_BUNDLE_NAME + '.'):
        del _sys.modules[_key]
_sys.meta_path[:] = [finder for finder in _sys.meta_path
                    if getattr(finder, 'prefix', None) != _BUNDLE_NAME]
_finder = _EmbeddedFermat(_BUNDLE_NAME, _SOURCES, _PACKAGES)
_sys.meta_path.insert(0, _finder)
_api = _importlib.import_module(_BUNDLE_NAME + '.api')
_geometry = _importlib.import_module(_BUNDLE_NAME + '.geometry')
'''

RUN = '''import math
import matplotlib.pyplot as plt

_arguments = dict(parameters)
if 'domain' in _arguments:
    _arguments['domain'] = _geometry.Rectangle(*_arguments['domain'])
config = _api.make_config(CASE, h=h, q=q, **_arguments)
result = _api.run_case(CASE, config)
record = _api.case_record(CASE, result)
metrics = record['metrics']
path = result.path_points

print(f'{CASE}: h={h:g}, q={q}')
print('Статус:', metrics.get('comparison_status', 'analytic_benchmark'))
for label, keys in [
    ('OPL графа', ('numerical_optical_path',)),
    ('OPL эталона', ('continuous_optical_path','analytic_optical_path')),
    ('Относительная ошибка OPL', ('relative_optical_path_error',)),
    ('Ошибка контакта', ('maximum_contact_error','contact_error')),
    ('Локальный остаток Снеллиуса', ('local_snell_max','local_snell_residual_normalized')),
    ('Макроостаток Снеллиуса', ('macro_snell_max','macro_snell_residual_normalized')),
    ('Локальная ошибка отражения, град.', ('local_angle_residual_deg',)),
    ('Число узлов', ('staged_graph_nodes','graph_nodes')),
    ('Число рёбер', ('staged_graph_edges','graph_edges')),
]:
    for key in keys:
        if key in metrics:
            value = metrics[key]
            text = 'неприменимо / нет эталона' if value is None else f'{value:.10g}'
            print(f'{label}: {text}')
            break
if CASE == 'sphere':
    for side in ('entry','exit'):
        print(side, 'контакт:', metrics[side]['contact'],
              '| локальный остаток:', metrics[side]['local_snell_residual_normalized'])
    print('Стационарных лучей найдено:', metrics['stationary_ray_count'])
    print('Разность OPL графа и эталона:', metrics['graph_reference_opl_difference'])
'''

PLOT = '''if CASE == 'sphere':
    figures = plot_sphere_notebook(result, show_graph_candidates=SHOW_GRAPH_CANDIDATES)
else:
    figures = _api.plot_case(CASE, result)
plt.show()
'''

SAVE = '''if SAVE_RESULTS:
    _api.save_case(CASE, result, OUTPUT_FOLDER, figures)
    print('Результаты сохранены:', OUTPUT_FOLDER)
'''


def make_all():
    OUT.mkdir(exist_ok=True)
    (OUT/'START_HERE.txt').write_text((ROOT/'tools/START_HERE.txt').read_text())
    catalog=[]
    for index,(case,title) in enumerate(TITLES.items(),1):
        roots={'','api','geometry','problems','problems.'+CASES[case][0]}
        if case in PLOTS:roots.add(PLOTS[case])
        modules=closure(roots)
        cfg=asdict(make_config(case))
        h,q=cfg.pop('cell_size'),cfg.pop('interior_points_per_side')
        if 'domain' in cfg:cfg['domain']=tuple(cfg['domain'][key] for key in ('xmin','xmax','ymin','ymax'))
        stem=f'{index:02d}_{case}'
        params=(f'CASE = {case!r}\nh = {h!r}\nq = {q!r}\n\n'
                'parameters = '+pprint.pformat(cfg,sort_dicts=False,width=86)+'\n\n'
                'SAVE_RESULTS = False\n'+f'OUTPUT_FOLDER = "results_{case}"\n')
        if case=='sphere':
            params += 'SHOW_GRAPH_CANDIDATES = False\n'
        engine=f'_BUNDLE_NAME = "_fermat_jupyter_v0132_{case}"\n_SOURCES = {{\n'
        for name in modules:engine+=f'    {name!r}: '+source_literal(SOURCES[name])+',\n'
        engine+='}\n_PACKAGES = '+repr(tuple(name for name in modules if IS_PACKAGE[name]))+'\n'+LOADER
        cells=[nbformat.v4.new_code_cell(params,metadata={'tags':['parameters']}),nbformat.v4.new_code_cell(engine)]
        cells[1].metadata={'tags':['engine'],'jupyter':{'source_hidden':True},'collapsed':True}
        if case=='sphere':
            cells.append(nbformat.v4.new_code_cell((ROOT/'tools/sphere_view.py').read_text(),
                metadata={'tags':['plot_helpers'],'jupyter':{'source_hidden':True},'collapsed':True}))
        cells += [nbformat.v4.new_code_cell(source,metadata={'tags':[tag]})
                  for source,tag in ((RUN,'run'),(PLOT,'plot'),(SAVE,'save'))]
        nb=nbformat.v4.new_notebook(cells=cells,metadata={
            'kernelspec':{'display_name':'Python 3 (ipykernel)','language':'python','name':'python3'},
            'language_info':{'name':'python','version':'3.10'},
            'title':title,'authors':[{'name':'Askar Abdiev'},{'name':'Emir Anaraly Uulu'}],
            'fermat':{'case':case,'core_version':'0.13.2','standalone':True,
                      'packaging_only_change':'problems package initializer is lazy',
                      'source_sha256':{name:hashlib.sha256(SOURCES[name].encode()).hexdigest() for name in modules}}})
        nbformat.validate(nb)
        nbformat.write(nb,OUT/f'{stem}.ipynb')
        script='\n\n'.join(cell.source for cell in cells)+'\n'
        ast.parse(script)
        (OUT/f'{stem}.py').write_text(script)
        item=dict(case=case,title=title,stem=stem,modules=len(modules),python_lines=len(script.splitlines()),
                  expected_opl=json.loads((PROJECT/f'data/{case}.json').read_text())['metrics']['numerical_optical_path'])
        catalog.append(item)
        print(item)
    (OUT/'catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2))


if __name__=='__main__':make_all()
