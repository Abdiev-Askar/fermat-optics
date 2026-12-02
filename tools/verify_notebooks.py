from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import base64
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import nbformat

ROOT=Path(__file__).resolve().parents[1]
FILES=ROOT/'jupyter_examples'
FIGURES=FILES/'plots'
FIGURES.mkdir(exist_ok=True)
CATALOG=json.loads((FILES/'catalog.json').read_text())


def verify(item):
    started=time.perf_counter()
    stem,case=item['stem'],item['case']
    path=FILES/f'{stem}.ipynb'
    notebook=nbformat.read(path,as_version=4)
    working=ROOT/'validation/kernels'/case
    working.mkdir(parents=True,exist_ok=True)
    result_path=working/'result.json'
    marker=nbformat.v4.new_code_cell(
        'import json as _check_json\nfrom pathlib import Path as _CheckPath\n'
        f'_CheckPath({str(result_path)!r}).write_text(_check_json.dumps(record))\n'
        f'assert math.isclose(metrics["numerical_optical_path"], {item["expected_opl"]!r}, rel_tol=1e-11, abs_tol=1e-11)\n'
        'assert result.config.cell_size == h\n'
        'assert result.config.interior_points_per_side == q\n'
        'assert all(value is not None for value in figures)\n')
    notebook.cells.append(marker)
    if case in ('mirror','sphere','circle'):
        run_cell=next(cell for cell in notebook.cells if 'run' in cell.metadata.get('tags',[]))
        change = 'h = 0.25\nq = 7\n' if case=='circle' else 'q = 3\n'
        notebook.cells.append(nbformat.v4.new_code_cell(change+run_cell.source))
        test_file={'mirror':'sweep_mirror_h1_q3.json', 'sphere':'sphere_limit_h0.5_q3.json',
                   'circle':'sweep_circle_h0.25_q7.json'}[case]
        expected=json.loads((ROOT/'data'/test_file).read_text())['metrics']['numerical_optical_path']
        notebook.cells.append(nbformat.v4.new_code_cell(
            f'assert math.isclose(metrics["numerical_optical_path"],{expected!r},rel_tol=1e-11)\n'
            + ('assert result.config.cell_size == 0.25\n' if case=='circle'
               else 'assert result.config.interior_points_per_side == 3\n')))


    from ipykernel.inprocess.manager import InProcessKernelManager
    from IPython.utils.capture import capture_output
    os.chdir(working)
    manager=InProcessKernelManager()
    manager.start_kernel()
    shell=manager.kernel.shell
    shell.enable_matplotlib('inline')
    try:
        for cell in notebook.cells:
            cell.execution_count=shell.execution_count
            with capture_output() as captured:
                executed=shell.run_cell(cell.source,store_history=True)
            if executed.error_before_exec or executed.error_in_exec:
                print(captured.stdout,captured.stderr,flush=True)
                raise executed.error_before_exec or executed.error_in_exec
            cell.outputs=[]
            for stream,value in [('stdout',captured.stdout),('stderr',captured.stderr)]:
                if value:cell.outputs.append(nbformat.v4.new_output('stream',name=stream,text=value))
            for output in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
    finally:
        manager.shutdown_kernel()
    notebook.cells=notebook.cells[:-(3 if case in ('mirror','sphere','circle') else 1)]
    errors=[output for cell in notebook.cells for output in cell.get('outputs',[]) if output.output_type=='error']
    assert not errors,errors
    pngs=[]
    for cell in notebook.cells:
        for output in cell.get('outputs',[]):
            if 'image/png' in output.get('data',{}):
                target=FIGURES/f'{stem}_{len(pngs)+1:02d}.png'
                target.write_bytes(base64.b64decode(output.data['image/png']))
                from PIL import Image
                with Image.open(target) as image:image.verify()
                pngs.append(target.name)
    expected_figures=3 if case=='sphere' else 2 if case in ('mirror','flat','tilted','circle') else 1
    assert len(pngs)==expected_figures,(stem,len(pngs),expected_figures)

    nbformat.validate(notebook)
    nbformat.write(notebook,path)
    from_source='\n\n'.join(cell.source for cell in notebook.cells)+'\n'
    assert from_source==(FILES/f'{stem}.py').read_text()
    record=json.loads(result_path.read_text())
    check=dict(case=case,notebook=path.name,opl=record['metrics']['numerical_optical_path'],
               matches_paper=True,figures=pngs,clean_kernel=True,kernel='ipykernel in-process',
               q_change_checked=case in ('mirror','sphere'),h_change_checked=case=='circle',
               seconds=round(time.perf_counter()-started,3))
    print(json.dumps(check,ensure_ascii=False),flush=True)
    return check


if __name__=='__main__':
    if len(sys.argv)>1:
        verify(next(item for item in CATALOG if item['case']==sys.argv[1]))
        raise SystemExit
    def run_child(item):
        run=subprocess.run([sys.executable,__file__,item['case']],capture_output=True,text=True,
            env={**os.environ,'PYDEVD_DISABLE_FILE_VALIDATION':'1'},timeout=180)
        if run.returncode:
            raise RuntimeError(item['case']+'\n'+run.stdout+'\n'+run.stderr)
        print(run.stdout.strip(),flush=True)
        return json.loads(run.stdout.strip().splitlines()[-1])
    checks=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(run_child,item):item for item in CATALOG}
        for job in as_completed(jobs):
            checks.append(job.result())
    checks.sort(key=lambda row:row['notebook'])
    (FILES/'validation.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
    print('ALL NINE NOTEBOOKS VERIFIED',flush=True)
