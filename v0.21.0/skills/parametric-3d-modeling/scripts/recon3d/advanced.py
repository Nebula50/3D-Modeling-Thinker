"""Optional local AI evidence, calibrated depth, conservative mesh assembly and CAD checks."""
from pathlib import Path
import argparse
import json
import importlib.util
import itertools
import numpy as np
from . import util, segment, backends
from .mesh import Mesh, load_mesh, save_mesh, write_3mf
from .printing import close_small_holes


def doctor():
    return {name: importlib.util.find_spec(name) is not None for name in
            ('torch', 'sam2', 'transformers', 'PIL', 'cadquery', 'trimesh')}


def sam2_predict(image, prompts, checkpoint, config, device='cpu'):
    """Use explicit local weights; score is a predicted IoU, not measured accuracy."""
    if not Path(checkpoint).is_file():
        raise ValueError('SAM2 requires a local trusted checkpoint file')
    try:
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as exc:
        raise ValueError('Install official SAM2 and PyTorch on the local workstation') from exc
    predictor = SAM2ImagePredictor(build_sam2(config, str(checkpoint), device=device))
    with torch.inference_mode():
        return prompt_masks(predictor, image, prompts)


def prompt_masks(predictor, image, prompts):
    rgb = segment.rgb8(image)
    h, w = rgb.shape[:2]
    if not prompts:
        raise ValueError('Supply one or more named part prompts')
    predictor.set_image(rgb)
    candidates = []
    names = set()
    for i, p in enumerate(prompts, 1):
        name = str(p['name'])
        if not name or name in names:
            raise ValueError('Part names must be nonempty and unique')
        names.add(name)
        opts = {}
        if 'box' in p:
            box = np.asarray(p['box'], float)
            if box.shape != (4,) or not np.isfinite(box).all() or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
                raise ValueError('Invalid XYXY box in image pixels')
            opts['box'] = box
        if 'points' in p:
            pts = np.asarray(p['points'], float)
            labs = np.asarray(p['point_labels'])
            if pts.ndim != 2 or pts.shape[1] != 2 or not len(pts) or not np.isfinite(pts).all() or labs.shape != (len(pts),) or not np.isin(labs, [0,1]).all() or np.any(pts < 0) or np.any(pts >= [w,h]):
                raise ValueError('Invalid point prompts or point labels')
            opts.update(point_coords=pts, point_labels=labs.astype(int))
        if not opts:
            raise ValueError('Each part needs a box or points')
        masks, scores, _ = predictor.predict(**opts, multimask_output=True)
        masks, scores = np.asarray(masks), np.asarray(scores).reshape(-1)
        if masks.ndim != 3 or masks.shape[1:] != (h,w) or len(masks) != len(scores) or not len(scores) or not np.isfinite(scores).all():
            raise ValueError('Unexpected SAM2 mask shape or scores')
        k = int(scores.argmax()); mask = masks[k].astype(bool)
        if not mask.any():
            raise ValueError('Empty predicted part: '+name)
        candidates.append((i,name,mask,float(scores[k])))
    labels = np.zeros((h,w),np.int32)
    scoremap = np.full((h,w),-np.inf)
    count = np.zeros((h,w),np.int32)
    for i,name,mask,score in candidates:
        count += mask
        win = mask & (score > scoremap)
        labels[win] = i; scoremap[win] = score
    report = [{'id':i,'name':name,'predicted_iou':score,'pixels':int((labels==i).sum()),'overlap_pixels':int((mask & (count>1)).sum())} for i,name,mask,score in candidates]
    if any(not p['pixels'] for p in report):
        raise ValueError('A part is entirely overlapped; revise prompts')
    return labels, report, count > 1


def depth_anything(image, model_dir, device='cpu'):
    if not Path(model_dir).is_dir():
        raise ValueError('Supply a local Depth Anything V2 Hugging Face model directory')
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        from PIL import Image
    except ImportError as exc:
        raise ValueError('Install PyTorch, transformers and Pillow') from exc
    rgb = segment.rgb8(image)
    processor = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    model = AutoModelForDepthEstimation.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False).to(device).eval()
    if getattr(model.config,'model_type',None) != 'depth_anything':
        raise ValueError('Expected a Depth Anything model')
    with torch.inference_mode():
        inputs = processor(images=Image.fromarray(rgb), return_tensors='pt')
        outputs = model(**{k:v.to(device) for k,v in inputs.items()})
        depth = torch.nn.functional.interpolate(outputs.predicted_depth.unsqueeze(1), size=rgb.shape[:2], mode='bicubic', align_corners=False)[0,0].float().cpu().numpy()
    if not np.isfinite(depth).all():
        raise ValueError('Nonfinite inferred depth')
    return depth


def calibrate_depth(raw, anchors, inverse=True):
    """Fit affine relative disparity/depth against >=3 explicit camera-Z mm anchors."""
    raw = np.asarray(raw,float)
    if raw.ndim != 2 or not raw.size or len(anchors)<3:
        raise ValueError('Require a 2D map and at least three measured anchors')
    points = []; z = []; seen=set()
    for p in anchors:
        x,y = p['x'],p['y']; value=float(p['z_mm'])
        if int(x)!=x or int(y)!=y or not (0<=x<raw.shape[1] and 0<=y<raw.shape[0]) or not np.isfinite(value) or value<=0 or (x,y) in seen:
            raise ValueError('Invalid or duplicated depth anchor')
        seen.add((x,y)); points.append(raw[int(y),int(x)]); z.append(value)
    x=np.asarray(points); z=np.asarray(z)
    if not np.isfinite(x).all() or np.ptp(x) <= 1e-8:
        raise ValueError('Anchor values must be finite and span relative depth')
    if np.ptp(z)<=1e-8:
        raise ValueError('Anchors must span measured depth')
    a,b=np.linalg.lstsq(np.column_stack([x,np.ones(len(x))]),1/z if inverse else z,rcond=None)[0]
    if not np.isfinite([a,b]).all() or abs(a)<1e-14:
        raise ValueError('Degenerate calibration')
    values=a*raw+b
    valid=np.isfinite(values)&(values>0)
    depth=np.full(raw.shape,np.nan)
    depth[valid]=1/values[valid] if inverse else values[valid]
    pred=a*x+b
    if np.any(pred<=0): raise ValueError('Fit predicts nonpositive anchor depth')
    err=(1/pred if inverse else pred)-z
    return depth, {'scale':float(a),'offset':float(b),'inverse':bool(inverse),'anchor_rmse_mm':float(np.sqrt(np.mean(err**2))),'anchor_max_error_mm':float(np.max(np.abs(err))),'valid_fraction':float(valid.mean()),'measured':False,'warning':'Calibrated estimate; anchor fit is not independent validation or whole-object accuracy.'}


def rigid_fit(source, target):
    """Kabsch alignment using >=3 corresponding non-collinear 3D landmarks in mm."""
    a,b=np.asarray(source,float),np.asarray(target,float)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=3 or len(a)<3 or not np.isfinite([a,b]).all(): raise ValueError('Need matching finite Nx3 landmarks')
    ac,bc=a-a.mean(0),b-b.mean(0)
    if min(np.linalg.matrix_rank(ac),np.linalg.matrix_rank(bc))<2: raise ValueError('Landmarks must be noncollinear')
    u,s,vt=np.linalg.svd(ac.T@bc)
    r=vt.T@u.T
    if np.linalg.det(r)<0:
        vt[-1]*=-1; r=vt.T@u.T
    t=b.mean(0)-r@a.mean(0)
    m=np.eye(4); m[:3,:3]=r; m[:3,3]=t
    e=np.linalg.norm(a@r.T+t-b,axis=1)
    return m, float(np.sqrt(np.mean(e**2)))


def assemble(parts):
    """Place parts using validated rigid transforms; keep separate solids, no implicit union."""
    vs=[]; fs=[]; ps=[]; prov=[]; rgb=[]; names={}; bounds=[]; reports=[]; shift=0
    for i,p in enumerate(parts):
        mesh=p['mesh']; name=str(p.get('name',i)); m=np.asarray(p.get('transform',np.eye(4)),float)
        if mesh.units!='mm' or not mesh.n_faces or not mesh.n_vertices: raise ValueError('Parts need nonempty millimetre geometry')
        if m.shape!=(4,4) or not np.isfinite(m).all() or not np.allclose(m[3],[0,0,0,1]) or not np.allclose(m[:3,:3].T@m[:3,:3],np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(m[:3,:3]),1): raise ValueError('Expected a proper rigid 4x4 transform')
        v=mesh.v@m[:3,:3].T+m[:3,3]; vs.append(v); fs.append(mesh.f+shift); shift+=len(v)
        ps.append(np.full(mesh.n_faces,i,np.int32)); prov.append(mesh.face_prov); rgb.append(mesh.face_rgb if mesh.face_rgb is not None else np.tile([166,175,190],(mesh.n_faces,1)))
        names[i]=name; bounds.append((v.min(0),v.max(0))); reports.append({'id':i,'name':name,'quality':mesh.quality()})
    if not vs: raise ValueError('At least one part required')
    overlaps=[]
    for i,j in itertools.combinations(range(len(vs)),2):
        extent=np.minimum(bounds[i][1],bounds[j][1])-np.maximum(bounds[i][0],bounds[j][0])
        if np.all(extent>0): overlaps.append({'parts':[i,j],'aabb_overlap_mm3':float(np.prod(extent))})
    mesh=Mesh(np.concatenate(vs),np.concatenate(fs),np.concatenate(prov),np.concatenate(ps),np.concatenate(rgb),part_names=names)
    return mesh,{'parts':reports,'possible_overlaps':overlaps,'warning':'AABB screening only, not a collision or watertight-union guarantee.'}


def repair(mesh, max_hole_mm=None):
    before=mesh.quality()
    if not mesh.n_faces or mesh.units != 'mm': raise ValueError('Repair requires a nonempty millimetre mesh')
    good=np.linalg.norm(mesh.face_vectors(),axis=1)>1e-15
    _,first=np.unique(np.sort(mesh.f,axis=1),axis=0,return_index=True)
    keep=np.zeros(mesh.n_faces,bool);keep[first]=True;keep &= good
    # Keep one copy of duplicate triangles; preserve provenance and colors.
    if not keep.any(): raise ValueError('No valid triangles remain')
    result=Mesh(mesh.v,mesh.f[keep],mesh.face_prov[keep],mesh.face_part[keep],None if mesh.face_rgb is None else mesh.face_rgb[keep],mesh.name,mesh.units,mesh.part_names,mesh.meta)
    added=0
    if max_hole_mm is not None:
        if mesh.units!='mm':raise ValueError('Hole diameter requires millimetres')
        result,added=close_small_holes(result,max_hole_mm)
    return result,{'before':before,'after':result.quality(),'removed_faces':int((~keep).sum()),'estimated_added_faces':added,'warning':'No self-intersection guarantee; intentional openings must not be capped without approval.'}


def step_roundtrip(source, output, tol_mm=.001):
    """Validate CAD solids and compare STEP export/reimport volume and bounding box."""
    try: import cadquery as cq
    except ImportError as exc: raise ValueError('Install CadQuery for STEP verification') from exc
    source,output=Path(source),Path(output)
    if source.resolve()==output.resolve() or output.exists(): raise ValueError('Choose a new STEP output path')
    if not np.isfinite(tol_mm) or tol_mm<=0: raise ValueError('Tolerance must be positive')
    def inspect(path):
        obj=cq.importers.importStep(str(path)); solids=obj.solids().vals()
        if not solids or not all(s.isValid() for s in solids): raise ValueError('Invalid STEP or no valid solids')
        box=obj.val().BoundingBox() if len(obj.vals())==1 else cq.Compound.makeCompound(obj.vals()).BoundingBox()
        return obj, {'solids':len(solids),'volume_mm3':float(sum(s.Volume() for s in solids)),'bounds_mm':[box.xmin,box.ymin,box.zmin,box.xmax,box.ymax,box.zmax]}
    obj,a=inspect(source);cq.exporters.export(obj,str(output));_,b=inspect(output)
    delta=float(np.max(np.abs(np.asarray(a['bounds_mm'])-b['bounds_mm'])))
    relative=abs(a['volume_mm3']-b['volume_mm3'])/max(abs(a['volume_mm3']),1e-12)
    return {'before':a,'after':b,'bounds_max_delta_mm':delta,'relative_volume_error':relative,'passed':a['solids']==b['solids'] and delta<=tol_mm and relative<=1e-6,'warning':'Round-trip consistency, not dimensional validation against the real object.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('doctor')
    q=sub.add_parser('photo');q.add_argument('photo',type=Path);q.add_argument('config',type=Path);q.add_argument('output',type=Path)
    q=sub.add_parser('assemble');q.add_argument('project',type=Path);q.add_argument('output',type=Path)
    q=sub.add_parser('repair');q.add_argument('mesh',type=Path);q.add_argument('output',type=Path);q.add_argument('--max-hole-mm',type=float)
    q=sub.add_parser('step');q.add_argument('source',type=Path);q.add_argument('output',type=Path);q.add_argument('--tol-mm',type=float,default=.001)
    a=p.parse_args()
    if a.command=='doctor': report=doctor()
    elif a.command=='step': report=step_roundtrip(a.source,a.output,a.tol_mm)
    elif a.command=='photo':
        cfg=json.loads(a.config.read_text());root=a.config.parent;image=util.load_image(a.photo)
        if not ('sam2' in cfg or 'depth' in cfg): raise ValueError('Configure SAM2 or depth inference explicitly')
        a.output.mkdir(parents=True,exist_ok=False);report={}
        if 'sam2' in cfg:
            c=cfg['sam2'];labels,parts,overlap=sam2_predict(image,c['prompts'],root/c['checkpoint'],c['config'],c.get('device','cpu'))
            np.save(a.output/'labels.npy',labels);np.save(a.output/'foreground.npy',labels>0);np.save(a.output/'overlap.npy',overlap);report['parts']=parts
            # Region IDs must be mapped to the project's mesh part IDs by the user/agent.
        if 'depth' in cfg:
            c=cfg['depth'];raw=depth_anything(image,root/c['model_dir'],c.get('device','cpu'));np.save(a.output/'relative-depth.npy',raw);report['depth']={'measured':False,'calibrated':False}
            if c.get('anchors'):
                depth,stats=calibrate_depth(raw,c['anchors'],c.get('inverse',True));np.save(a.output/'depth-mm.npy',depth);report['depth'].update(stats,calibrated=True)
        (a.output/'report.json').write_text(util.dumps(report)+'\n')
    else:
        if a.command=='assemble':
            cfg=json.loads(a.project.read_text());parts=[]
            for x in cfg['parts']:
                part=dict(x);part['mesh']=load_mesh(a.project.parent/x['mesh']);
                if 'source_landmarks' in x:
                    part['transform'],error=rigid_fit(x['source_landmarks'],x['target_landmarks']);part['alignment_rmse_mm']=error
                parts.append(part)
            mesh,report=assemble(parts);report['alignment_rmse_mm']=[x.get('alignment_rmse_mm') for x in parts]
        else:mesh,report=repair(load_mesh(a.mesh),a.max_hole_mm)
        if a.output.exists():raise ValueError('Choose a new output directory')
        a.output.mkdir(parents=True);save_mesh(a.output/'model.npz',mesh);write_3mf(a.output/'model.3mf',mesh);report['reopened_3mf_quality']=load_mesh(a.output/'model.3mf').quality();(a.output/'report.json').write_text(util.dumps(report)+'\n')
    print(util.dumps(report));return 0 if report.get('passed',True) else 2

if __name__=='__main__':raise SystemExit(main())
