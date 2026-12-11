import json
from pathlib import Path
import numpy as np
import pytest
from recon3d.advanced import (prompt_masks, calibrate_depth, rigid_fit, assemble,
                              repair, step_roundtrip, sam2_predict, depth_anything)
from recon3d.mesh import Mesh, write_3mf, load_mesh


def cube():
    v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
    f=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    return Mesh(v,f)


class FakePredictor:
    def set_image(self,img): self.shape=img.shape[:2]
    def predict(self,box,**kwargs):
        x,y,X,Y=box.astype(int);m=np.zeros(self.shape,bool);m[y:Y,x:X]=True
        return np.stack([m,~m]), np.array([.95,.1]), None


def test_prompt_adapter_with_fake_predictor():
    labels,report,overlap=prompt_masks(FakePredictor(),np.zeros((20,30,3),np.uint8),[{'name':'one','box':[1,1,12,12]},{'name':'two','box':[9,9,22,18]}])
    assert labels.shape==(20,30) and set(np.unique(labels))=={0,1,2}
    assert overlap.sum()==9 and report[0]['pixels']==121
    with pytest.raises(ValueError):prompt_masks(FakePredictor(),np.zeros((20,30,3)),[{'name':'bad','box':[3,4,2,9]}])


def test_depth_calibration():
    raw=np.arange(1,13,dtype=float).reshape(3,4);truth=1/(.003*raw+.005)
    pts=[{'x':x,'y':y,'z_mm':truth[y,x]} for x,y in [(0,0),(2,1),(3,2)]]
    d,r=calibrate_depth(raw,pts);assert np.allclose(d,truth);assert r['anchor_rmse_mm']<1e-8 and not r['measured']
    with pytest.raises(ValueError):calibrate_depth(raw,pts[:2])
    with pytest.raises(ValueError):calibrate_depth(raw,[pts[0]]*3)


def test_alignment_and_assembly(tmp_path):
    a=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1.]])
    R=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    target=a@R.T+[3,4,5];m,err=rigid_fit(a,target)
    assert err<1e-10 and np.allclose(m[:3,:3],R)
    with pytest.raises(ValueError):rigid_fit(a[:3]*0,target[:3])
    mesh,report=assemble([{'mesh':cube(),'name':'a'},{'mesh':cube(),'name':'b','transform':m}])
    assert mesh.quality()['closed_edge_manifold'] and not report['possible_overlaps'] and len(mesh.f)==24
    write_3mf(tmp_path/'result.3mf',mesh);assert np.array_equal(load_mesh(tmp_path/'result.3mf').v,mesh.v)
    _,report=assemble([{'mesh':cube()},{'mesh':cube()}]);assert report['possible_overlaps'][0]['aabb_overlap_mm3']==1
    with pytest.raises(ValueError):assemble([{'mesh':cube(),'transform':np.eye(4)*2}])


def test_conservative_repair():
    c=cube();broken=Mesh(c.v,np.vstack([c.f,c.f[0],[0,0,0]]));out,r=repair(broken)
    assert r['removed_faces']==2 and out.quality()['closed_edge_manifold']
    opened=Mesh(c.v,c.f[1:]);out,r=repair(opened,max_hole_mm=2)
    assert out.quality()['closed_edge_manifold'] and r['estimated_added_faces']==3


def test_step_real_roundtrip(tmp_path):
    cq=pytest.importorskip('cadquery');a=tmp_path/'a.step';b=tmp_path/'b.step'
    cq.exporters.export(cq.Workplane('XY').box(10,20,30),str(a))
    r=step_roundtrip(a,b);assert r['passed'] and abs(r['after']['volume_mm3']-6000)<1e-5


def test_missing_models(tmp_path):
    im=np.zeros((10,10,3),np.uint8)
    with pytest.raises(ValueError,match='checkpoint'):sam2_predict(im,[],tmp_path/'missing','cfg')
    with pytest.raises(ValueError,match='local Depth'):depth_anything(im,tmp_path/'missing')


def test_real_stl_import_and_repair(tmp_path):
    tm=pytest.importorskip('trimesh');p=tmp_path/'cube.stl'
    tm.creation.box(extents=[10,20,30]).export(p)
    mesh=load_mesh(p);out,report=repair(mesh)
    assert report['after']['closed_edge_manifold']
    assert np.allclose(out.quality()['dimensions'],[10,20,30])
    assert abs(out.quality()['signed_volume']-6000)<1e-8
