import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from recon3d.camera import Camera
from recon3d.fender import _attach, load_patch, run_fender
from recon3d.mesh import load_mesh
from recon3d.render import rasterize
from recon3d.surfaces import NurbsSurface, continuity


def fixture(root):
    u, v = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(0, 1, 5), indexing="ij")
    arch = .85*(1-u*u)**2 + .12*u
    z = arch*(1-v) + v*(1.55+.10*u)
    bulge = -.52*(1-u*u)*(1-.65*(2*v-1)**2)
    truth = NurbsSurface(np.stack([2.2*u, bulge, z], axis=-1))
    flat = truth.control.copy()
    flat[...,1] = 0.
    flat[:,0,2] -= .16
    np.savez(root/'seed.npz',control=flat,weights=truth.weights,degree=truth.degree,
             knots_u=truth.knots[0],knots_v=truth.knots[1])
    mesh = truth.tessellate((35,35))
    views = []
    for i,eye in enumerate(([0,-8,.75],[3,-7,2.1])):
        camera = Camera.look_at(eye,[0,0,.75],size=(144,88),ortho_scale=25)
        buf=rasterize(mesh,camera)
        photo=np.full((*buf.shape,3),225,np.uint8)
        photo[buf.mask]=[42,91,142]
        np.save(root/f'photo{i}.npy',photo)
        np.save(root/f'mask{i}.npy',buf.mask)
        np.save(root/f'depth{i}.npy',np.where(buf.mask,buf.depth,np.nan))
        views.append(dict(photo=f'photo{i}.npy',mask=f'mask{i}.npy',depth=dict(array=f'depth{i}.npy'),
                          camera=camera.to_dict()))
    return dict(views=views,scene_units='mm',surface='seed.npz',iterations=6),truth


class FenderTests(unittest.TestCase):
    def test_patch_refinement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            job,truth=fixture(root)
            path=root/'project.json'
            path.write_text(json.dumps(job))
            report=run_fender(path,root/'result')
            self.assertLess(report['best_objective'],report['history'][0]['objective'])
            self.assertLess(report['views'][0]['depth_rmse_scene_units'],
                            report['history'][0]['views'][0]['depth_rmse_scene_units']*.4)
            self.assertTrue((root/'result/view-02-render.png').exists())
            patch=load_patch(root/'result/fender-surface.npz')
            mesh=load_mesh(root/'result/fender-mesh.npz')
            self.assertTrue(report["tessellation"]["automatic"])
            self.assertTrue(report["tessellation"]["sampled_tolerance_met"])
            with np.load(root/"result/mesh-uv.npz") as axes:
                grid=np.meshgrid(axes['u'],axes['v'],indexing="ij")
                self.assertGreaterEqual(min(grid[0].shape),35)
                np.testing.assert_allclose(mesh.v,patch.evaluate(np.stack(grid,axis=-1).reshape(-1,2)))
            self.assertLess(abs(patch.evaluate([[.5,.5]])[0,1]-truth.evaluate([[.5,.5]])[0,1]),.09)

    def test_new_patch_from_non_circular_arch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            job,truth=fixture(root)
            del job['surface']
            job['iterations']=0
            path=root/'project.json'
            path.write_text(json.dumps(job))
            report=run_fender(path,root/'result')
            self.assertGreater(report['views'][0]['silhouette_iou'],.87)
            self.assertLess(report['views'][0]['depth_rmse_scene_units'],.06)
            patch=load_patch(root/'result/fender-surface.npz')
            curves=patch.evaluate([[0,1],[.5,1],[1,1]])
            self.assertGreater(curves[1,2]-curves[[0,2],2].mean(),.5)

    def test_automatic_mask_from_seed_in_both_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            job,_=fixture(root)
            for view in job['views']:
                del view['mask']
            job['iterations']=0
            path=root/'project.json'
            path.write_text(json.dumps(job))
            report=run_fender(path,root/'result')
            self.assertEqual(report['segmentation'],['projected fender region']*2)
            self.assertGreater(min(v['silhouette_iou'] for v in report['views']),.65)

    def test_neighbor_seams(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,patch=fixture(Path(tmp))
            left=patch.control.copy()
            left[:,:,0]-=4.4
            right=patch.control.copy()
            right[:,:,0]+=4.4
            l,r=NurbsSurface(left),NurbsSurface(right)
            result,free=_attach(patch,{'start':(l,2),'end':(r,1)})
            self.assertFalse(free[:3].any() or free[-2:].any())
            self.assertLess(continuity(l,result)['g2_max_curvature_difference'],1e-8)
            self.assertLess(continuity(result,r)['g1_max_normal_deg'],1e-5)

    def test_crease_points_move_surface_interior(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            job,truth=fixture(root)
            uv=[.5,.5]
            xyz=truth.evaluate([uv])
            for view in job['views']:
                del view['depth']
                camera=Camera(**view['camera'])
                view['crease_points']=[dict(uv=uv, pixel=camera.project(xyz)[0][0].tolist())]
            path=root/'project.json'
            path.write_text(json.dumps(job))
            report=run_fender(path,root/'result')
            first=report['history'][0]['views'][1]['surface_reprojection_rmse_px']
            last=report['views'][1]['surface_reprojection_rmse_px']
            self.assertLess(last,first*.7)
            surface=load_patch(root/'result/fender-surface.npz')
            self.assertLess(surface.evaluate([uv])[0,1],-.1)
